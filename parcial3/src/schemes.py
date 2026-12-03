"""Esquemas mejorados de segmentación y métricas de evaluación — Parcial 3.

Propone tres esquemas progresivos adaptados al nivel de complejidad visual
de la hoja en el *New Plant Diseases Dataset*, resolviendo las limitaciones
observadas en el Parcial 2 (perforación de lesiones en Otsu a*, absorción de
sombras en K-Means L*a*b*, bordes abiertos en Canny) y en la segmentación
puramente textural (huecos en regiones lisas y halo de ventana):

* **Complejidad Baja** (`LowComplexityScheme`):
  Mediana 3x3 + Gaussiano 5x5 -> Fusión Otsu(a*) U Otsu(S | a* < 138)
  -> Morfología elíptica 5x5 + relleno de huecos + componente principal.
* **Complejidad Media** (`MediumComplexityScheme`):
  Filtro Bilateral + CLAHE(L*) -> Textura de 1er orden (Entropía, Suavidad)
  -> K-Means híbrido (K=3) en [a*, b*, S, E, R] (sin luminancia L* cruda
  para invarianza a sombras) -> Prior de borde + morfología + relleno.
* **Complejidad Alta** (`HighComplexityScheme`):
  Filtro Bilateral + CLAHE(L*) -> Textura de 2do orden GLCM (Entropía, IDM)
  -> K-Means híbrido (K=3) en [a*, b*, S, E_GLCM, IDM] -> Trimap morfológico
  -> Refinamiento GrabCut (5 iteraciones) + relleno y componente principal.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from parcial3.src.texture import (
    background_clusters_by_border,
    first_order_features,
    glcm_features,
    kmeans_features,
    segment_texture_kmeans,
    stack_features,
)


# =============================================================================
# UTILIDADES MORFOLÓGICAS Y MÉTRICAS INTRÍNSECAS
# =============================================================================

def fill_internal_holes(mask: np.ndarray) -> np.ndarray:
    """Rellena huecos internos cerrados mediante floodFill desde un borde padded."""
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def keep_main_components(mask: np.ndarray, min_ratio: float = 0.15) -> np.ndarray:
    """Rellena huecos internos y retiene componentes con área >= min_ratio * max."""
    filled = fill_internal_holes(mask)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    if num <= 1:
        return filled
    max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
    out = np.zeros_like(filled)
    for cid in range(1, num):
        if stats[cid, cv2.CC_STAT_AREA] >= max_area * min_ratio:
            out[labels == cid] = 255
    return out


def refine_texture_mask(mask_raw: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Post-procesamiento morfológico estándar para máscaras de textura K-Means."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask_raw, cv2.MORPH_OPEN, k)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k, iterations=2)
    return keep_main_components(closed, min_ratio=0.15)


def count_internal_holes(mask: np.ndarray, min_area: int = 5) -> int:
    """Cuenta huecos internos (regiones de fondo encerradas) con área >= min_area."""
    inv = cv2.bitwise_not(mask)
    h, w = mask.shape
    padded = np.full((h + 2, w + 2), 255, dtype=np.uint8)
    padded[1:-1, 1:-1] = inv
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 0)
    holes_mask = flood[1:-1, 1:-1]
    num, _, stats, _ = cv2.connectedComponentsWithStats(holes_mask, connectivity=8)
    return int(sum(1 for cid in range(1, num) if stats[cid, cv2.CC_STAT_AREA] >= min_area))


def evaluate_mask(mask: np.ndarray, bgr: np.ndarray, time_ms: float) -> Dict[str, Any]:
    """Calcula métricas intrínsecas objetivas de calidad de segmentación.

    Incluye:
    - ``area_pct``: porcentaje de la imagen clasificado como hoja.
    - ``holes``: número de huecos internos (>= 5 px) — penaliza perforación de lesiones.
    - ``components``: número de regiones desconectadas (>= 10 px) — penaliza ruido.
    - ``circularity``: factor de circularidad C(S) = A / (P^2 / 4pi) del contorno mayor.
    - ``fisher_ab``: razón de separabilidad de Fisher en crominancia (a*, b*).
    - ``time_ms``: tiempo de cómputo en milisegundos.
    """
    bin_mask = (mask > 0).astype(np.uint8) * 255
    total_px = bin_mask.size
    fg_px = int(np.count_nonzero(bin_mask))
    area_pct = 100.0 * fg_px / float(total_px)
    holes = count_internal_holes(bin_mask, min_area=5)

    num_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    components = int(sum(1 for cid in range(1, num_cc) if stats_cc[cid, cv2.CC_STAT_AREA] >= 10))

    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    circularity = 0.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perim = float(cv2.arcLength(largest, True))
        if perim > 1e-6:
            circularity = float(area / ((perim ** 2) / (4.0 * np.pi)))

    # Separabilidad cromática de Fisher en plano (a*, b*) del espacio Lab
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    ab = lab[:, :, 1:3]
    fg_bool = bin_mask > 0
    bg_bool = ~fg_bool
    fisher_ab = 0.0
    if fg_bool.any() and bg_bool.any():
        fg_vals = ab[fg_bool]
        bg_vals = ab[bg_bool]
        mu_fg = fg_vals.mean(axis=0)
        mu_bg = bg_vals.mean(axis=0)
        var_fg = float(np.sum(np.var(fg_vals, axis=0)))
        var_bg = float(np.sum(np.var(bg_vals, axis=0)))
        dist_sq = float(np.sum((mu_fg - mu_bg) ** 2))
        fisher_ab = dist_sq / (var_fg + var_bg + 1e-6)

    return {
        "area_pct": round(area_pct, 2),
        "holes": holes,
        "components": components,
        "circularity": round(circularity, 4),
        "fisher_ab": round(fisher_ab, 3),
        "time_ms": round(time_ms, 1),
    }


# =============================================================================
# PATRÓN TEMPLATE METHOD — ESQUEMAS DE MEJORA POR COMPLEJIDAD
# =============================================================================

class SegmentationScheme(ABC):
    """Interfaz base (OCP / Template Method) para esquemas de segmentación."""

    name: str = "BaseScheme"

    @abstractmethod
    def _segment_impl(self, bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Ejecuta el pipeline interno y retorna (mask_uint8, metadata_dict)."""

    def run(self, bgr: np.ndarray) -> Dict[str, Any]:
        """Ejecuta el esquema midiendo tiempo y calculando métricas."""
        t0 = time.perf_counter()
        mask, meta = self._segment_impl(bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = evaluate_mask(mask, bgr, elapsed_ms)
        return {
            "name": self.name,
            "mask": mask,
            "meta": meta,
            "metrics": metrics,
        }


class LowComplexityScheme(SegmentationScheme):
    """Esquema mejorado para Complejidad Baja (hojas sanas, fondo uniforme)."""

    name = "Esquema Mejorado (Baja)"

    def __init__(
        self,
        median_k: int = 3,
        gauss_k: int = 5,
        gauss_sigma: float = 1.0,
        a_guard: int = 138,
        morph_k: int = 5,
        min_area_ratio: float = 0.15,
    ) -> None:
        self.median_k = median_k
        self.gauss_k = gauss_k
        self.gauss_sigma = gauss_sigma
        self.a_guard = a_guard
        self.morph_k = morph_k
        self.min_area_ratio = min_area_ratio

    def _segment_impl(self, bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        med = cv2.medianBlur(bgr, self.median_k)
        blur = cv2.GaussianBlur(med, (self.gauss_k, self.gauss_k), self.gauss_sigma)

        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        a_ch = lab[:, :, 1]
        s_ch = hsv[:, :, 1]

        t_a, m_a = cv2.threshold(a_ch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        t_s, m_s = cv2.threshold(s_ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Fusión cromática: canal a* (verde) U saturación S restringida a a* < a_guard
        guard = (a_ch < self.a_guard).astype(np.uint8) * 255
        fused = cv2.bitwise_or(m_a, cv2.bitwise_and(m_s, guard))

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_k, self.morph_k))
        fused = cv2.morphologyEx(fused, cv2.MORPH_OPEN, k)
        fused = cv2.morphologyEx(fused, cv2.MORPH_CLOSE, k)
        mask = keep_main_components(fused, min_ratio=self.min_area_ratio)

        return mask, {
            "params": {
                "mediana": self.median_k,
                "gaussiano": f"{self.gauss_k}x{self.gauss_k}, sigma={self.gauss_sigma}",
                "otsu_a_T": int(t_a),
                "otsu_S_T": int(t_s),
                "guarda_a": self.a_guard,
                "morfologia": f"elipse {self.morph_k}x{self.morph_k} (open+close+fill)",
            }
        }


class MediumComplexityScheme(SegmentationScheme):
    """Esquema mejorado para Complejidad Media (lesiones + sombras proyectadas)."""

    name = "Esquema Mejorado (Media)"

    def __init__(
        self,
        bilateral_d: int = 7,
        sigma_color: float = 50.0,
        sigma_space: float = 50.0,
        clahe_clip: float = 2.0,
        tex_win: int = 9,
        tex_levels: int = 32,
        k_clusters: int = 3,
        morph_k: int = 5,
    ) -> None:
        self.bilateral_d = bilateral_d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space
        self.clahe_clip = clahe_clip
        self.tex_win = tex_win
        self.tex_levels = tex_levels
        self.k_clusters = k_clusters
        self.morph_k = morph_k

    def _segment_impl(self, bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        bil = cv2.bilateralFilter(bgr, self.bilateral_d, self.sigma_color, self.sigma_space)
        lab = cv2.cvtColor(bil, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        s_ch = cv2.cvtColor(bil, cv2.COLOR_BGR2HSV)[:, :, 1]

        fo = first_order_features(l_eq, win=self.tex_win, levels=self.tex_levels)
        feats = {
            "a": a_ch.astype(np.float64),
            "b": b_ch.astype(np.float64),
            "S": s_ch.astype(np.float64),
            "entropia": fo["entropia"],
            "suavidad_R": fo["suavidad_R"],
        }
        weights = {"a": 1.6, "b": 1.2, "S": 1.4, "entropia": 0.7, "suavidad_R": 0.5}
        X = stack_features(feats, list(feats.keys()), weights)
        km = kmeans_features(X, a_ch.shape, k=self.k_clusters, seed=42)
        labels = km["labels"]
        bg = background_clusters_by_border(labels, self.k_clusters, ring_width=8)
        mask = np.where(np.isin(labels, bg), 0, 255).astype(np.uint8)

        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_k, self.morph_k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5, iterations=2)
        mask = keep_main_components(mask, min_ratio=0.20)

        return mask, {
            "labels": labels,
            "bg_clusters": bg,
            "compactness": round(float(km["compactness"]), 2),
            "params": {
                "bilateral": f"d={self.bilateral_d}, sc={self.sigma_color}, ss={self.sigma_space}",
                "clahe_L": f"clip={self.clahe_clip}, grid=8x8",
                "textura_1er_orden": f"win={self.tex_win}, L={self.tex_levels} (E, R)",
                "kmeans": f"K={self.k_clusters}, vector=[a*, b*, S, E, R]",
                "pesos": weights,
                "morfologia": f"elipse {self.morph_k}x{self.morph_k} (open + 2x close + fill)",
            },
        }


class HighComplexityScheme(SegmentationScheme):
    """Esquema mejorado para Complejidad Alta (necrosis/clorosis severa o fondo complejo)."""

    name = "Esquema Mejorado (Alta)"

    def __init__(
        self,
        bilateral_d: int = 9,
        sigma_color: float = 65.0,
        sigma_space: float = 65.0,
        clahe_clip: float = 2.5,
        glcm_win: int = 9,
        glcm_levels: int = 16,
        k_clusters: int = 3,
        trimap_k: int = 11,
        grabcut_iters: int = 5,
    ) -> None:
        self.bilateral_d = bilateral_d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space
        self.clahe_clip = clahe_clip
        self.glcm_win = glcm_win
        self.glcm_levels = glcm_levels
        self.k_clusters = k_clusters
        self.trimap_k = trimap_k
        self.grabcut_iters = grabcut_iters

    def _segment_impl(self, bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        bil = cv2.bilateralFilter(bgr, self.bilateral_d, self.sigma_color, self.sigma_space)
        lab = cv2.cvtColor(bil, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        s_ch = cv2.cvtColor(bil, cv2.COLOR_BGR2HSV)[:, :, 1]

        gl = glcm_features(l_eq, win=self.glcm_win, levels=self.glcm_levels, distance=1)
        feats = {
            "a": a_ch.astype(np.float64),
            "b": b_ch.astype(np.float64),
            "S": s_ch.astype(np.float64),
            "entropia_GLCM": gl["entropia_GLCM"],
            "homogeneidad_IDM": gl["homogeneidad_IDM"],
        }
        weights = {
            "a": 1.5,
            "b": 1.3,
            "S": 1.5,
            "entropia_GLCM": 0.8,
            "homogeneidad_IDM": 0.6,
        }
        X = stack_features(feats, list(feats.keys()), weights)
        km = kmeans_features(X, a_ch.shape, k=self.k_clusters, seed=42)
        labels = km["labels"]

        bg = background_clusters_by_border(labels, self.k_clusters, ring_width=8)
        if len(bg) > 1:
            kept_bg = [bg[0]]
            for c in bg[1:]:
                if float(s_ch[labels == c].mean()) < 55.0:
                    kept_bg.append(c)
            bg = kept_bg

        init_mask = np.where(np.isin(labels, bg), 0, 255).astype(np.uint8)
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        init_mask = cv2.morphologyEx(init_mask, cv2.MORPH_OPEN, k5)
        init_mask = cv2.morphologyEx(init_mask, cv2.MORPH_CLOSE, k5, iterations=2)
        init_mask = keep_main_components(init_mask, min_ratio=0.20)

        # Etapa 2: Trimap morfológico + refinamiento GrabCut
        k_tri = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.trimap_k, self.trimap_k))
        sure_fg = cv2.erode(init_mask, k_tri)
        sure_bg = cv2.bitwise_not(cv2.dilate(init_mask, k_tri))

        gc_mask = np.full(init_mask.shape, cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[init_mask > 0] = cv2.GC_PR_FGD
        gc_mask[sure_fg > 0] = cv2.GC_FGD
        gc_mask[sure_bg > 0] = cv2.GC_BGD

        refined = init_mask
        used_grabcut = False
        if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
            bgd = np.zeros((1, 65), dtype=np.float64)
            fgd = np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(bil, gc_mask, None, bgd, fgd, self.grabcut_iters, cv2.GC_INIT_WITH_MASK)
            refined = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
            refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, k5)
            refined = keep_main_components(refined, min_ratio=0.20)
            used_grabcut = True

        return refined, {
            "init_mask": init_mask,
            "labels": labels,
            "bg_clusters": bg,
            "used_grabcut": used_grabcut,
            "compactness": round(float(km["compactness"]), 2),
            "params": {
                "bilateral": f"d={self.bilateral_d}, sc={self.sigma_color}, ss={self.sigma_space}",
                "clahe_L": f"clip={self.clahe_clip}, grid=8x8",
                "textura_GLCM": f"win={self.glcm_win}, L={self.glcm_levels}, d=1, ang=0/45/90/135",
                "kmeans": f"K={self.k_clusters}, vector=[a*, b*, S, E_GLCM, IDM]",
                "pesos": weights,
                "grabcut": f"trimap={self.trimap_k}x{self.trimap_k}, iter={self.grabcut_iters}",
            },
        }


def run_texture_segmenter(
    bgr: np.ndarray,
    order: str,
    k: int = 2,
    win: int = 11,
    levels: int | None = None,
) -> Dict[str, Any]:
    """Ejecuta el segmentador de textura puro (Versión A o B) con métricas.

    Aplica filtro Mediana 3x3 sobre la imagen en escala de grises para atenuar
    ruido impulsivo sin destruir la textura fina, extrae los descriptores
    correspondientes (1er orden para A, GLCM para B) y agrupa con K-Means.
    Devuelve tanto la máscara cruda (`mask_raw`) como la refinada
    morfológicamente (`mask_refined`) y sus métricas.
    """
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_med = cv2.medianBlur(gray, 3)
    res = segment_texture_kmeans(gray_med, order=order, k=k, win=win, levels=levels)
    elapsed_raw = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    mask_refined = refine_texture_mask(res["mask_raw"], kernel_size=5)
    elapsed_ref = elapsed_raw + (time.perf_counter() - t1) * 1000.0

    res["mask_refined"] = mask_refined
    res["metrics_raw"] = evaluate_mask(res["mask_raw"], bgr, elapsed_raw)
    res["metrics_refined"] = evaluate_mask(mask_refined, bgr, elapsed_ref)
    return res
