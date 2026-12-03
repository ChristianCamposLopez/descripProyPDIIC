"""Descriptores de textura por ventana y segmentación por K-Means — Parcial 3.

Implementa los descriptores del material de la Dra. Rodríguez-López
(``PDI-DESCRIPTORES``) calculados en una **ventana deslizante** centrada en
cada píxel, de modo que cada píxel recibe un vector de características de
textura que luego se agrupa con K-Means:

* **Versión A — primer orden** (histograma de la ventana):
  media, suavidad R = 1 - 1/(1+σ²), uniformidad U, entropía E, asimetría y
  curtosis.
* **Versión B — segundo orden** (matriz de co-ocurrencia GLCM por ventana):
  contraste, disimilitud, homogeneidad (IDM), ASM (energía) y entropía,
  promediados sobre θ ∈ {0°, 45°, 90°, 135°} con d = 1.

Todo se calcula con filtros de caja (``cv2.boxFilter``) sobre mapas
indicadores, por lo que los resultados son **exactos** (no aproximados) y
rápidos: no se recorre ventana por ventana.

Nota sobre el material: en la diapositiva de la GLCM la fórmula de 135° está
repetida de la de 45°. Aquí se usa el desplazamiento correcto (x+d, y+d).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

# Desplazamientos (dx, dy) por orientación, en coordenadas de imagen
# (x → derecha, y → abajo). Con GLCM simétrica el sentido (+/-) es irrelevante.
GLCM_OFFSETS: Dict[int, Tuple[int, int]] = {
    0: (1, 0),
    45: (1, -1),
    90: (0, 1),
    135: (1, 1),
}

FIRST_ORDER_NAMES: List[str] = [
    "media", "suavidad_R", "uniformidad", "entropia", "asimetria", "curtosis",
]
GLCM_NAMES: List[str] = [
    "contraste", "disimilitud", "homogeneidad_IDM", "ASM", "entropia_GLCM",
]


# =============================================================================
# UTILIDADES
# =============================================================================

def _box(img: np.ndarray, win: int) -> np.ndarray:
    """Media local en ventana ``win``×``win`` (bordes reflejados)."""
    return cv2.boxFilter(
        img, cv2.CV_64F, (win, win), normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


def quantize(gray: np.ndarray, levels: int) -> np.ndarray:
    """Cuantiza una imagen uint8 a ``levels`` niveles de gris (0..levels-1)."""
    q = (gray.astype(np.int32) * levels) // 256
    return np.clip(q, 0, levels - 1)


# =============================================================================
# VERSIÓN A — TEXTURA DE PRIMER ORDEN
# =============================================================================

def first_order_features(
    gray: np.ndarray, win: int = 11, levels: int = 32,
) -> Dict[str, np.ndarray]:
    """Estadísticos de primer orden por ventana (histograma local).

    Con ``p(i)`` la probabilidad del nivel *i* dentro de la ventana y la
    intensidad normalizada a [0, 1] (convención de Gonzalez & Woods):

    * media      μ = Σ i·p(i)
    * suavidad   R = 1 − 1/(1+σ²)
    * uniformidad U = Σ p²(i)
    * entropía   E = −Σ p(i)·log₂ p(i)
    * asimetría  (1/σ³)·Σ (i−μ)³ p(i)
    * curtosis   (1/σ⁴)·Σ (i−μ)⁴ p(i) − 3
    """
    g = gray.astype(np.float64) / 255.0

    # Momentos centrales vía filtros de caja (exactos).
    m1 = _box(g, win)
    m2 = _box(g * g, win)
    m3 = _box(g ** 3, win)
    m4 = _box(g ** 4, win)
    var = np.maximum(m2 - m1 ** 2, 0.0)
    mu3 = m3 - 3 * m1 * m2 + 2 * m1 ** 3
    mu4 = m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4
    sigma = np.sqrt(var)
    eps = 1e-3  # evita 0/0 en ventanas planas
    skew = mu3 / (sigma ** 3 + eps ** 3)
    kurt = mu4 / (var ** 2 + eps ** 4) - 3.0
    # En ventanas casi planas skew/kurt son ruido de cuantización: se acotan.
    skew = np.clip(skew, -5.0, 5.0)
    kurt = np.clip(kurt, -3.0, 30.0)

    # Histograma local por nivel cuantizado → uniformidad y entropía.
    q = quantize(gray, levels)
    uniformity = np.zeros(gray.shape, np.float64)
    entropy = np.zeros(gray.shape, np.float64)
    for lv in range(levels):
        ind = (q == lv)
        if not ind.any():
            continue
        p = _box(ind.astype(np.float64), win)
        uniformity += p * p
        nz = p > 1e-12
        entropy[nz] -= p[nz] * np.log2(p[nz])

    return {
        "media": m1,
        "suavidad_R": 1.0 - 1.0 / (1.0 + var),
        "uniformidad": uniformity,
        "entropia": entropy,
        "asimetria": skew,
        "curtosis": kurt,
    }


# =============================================================================
# VERSIÓN B — TEXTURA DE SEGUNDO ORDEN (GLCM POR VENTANA)
# =============================================================================

def _pair_maps(q: np.ndarray, dx: int, dy: int):
    """Pares (q1, q2) para el desplazamiento (dx, dy) y su máscara de validez."""
    h, w = q.shape
    q1 = np.zeros((h, w), np.int32)
    q2 = np.zeros((h, w), np.int32)
    valid = np.zeros((h, w), np.float64)

    ys1 = slice(max(0, -dy), h - max(0, dy))
    xs1 = slice(max(0, -dx), w - max(0, dx))
    ys2 = slice(max(0, dy), h - max(0, -dy))
    xs2 = slice(max(0, dx), w - max(0, -dx))
    q1[ys1, xs1] = q[ys1, xs1]
    q2[ys1, xs1] = q[ys2, xs2]
    valid[ys1, xs1] = 1.0
    return q1, q2, valid


def glcm_features(
    gray: np.ndarray,
    win: int = 11,
    levels: int = 16,
    distance: int = 1,
    angles: Sequence[int] = (0, 45, 90, 135),
) -> Dict[str, np.ndarray]:
    """Estadísticos de la GLCM (simétrica y normalizada) por ventana.

    Para cada píxel se construye, conceptualmente, la GLCM de su ventana y se
    calculan (promediando las orientaciones indicadas):

    * contraste      Σ (i−j)² p(i,j)
    * disimilitud    Σ |i−j| p(i,j)
    * homogeneidad   Σ p(i,j)/(1+(i−j)²)            (IDM)
    * ASM            Σ p(i,j)²                       (energía)
    * entropía       −Σ p(i,j) log₂ p(i,j)           (con signo corregido)

    Las tres primeras son promedios de una función de (i−j) sobre los pares
    de la ventana; ASM y entropía requieren la distribución de pares, que se
    obtiene con un filtro de caja por cada par de niveles (i ≤ j).
    """
    q = quantize(gray, levels)
    out = {k: np.zeros(gray.shape, np.float64) for k in GLCM_NAMES}

    for ang in angles:
        dx, dy = GLCM_OFFSETS[ang]
        dx, dy = dx * distance, dy * distance
        q1, q2, valid = _pair_maps(q, dx, dy)
        n_pairs = np.maximum(_box(valid, win), 1e-12)  # fracción de pares

        diff = (q1 - q2).astype(np.float64)
        d_abs = np.abs(diff)
        out["contraste"] += _box(diff ** 2 * valid, win) / n_pairs
        out["disimilitud"] += _box(d_abs * valid, win) / n_pairs
        out["homogeneidad_IDM"] += _box(valid / (1.0 + diff ** 2), win) / n_pairs

        lo = np.minimum(q1, q2)
        hi = np.maximum(q1, q2)
        pair_id = lo * levels + hi
        pair_id[valid == 0] = -1
        present = np.unique(pair_id[pair_id >= 0])
        asm = np.zeros(gray.shape, np.float64)
        ent = np.zeros(gray.shape, np.float64)
        for pid in present:
            i, j = divmod(int(pid), levels)
            ind = (pair_id == pid).astype(np.float64)
            # frecuencia relativa del par no ordenado {i, j} en la ventana
            c = _box(ind, win) / n_pairs
            if i == j:
                p = c                     # entrada diagonal p(i,i)
                asm += p * p
                nz = p > 1e-12
                ent[nz] -= p[nz] * np.log2(p[nz])
            else:
                p = c / 2.0               # p(i,j) = p(j,i) = c/2
                asm += 2.0 * p * p
                nz = p > 1e-12
                ent[nz] -= 2.0 * p[nz] * np.log2(p[nz])
        out["ASM"] += asm
        out["entropia_GLCM"] += ent

    n_ang = float(len(angles))
    return {k: v / n_ang for k, v in out.items()}


# =============================================================================
# K-MEANS SOBRE CARACTERÍSTICAS
# =============================================================================

def stack_features(
    feats: Dict[str, np.ndarray],
    names: Sequence[str],
    weights: Dict[str, float] | None = None,
) -> np.ndarray:
    """Apila los mapas en una matriz (N, F) estandarizada (z-score) por columna."""
    cols = []
    for n in names:
        v = feats[n].reshape(-1).astype(np.float64)
        s = v.std()
        z = (v - v.mean()) / (s if s > 1e-12 else 1.0)
        if weights and n in weights:
            z = z * weights[n]
        cols.append(z)
    return np.stack(cols, axis=1).astype(np.float32)


def border_ring(shape: Tuple[int, int], width: int = 8) -> np.ndarray:
    """Máscara booleana del anillo de ``width`` px en el borde de la imagen."""
    h, w = shape
    ring = np.zeros((h, w), bool)
    ring[:width, :] = True
    ring[-width:, :] = True
    ring[:, :width] = True
    ring[:, -width:] = True
    return ring


def kmeans_features(
    X: np.ndarray,
    shape: Tuple[int, int],
    k: int = 2,
    attempts: int = 8,
    max_iters: int = 100,
    epsilon: float = 0.1,
    seed: int = 0,
) -> Dict[str, object]:
    """K-Means sobre la matriz de características y mapa de etiquetas."""
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iters, epsilon)
    compactness, labels, centers = cv2.kmeans(
        X, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
    )
    return {
        "labels": labels.reshape(shape),
        "centers": centers,
        "compactness": float(compactness),
    }


def background_clusters_by_border(
    labels: np.ndarray, k: int, ring_width: int = 8,
) -> List[int]:
    """Identifica el/los clusters de fondo con el *prior de borde*.

    En el dataset el fondo (mesa del laboratorio) rodea a la hoja, por lo que
    el cluster más sobrerrepresentado en el anillo del borde es el fondo.
    Con K > 2 se agregan al fondo los clusters cuya densidad en el borde sea
    al menos el 50 % de la del cluster más denso.
    """
    ring = border_ring(labels.shape, ring_width)
    dens = []
    for c in range(k):
        m = labels == c
        n = int(m.sum())
        dens.append(float((m & ring).sum()) / n if n else 0.0)
    top = int(np.argmax(dens))
    bg = [top]
    if k > 2:
        bg += [c for c in range(k) if c != top and dens[c] >= 0.5 * dens[top]]
    return bg


def segment_texture_kmeans(
    gray: np.ndarray,
    order: str = "A",
    k: int = 2,
    win: int = 11,
    levels: int | None = None,
    names: Sequence[str] | None = None,
    extra_maps: Dict[str, np.ndarray] | None = None,
    weights: Dict[str, float] | None = None,
) -> Dict[str, object]:
    """Segmentador K-Means basado en textura (versión A o B).

    Args:
        gray: imagen en grises (uint8), idealmente ya filtrada.
        order: ``"A"`` = primer orden, ``"B"`` = segundo orden (GLCM).
        k: número de clusters.
        win: tamaño de la ventana de análisis (impar).
        levels: niveles de cuantización (A: 32, B: 16 por defecto).
        names: subconjunto de descriptores (por defecto todos los de la versión).
        extra_maps: mapas adicionales (p. ej. canales de color) que se agregan
            al vector de características — usado por el esquema híbrido.
        weights: pesos por característica tras la estandarización.

    Returns:
        ``labels``, ``bg_clusters``, ``mask_raw`` (hoja = 255), ``features``
        (mapas por descriptor) y ``params``.
    """
    order = order.upper()
    if order == "A":
        levels = levels or 32
        feats = first_order_features(gray, win=win, levels=levels)
        default_names = FIRST_ORDER_NAMES
    elif order == "B":
        levels = levels or 16
        feats = glcm_features(gray, win=win, levels=levels)
        default_names = GLCM_NAMES
    else:
        raise ValueError("order debe ser 'A' o 'B'")

    use = list(names) if names else list(default_names)
    all_maps = dict(feats)
    if extra_maps:
        all_maps.update(extra_maps)
        use += list(extra_maps.keys())

    X = stack_features(all_maps, use, weights)
    km = kmeans_features(X, gray.shape, k=k)
    labels = km["labels"]
    bg = background_clusters_by_border(labels, k)
    mask_raw = np.where(np.isin(labels, bg), 0, 255).astype(np.uint8)

    return {
        "labels": labels,
        "bg_clusters": bg,
        "mask_raw": mask_raw,
        "features": feats,
        "compactness": km["compactness"],
        "params": {
            "orden": order,
            "K": k,
            "ventana": win,
            "niveles": levels,
            "caracteristicas": use,
            "angulos": [0, 45, 90, 135] if order == "B" else None,
            "distancia": 1 if order == "B" else None,
        },
    }
