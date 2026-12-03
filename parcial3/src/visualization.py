"""Generación de figuras y gráficas comparativas — Parcial 3.

Produce:
  - Mapas visuales de los 6 descriptores de textura de 1er orden (Versión A).
  - Mapas visuales de los 5 descriptores de textura de 2do orden GLCM (Versión B).
  - Panel 2x4 por cada imagen comparando Parcial 2, Textura A, Textura B y Esquema Mejorado.
  - Tabla visual comparativa global (3 casos principales y 3 adicionales).
  - Gráfica cuantitativa de desempeño (huecos internos, separabilidad de Fisher y tiempo).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _overlay_mask(rgb: np.ndarray, mask: np.ndarray, darken: float = 0.16) -> np.ndarray:
    """Atenúa el fondo y dibuja un contorno amarillo fino de 1 px sobre la hoja."""
    vis = rgb.copy()
    bg = mask == 0
    vis[bg] = (vis[bg].astype(np.float32) * darken).astype(np.uint8)
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8) * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(vis, contours, -1, (255, 220, 0), 1)
    return vis


def _norm_vis(arr: np.ndarray) -> np.ndarray:
    """Normaliza un mapa float a [0, 1] recortando percentiles extremos (2-98)."""
    lo, hi = np.percentile(arr, [2.0, 98.0])
    if hi - lo < 1e-9:
        return np.zeros_like(arr, dtype=np.float64)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


# =============================================================================
# 1. MAPAS DE DESCRIPTORES DE TEXTURA (VERSIÓN A Y VERSIÓN B)
# =============================================================================

def generate_first_order_maps_figure(
    rgb: np.ndarray,
    tex_a_res: Dict[str, Any],
    species_label: str,
    out_path: Path,
) -> None:
    """Visualiza original + 6 descriptores de 1er orden + resultado K-Means A."""
    feats = tex_a_res["features"]
    titles = [
        ("media", r"Media $\mu(S)$"),
        ("suavidad_R", r"Suavidad $R(S) = 1 - \frac{1}{1+\sigma^2}$"),
        ("uniformidad", r"Uniformidad $U(S) = \sum p^2(i)$"),
        ("entropia", r"Entropía $E(S) = -\sum p(i)\log_2 p(i)$"),
        ("asimetria", r"Asimetría $\mathrm{Asim}(S)$"),
        ("curtosis", r"Curtosis $\mathrm{Kurt}(S)$"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6))
    fig.suptitle(
        f"Versión A — Mapas de Textura de Primer Orden (w=11×11, L=32) | {species_label}",
        fontsize=13.5,
        fontweight="bold",
        color="#1A4D2E",
        y=0.98,
    )

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("(a) Imagen Original RGB", fontsize=10.5, fontweight="bold")
    axes[0, 0].axis("off")

    slots = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)]
    letters = ["(b)", "(c)", "(d)", "(e)", "(f)", "(g)"]
    for (r, c), letter, (key, label) in zip(slots, letters, titles):
        ax = axes[r, c]
        im = ax.imshow(_norm_vis(feats[key]), cmap="viridis")
        ax.set_title(f"{letter} {label}", fontsize=10.0)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    m = tex_a_res["metrics_raw"]
    axes[1, 3].imshow(_overlay_mask(rgb, tex_a_res["mask_raw"]))
    axes[1, 3].set_title(
        f"(h) K-Means Versión A (K=2)\nÁrea={m['area_pct']:.1f}%, Huecos={m['holes']}",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[1, 3].axis("off")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93], h_pad=1.8, w_pad=0.8)
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_glcm_maps_figure(
    rgb: np.ndarray,
    tex_b_res: Dict[str, Any],
    species_label: str,
    out_path: Path,
) -> None:
    """Visualiza original + 5 descriptores GLCM (2do orden) + cluster map + K-Means B."""
    feats = tex_b_res["features"]
    titles = [
        ("contraste", r"Contraste $\sum (i-j)^2 p(i,j)$"),
        ("disimilitud", r"Disimilitud $\sum |i-j| p(i,j)$"),
        ("homogeneidad_IDM", r"Homogeneidad (IDM)"),
        ("ASM", r"ASM / Energía $\sum p(i,j)^2$"),
        ("entropia_GLCM", r"Entropía GLCM"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6))
    fig.suptitle(
        f"Versión B — Mapas de Textura de Segundo Orden GLCM (w=11×11, L=16, d=1, 4 ángulos) | {species_label}",
        fontsize=13.0,
        fontweight="bold",
        color="#1A4D2E",
        y=0.98,
    )

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("(a) Imagen Original RGB", fontsize=10.5, fontweight="bold")
    axes[0, 0].axis("off")

    slots = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]
    letters = ["(b)", "(c)", "(d)", "(e)", "(f)"]
    for (r, c), letter, (key, label) in zip(slots, letters, titles):
        ax = axes[r, c]
        im = ax.imshow(_norm_vis(feats[key]), cmap="magma")
        ax.set_title(f"{letter} {label}", fontsize=10.0)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    m_raw = tex_b_res["metrics_raw"]
    axes[1, 2].imshow(_overlay_mask(rgb, tex_b_res["mask_raw"]))
    axes[1, 2].set_title(
        f"(g) K-Means Versión B (raw)\nÁrea={m_raw['area_pct']:.1f}%, Huecos={m_raw['holes']}",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[1, 2].axis("off")

    m_ref = tex_b_res["metrics_refined"]
    axes[1, 3].imshow(_overlay_mask(rgb, tex_b_res["mask_refined"]))
    axes[1, 3].set_title(
        f"(h) Versión B + Morfología\nÁrea={m_ref['area_pct']:.1f}%, Huecos={m_ref['holes']}",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[1, 3].axis("off")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93], h_pad=1.8, w_pad=0.8)
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 2. PANEL DETALLADO 2x4 POR CASO
# =============================================================================

def generate_case_comparison_figure(
    case: Dict[str, Any],
    out_path: Path,
) -> None:
    """Panel 2x4 comparando Parcial 2, Textura A, Textura B y Esquema Mejorado."""
    rgb = case["rgb"]
    panels = [
        ("(a) Original RGB\n" + case["short_species"], rgb, False),
        (
            f"(b) P2: Canny\nÁrea={case['p2_canny']['metrics']['area_pct']:.1f}%, H={case['p2_canny']['metrics']['holes']}",
            _overlay_mask(rgb, case["p2_canny"]["mask"]),
            False,
        ),
        (
            f"(c) P2: Otsu (canal a*)\nÁrea={case['p2_otsu']['metrics']['area_pct']:.1f}%, H={case['p2_otsu']['metrics']['holes']}",
            _overlay_mask(rgb, case["p2_otsu"]["mask"]),
            False,
        ),
        (
            f"(d) P2: K-Means (Lab)\nÁrea={case['p2_kmeans']['metrics']['area_pct']:.1f}%, H={case['p2_kmeans']['metrics']['holes']}",
            _overlay_mask(rgb, case["p2_kmeans"]["mask"]),
            False,
        ),
        (
            f"(e) Textura A (1er orden, raw)\nÁrea={case['tex_a']['metrics_raw']['area_pct']:.1f}%, H={case['tex_a']['metrics_raw']['holes']}",
            _overlay_mask(rgb, case["tex_a"]["mask_raw"]),
            False,
        ),
        (
            f"(f) Textura B (GLCM, raw)\nÁrea={case['tex_b']['metrics_raw']['area_pct']:.1f}%, H={case['tex_b']['metrics_raw']['holes']}",
            _overlay_mask(rgb, case["tex_b"]["mask_raw"]),
            False,
        ),
        (
            f"(g) Textura A + Morfología\nÁrea={case['tex_a']['metrics_refined']['area_pct']:.1f}%, H={case['tex_a']['metrics_refined']['holes']}",
            _overlay_mask(rgb, case["tex_a"]["mask_refined"]),
            False,
        ),
        (
            f"(h) {case['improved']['name']}\nÁrea={case['improved']['metrics']['area_pct']:.1f}%, H={case['improved']['metrics']['holes']} ({case['improved']['metrics']['time_ms']:.0f} ms)",
            _overlay_mask(rgb, case["improved"]["mask"]),
            True,
        ),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.0))
    fig.suptitle(
        f"{case['complexity_label']} — {case['short_species']} ({case['filename']})",
        fontsize=13.5,
        fontweight="bold",
        color="#1A4D2E",
        y=0.98,
    )

    for ax, (title, img, highlight) in zip(axes.flat, panels):
        ax.imshow(img)
        ax.set_title(
            title,
            fontsize=9.8,
            fontweight="bold" if highlight else "normal",
            color="#1B5E20" if highlight else "#212121",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        if highlight:
            for spine in ax.spines.values():
                spine.set_edgecolor("#1B5E20")
                spine.set_linewidth(3.0)
        else:
            for spine in ax.spines.values():
                spine.set_visible(False)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93], h_pad=1.8, w_pad=0.8)
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 3. TABLA VISUAL COMPARATIVA GLOBAL (3 FILAS x 6 COLUMNAS)
# =============================================================================

def generate_global_comparison_figure(
    cases: List[Dict[str, Any]],
    title: str,
    out_path: Path,
) -> None:
    """Matriz comparativa (N casos x 6 métodos) para vista ejecutiva."""
    col_titles = [
        "Original",
        "P2: Otsu (a*)",
        "P2: K-Means (Lab)",
        "Textura A\n(1er Orden)",
        "Textura B\n(2do Orden GLCM)",
        "Esquema Mejorado\n(Propuesto)",
    ]
    n = len(cases)
    fig, axes = plt.subplots(n, 6, figsize=(16.5, 3.05 * n + 0.6))
    if n == 1:
        axes = axes[None, :]
    fig.suptitle(title, fontsize=14.0, fontweight="bold", color="#1A4D2E", y=0.99)

    for r, case in enumerate(cases):
        rgb = case["rgb"]
        imgs = [
            rgb,
            _overlay_mask(rgb, case["p2_otsu"]["mask"]),
            _overlay_mask(rgb, case["p2_kmeans"]["mask"]),
            _overlay_mask(rgb, case["tex_a"]["mask_raw"]),
            _overlay_mask(rgb, case["tex_b"]["mask_raw"]),
            _overlay_mask(rgb, case["improved"]["mask"]),
        ]
        for c, img in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(img)
            if r == 0:
                ax.set_title(
                    col_titles[c],
                    fontsize=10.8,
                    fontweight="bold",
                    color="#1B5E20" if c == 5 else "#212121",
                )
            if c == 0:
                ax.set_ylabel(
                    f"{case['complexity_label']}\n({case['short_species']})",
                    fontsize=9.5,
                    fontweight="bold",
                    color="#1A4D2E",
                )
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 5:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#1B5E20")
                    sp.set_linewidth(2.5)
            else:
                for sp in ax.spines.values():
                    sp.set_visible(False)

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 4. GRÁFICA CUANTITATIVA DE MÉTRICAS
# =============================================================================

def generate_metrics_chart(
    cases: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Gráfica comparativa de huecos internos y separabilidad de Fisher."""
    short_map = {
        "Raspberry (Sana)": "Raspberry",
        "Grape (Black Rot)": "Grape\nBlack Rot",
        "Corn (Gray Leaf Spot)": "Corn\nGLSp",
        "Potato (Sana)": "Potato",
        "Apple (Scab)": "Apple\nScab",
        "Strawberry (Leaf Scorch)": "Strawberry\nScorch",
    }
    labels = [f"{c['complexity_short']}\n{short_map.get(c['short_species'], c['short_species'])}" for c in cases]
    x = np.arange(len(cases))
    w = 0.16

    methods = [
        ("P2: Otsu (a*)",        lambda c: c["p2_otsu"]["metrics"],      "#90A4AE"),
        ("P2: K-Means (Lab)",    lambda c: c["p2_kmeans"]["metrics"],    "#78909C"),
        ("Textura A (1er Ord.)", lambda c: c["tex_a"]["metrics_raw"],    "#AB47BC"),
        ("Textura B (GLCM)",     lambda c: c["tex_b"]["metrics_raw"],    "#FB8C00"),
        ("Esquema Mejorado",     lambda c: c["improved"]["metrics"],     "#2E7D32"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 4.8))
    fig.suptitle(
        "Evaluación Cuantitativa: Integridad de la Máscara y Separabilidad Cromática (6 Imágenes)",
        fontsize=13.0,
        fontweight="bold",
        color="#1A4D2E",
        y=1.01,
    )

    # Panel 1: Huecos internos (menos es mejor; 0 = sin perforaciones de lesiones)
    for idx, (m_name, getter, color) in enumerate(methods):
        vals = [getter(c)["holes"] for c in cases]
        ax1.bar(x + (idx - 2) * w, vals, width=w, label=m_name, color=color, edgecolor="white")
    ax1.set_title("Huecos Internos Detectados (Menor es Mejor; 0 = Óptimo)", fontsize=10.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Número de huecos internos (≥ 5 px)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.3, loc="upper left")

    # Panel 2: Separabilidad de Fisher en plano (a*, b*) (mayor es mejor)
    for idx, (m_name, getter, color) in enumerate(methods):
        vals = [getter(c)["fisher_ab"] for c in cases]
        ax2.bar(x + (idx - 2) * w, vals, width=w, label=m_name, color=color, edgecolor="white")
    ax2.set_title("Separabilidad de Fisher Hoja/Fondo en (a*, b*) (Mayor es Mejor)", fontsize=10.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("Índice de Fisher $J_{ab}$")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8.3, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
