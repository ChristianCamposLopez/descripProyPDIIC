"""Generación de diagramas de flujo — Parcial 3.

Produce diagramas de bloques claros y de alta resolución con todos los
parámetros relevantes para cada nivel de complejidad y para los segmentadores
basados en texturas (Versión A: 1er orden; Versión B: 2do orden GLCM).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches


# Paleta sobria y académica (coherente con Beamer DarkGreen / AccentOrange)
COLORS = {
    "entrada": ("#E8F4F8", "#1565C0"),
    "preproc": ("#E3F2FD", "#1976D2"),
    "textura": ("#F3E5F5", "#6A1B9A"),
    "segm":    ("#FFF3E0", "#E65100"),
    "post":    ("#FCE4EC", "#AD1457"),
    "salida":  ("#E8F5E9", "#1B5E20"),
}


def _draw_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    body: str,
    kind: str = "preproc",
    fontsize: float = 9.0,
) -> None:
    fc, ec = COLORS.get(kind, ("#F5F5F5", "#424242"))
    box = patches.FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=2.0,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy + h * 0.22,
        title,
        ha="center",
        va="center",
        fontsize=fontsize + 0.5,
        fontweight="bold",
        color=ec,
    )
    ax.text(
        cx,
        cy - h * 0.14,
        body,
        ha="center",
        va="center",
        fontsize=fontsize - 0.5,
        color="#212121",
        linespacing=1.25,
    )


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#37474F", mutation_scale=14),
    )


def _draw_linear_flow(
    title: str,
    steps: List[Tuple[str, str, str]],
    out_path: Path,
) -> None:
    """Dibuja un diagrama vertical limpio con n cajas espaciadas uniformemente."""
    n = len(steps)
    fig, ax = plt.subplots(figsize=(9.5, 1.35 * n + 0.6))
    ax.set_title(title, fontsize=12.5, fontweight="bold", color="#1A4D2E", pad=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    top, bottom = 0.90, 0.10
    ys = [top - i * (top - bottom) / (n - 1) for i in range(n)]
    box_h = min(0.14, (top - bottom) / (n - 1) * 0.64)
    box_w = 0.86

    for i, (stage, body, kind) in enumerate(steps):
        _draw_box(ax, 0.5, ys[i], box_w, box_h, stage, body, kind=kind, fontsize=9.2)
        if i < n - 1:
            _arrow(ax, 0.5, ys[i] - box_h / 2.0 - 0.012, 0.5, ys[i + 1] + box_h / 2.0 + 0.015)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_texture_dual_flowchart(out_path: Path) -> None:
    """Diagrama paralelo comparando Versión A (1er orden) y Versión B (2do orden GLCM)."""
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    ax.set_title(
        "Segmentadores Basados en Texturas: Versión A (1er Orden) vs Versión B (2do Orden GLCM)",
        fontsize=12.5,
        fontweight="bold",
        color="#1A4D2E",
        pad=10,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Entrada y preprocesamiento común
    _draw_box(
        ax, 0.50, 0.91, 0.68, 0.11,
        "1. Entrada y Preprocesamiento Común",
        "Imagen RGB (256x256) -> Escala de grises -> Filtro Mediana 3x3 (preserva textura fina)",
        kind="preproc", fontsize=9.0,
    )

    # Rama izquierda: Versión A
    _draw_box(
        ax, 0.25, 0.68, 0.44, 0.20,
        "2A. Versión A: Textura de 1er Orden",
        "Ventana deslizante w = 11x11, L = 32 niveles\n"
        "6 estadísticos del histograma local p(i):\n"
        "Media, Suavidad R, Uniformidad U, Entropía E,\n"
        "Asimetría y Curtosis (cálculo exacto por boxFilter)",
        kind="textura", fontsize=8.5,
    )

    # Rama derecha: Versión B
    _draw_box(
        ax, 0.75, 0.68, 0.44, 0.20,
        "2B. Versión B: Textura de 2do Orden (GLCM)",
        "Ventana w = 11x11, L = 16 niveles, d = 1\n"
        "GLCM simétrica promediada en θ ∈ {0°, 45°, 90°, 135°}\n"
        "5 estadísticos de Haralick:\n"
        "Contraste, Disimilitud, IDM, ASM (Energía), Entropía",
        kind="textura", fontsize=8.5,
    )

    # Estandarización + K-Means
    _draw_box(
        ax, 0.25, 0.42, 0.44, 0.14,
        "3A. Normalización Z-Score + K-Means",
        "Vector F = 6 dims (media=0, std=1)\n"
        "K = 2, KMEANS_PP_CENTERS, attempts = 8, eps = 0.1",
        kind="segm", fontsize=8.5,
    )
    _draw_box(
        ax, 0.75, 0.42, 0.44, 0.14,
        "3B. Normalización Z-Score + K-Means",
        "Vector F = 5 dims (media=0, std=1)\n"
        "K = 2, KMEANS_PP_CENTERS, attempts = 8, eps = 0.1",
        kind="segm", fontsize=8.5,
    )

    # Selección de fondo y refinamiento
    _draw_box(
        ax, 0.50, 0.22, 0.80, 0.12,
        "4. Identificación de Fondo (Prior de Borde) y Post-procesamiento",
        "Anillo perimetral de 8 px identifica cluster(s) de fondo -> Máscara cruda (raw)\n"
        "Refinamiento opcional: Apertura + 2x Cierre elíptico 5x5 + Relleno de huecos",
        kind="post", fontsize=8.8,
    )

    # Salida
    _draw_box(
        ax, 0.50, 0.06, 0.68, 0.09,
        "5. Salida: Mapa de Clusters, Máscara Foliar y Métricas",
        "Evaluación intrínseca: Área (%), Huecos internos, Compacidad C(S), Fisher y Tiempo (ms)",
        kind="salida", fontsize=8.8,
    )

    # Flechas
    _arrow(ax, 0.35, 0.84, 0.25, 0.795)
    _arrow(ax, 0.65, 0.84, 0.75, 0.795)
    _arrow(ax, 0.25, 0.565, 0.25, 0.505)
    _arrow(ax, 0.75, 0.565, 0.75, 0.505)
    _arrow(ax, 0.25, 0.335, 0.35, 0.295)
    _arrow(ax, 0.75, 0.335, 0.65, 0.295)
    _arrow(ax, 0.50, 0.145, 0.50, 0.12)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_all_flowcharts(dirs: Dict[str, Path]) -> None:
    """Genera los 4 diagramas de flujo requeridos para el Parcial 3."""
    fc_dir = dirs["flowcharts"]

    _draw_linear_flow(
        "Esquema Mejorado — Complejidad Baja (Fondo Homogéneo, Hoja Sana)",
        [
            ("1. Entrada", "Imagen RGB foliar 256×256 px (fondo uniforme neutro, hoja verde continua).", "entrada"),
            ("2. Preprocesamiento Combinado", "Filtro Mediana (3×3) -> Suavizado Gaussiano (5×5, σ = 1.0) -> Espacios L*a*b* y HSV.", "preproc"),
            ("3. Segmentación Fusionada", "Otsu invertido en canal a* (verde)  ∪  [Otsu en Saturación S  ∩  (a* < 138)].", "segm"),
            ("4. Refinamiento Morfológico", "Apertura + Cierre (elipse 5×5) -> Relleno de huecos (floodFill) -> Comp. ≥ 15%.", "post"),
            ("5. Salida Segmentada", "Máscara foliar limpia sin perforaciones de nervaduras ni ruido en el fondo.", "salida"),
        ],
        fc_dir / "flujo_baja_p3.png",
    )

    _draw_linear_flow(
        "Esquema Mejorado — Complejidad Media (Lesiones Necróticas y Sombras)",
        [
            ("1. Entrada", "Imagen RGB 256×256 px con manchas necróticas/clorosis y sombras proyectadas.", "entrada"),
            ("2. Filtrado Preservador de Bordes", "Filtro Bilateral (d=7, σc=50, σs=50) + CLAHE sobre L* (clip=2.0, grid 8×8).", "preproc"),
            ("3. Rasgos Cromático-Texturales (1er Orden)", "Canales [a*, b*, S] (sin L* crudo → invarianza a sombra) + Textura 1er orden (w=9, L=32: E, R).", "textura"),
            ("4. Agrupamiento Híbrido K-Means", "Z-Score ponderado [1.6, 1.2, 1.4, 0.7, 0.5] -> K-Means (K=3, pp_centers) + Prior de borde (8 px).", "segm"),
            ("5. Post-procesamiento y Salida", "Apertura 5×5 + 2× Cierre 5×5 + Relleno de huecos + Comp. ≥ 20% → Hoja completa sin huecos.", "salida"),
        ],
        fc_dir / "flujo_media_p3.png",
    )

    _draw_linear_flow(
        "Esquema Mejorado — Complejidad Alta (Necrosis Severa / Fondo Complejo)",
        [
            ("1. Entrada", "Imagen RGB 256×256 px con pérdida severa de clorofila o fondo con bajo contraste.", "entrada"),
            ("2. Preprocesamiento Robusto", "Filtro Bilateral (d=9, σc=65, σs=65) + CLAHE sobre L* (clip=2.5, grid 8×8).", "preproc"),
            ("3. Rasgos Cromático-Texturales (2do Orden GLCM)", "Canales [a*, b*, S] + GLCM (w=9, L=16, d=1, θ=0°/45°/90°/135°): Entropía GLCM e IDM.", "textura"),
            ("4. Etapa 1: K-Means Híbrido (K=3)", "Z-Score ponderado [1.5, 1.3, 1.5, 0.8, 0.6] -> Prior de borde + filtro fondo (S < 55) → Máscara inicial.", "segm"),
            ("5. Etapa 2: Refinamiento GrabCut", "Trimap morfológico (erosión/dilatación 11×11) -> GrabCut (5 iter. sobre imagen bilateral).", "post"),
            ("6. Salida Final", "Cierre 5×5 + Relleno de huecos + Comp. ≥ 20% → Máscara precisa incluso sin pigmento verde.", "salida"),
        ],
        fc_dir / "flujo_alta_p3.png",
    )

    draw_texture_dual_flowchart(fc_dir / "flujo_texturas_AB.png")
