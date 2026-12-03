"""Genera la presentación en formato PowerPoint (.pptx) del Tercer Parcial.

Replica exactamente las 5 secciones de la rúbrica y las figuras generadas
en ``parcial3/resultados/`` en formato widescreen 16:9.

Uso:
    python parcial3/presentacion/generar_pptx.py
"""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "parcial3" / "resultados"
OUT_PPTX = Path(__file__).resolve().parent / "Presentacion_Tercer_Parcial_Segmentacion_Texturas.pptx"

COLOR_PRIMARY = RGBColor(26, 77, 46)      # Verde oscuro UTM (#1A4D2E)
COLOR_SECONDARY = RGBColor(79, 111, 82)   # Verde oliva (#4F6F52)
COLOR_ACCENT = RGBColor(232, 110, 56)     # Naranja (#E86E38)
COLOR_DARK = RGBColor(33, 33, 33)
COLOR_MUTED = RGBColor(90, 95, 100)
COLOR_SOFT = RGBColor(242, 247, 244)
COLOR_WHITE = RGBColor(255, 255, 255)


def add_banner(slide, title: str, subtitle: str = "") -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = COLOR_PRIMARY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.08), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = COLOR_ACCENT
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.12), Inches(12.1), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = COLOR_WHITE
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = RGBColor(220, 235, 225)
        p2.space_before = Pt(2)


def add_footer(slide, page_num: int) -> None:
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(12.1), Inches(0.3))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = f"Universidad Tecnológica de la Mixteca  |  PDI — Tercer Parcial  |  Christian Josué Campos López        {page_num}"
    p.font.size = Pt(9.5)
    p.font.color.rgb = COLOR_MUTED
    p.alignment = PP_ALIGN.RIGHT


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    from PIL import Image
    if not img_path.exists():
        return
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), Inches(w), Inches(h))


def add_card(slide, left: float, top: float, w: float, h: float, title: str, bullets: list[str], title_color=COLOR_PRIMARY) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    rect.fill.solid()
    rect.fill.fore_color.rgb = COLOR_SOFT
    rect.line.color.rgb = title_color
    rect.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.12), Inches(w - 0.36), Inches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = title_color
    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(11.2)
        p.font.color.rgb = COLOR_DARK
        p.space_before = Pt(5)


def build_pptx() -> None:
    metrics = json.loads((RES / "metricas_parcial3.json").read_text(encoding="utf-8"))
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    page = 0

    def new_slide(title: str = "", subtitle: str = ""):
        nonlocal page
        page += 1
        sl = prs.slides.add_slide(blank)
        if title:
            add_banner(sl, title, subtitle)
            add_footer(sl, page)
        return sl

    # 1. Portada
    sl1 = new_slide()
    bg = sl1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = COLOR_PRIMARY
    bg.line.fill.background()
    stripe = sl1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.35), Inches(13.333), Inches(0.1))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = COLOR_ACCENT
    stripe.line.fill.background()

    tb = sl1.shapes.add_textbox(Inches(0.9), Inches(1.1), Inches(11.5), Inches(5.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "UNIVERSIDAD TECNOLÓGICA DE LA MIXTECA"
    p.font.size = Pt(17)
    p.font.bold = True
    p.font.color.rgb = RGBColor(200, 225, 208)

    p2 = tf.add_paragraph()
    p2.text = "PROCESAMIENTO DIGITAL DE IMÁGENES  •  TERCER PARCIAL"
    p2.font.size = Pt(13)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_ACCENT
    p2.space_before = Pt(8)

    p3 = tf.add_paragraph()
    p3.text = "Mejora de Segmentación y Segmentadores\nBasados en Texturas (1er y 2do Orden)"
    p3.font.size = Pt(34)
    p3.font.bold = True
    p3.font.color.rgb = COLOR_WHITE
    p3.space_before = Pt(24)

    p4 = tf.add_paragraph()
    p4.text = (
        "Esquemas Híbridos por Complejidad  |  Versión A (1er Orden)  |  Versión B (GLCM)\n\n"
        "Alumno: Christian Josué Campos López  —  Grupo: 902-A\n"
        "Profesora: Dra. Verónica Rodríguez López"
    )
    p4.font.size = Pt(14)
    p4.font.color.rgb = RGBColor(235, 242, 238)
    p4.space_before = Pt(42)

    # 2. Sección 1: Datos (Tabla)
    sl2 = new_slide("1. Datos: New Plant Diseases Dataset (Augmented)", "Descripción del origen, contenido y distribución del conjunto de imágenes")
    add_card(
        sl2, 0.6, 1.4, 4.7, 5.4,
        "Origen y Contenido",
        [
            "Dataset público de hojas sanas y enfermas de 14 especies agrícolas (manzana, uva, maíz, papa, tomate, fresa, frambuesa, etc.).",
            "Derivado de PlantVillage con aumento de datos (rotaciones y volteos) capturado en condiciones controladas de laboratorio.",
            "Permite evaluar segmentación foliar previa a la detección y clasificación de plagas.",
            "En este parcial se evalúan 6 hojas limpias (2 por cada nivel de complejidad: Baja, Media y Alta).",
        ],
    )

    rows_data = [
        ("Elemento", "Descripción / Valor"),
        ("Nombre del conjunto", "New Plant Diseases Dataset (Augmented)"),
        ("Fuente", "Kaggle (vipoooool) / PlantVillage"),
        ("Formato y resolución", "JPEG (.jpg), 256 × 256 píxeles"),
        ("Espacio de color", "RGB, 3 canales (24 bits/píxel)"),
        ("Total de imágenes", "87,900 imágenes (0 errores)"),
        ("Categorías", "38 clases + 1 conjunto test"),
        ("Entrenamiento / Validación", "70,295 (80%) / 17,572 (20%)"),
        ("Prueba (test)", "33 imágenes sin etiqueta"),
        ("Muestras P3", "6 hojas (3 principales + 3 validación)"),
    ]
    tbl_shape = sl2.shapes.add_table(len(rows_data), 2, Inches(5.6), Inches(1.4), Inches(7.1), Inches(5.4))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(2.6)
    tbl.columns[1].width = Inches(4.5)
    for r_idx, (k, v) in enumerate(rows_data):
        for c_idx, val in enumerate((k, v)):
            cell = tbl.cell(r_idx, c_idx)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(11.5)
            if r_idx == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = COLOR_PRIMARY
                p.font.bold = True
                p.font.color.rgb = COLOR_WHITE
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = COLOR_SOFT if r_idx % 2 == 1 else COLOR_WHITE
                p.font.bold = (c_idx == 0)
                p.font.color.rgb = COLOR_DARK

    # 3. Sección 2: Clasificación por Complejidad
    sl3 = new_slide("2. Clasificación de Imágenes según su Complejidad", "Criterios visuales y fallos diagnosticados en los métodos del Parcial 2")
    add_card(
        sl3, 0.6, 1.4, 3.85, 5.4,
        "COMPLEJIDAD BAJA",
        [
            "Fondo: Homogéneo neutro (gris/blanco), iluminación difusa uniforme.",
            "Hoja: Tejido verde sano continuo, bordes definidos.",
            "Fallo en P2: K-Means Lab fragmenta nervaduras por reflejos en L*.",
            "Muestras P3: Raspberry (Sana) y Potato (Sana).",
        ],
        COLOR_SECONDARY,
    )
    add_card(
        sl3, 4.74, 1.4, 3.85, 5.4,
        "COMPLEJIDAD MEDIA",
        [
            "Fondo: Liso pero con sombras proyectadas duras o gradientes de luz.",
            "Hoja: Lesiones necróticas oscuras/cafés y brillos especulares.",
            "Fallo en P2: Otsu (a*) perfora las manchas (2-6 huecos); K-Means absorbe sombras.",
            "Muestras P3: Grape (Black Rot) y Apple (Scab).",
        ],
        COLOR_ACCENT,
    )
    add_card(
        sl3, 8.88, 1.4, 3.85, 5.4,
        "COMPLEJIDAD ALTA",
        [
            "Fondo: Bajo contraste o textura visible con sombras densas.",
            "Hoja: Pérdida grave de clorofila (marrón, gris o rojo) y necrosis extensa.",
            "Fallo en P2: Otsu (a*) y K-Means colapsan (17-26 huecos, pérdida >40%).",
            "Muestras P3: Corn (Gray Leaf Spot) y Strawberry (Leaf Scorch).",
        ],
        COLOR_PRIMARY,
    )

    # 4. Fundamento Texturas A y B
    sl4 = new_slide("3.1 Descriptores de Textura: Versión A (1er Orden) y Versión B (GLCM)", "Basados en el material de curso PDI 2027-A (Dra. Verónica Rodríguez López)")
    add_card(
        sl4, 0.6, 1.4, 5.9, 5.4,
        "Versión A — Estadísticos de Primer Orden (w=11×11, L=32)",
        [
            "Se calculan del histograma local p(i) en cada ventana centrada en el píxel (cálculo exacto con filtros de caja):",
            "Media μ(S) = Σ i·p(i) y Varianza σ² = Σ (i − μ)² p(i).",
            "Suavidad R(S) = 1 − 1 / (1 + σ²(S)).",
            "Uniformidad U(S) = Σ p²(i) (máxima en regiones homogéneas).",
            "Entropía E(S) = −Σ p(i)·log₂ p(i) (0 en regiones homogéneas).",
            "Asimetría Asim(S) = (1/σ³) Σ (i−μ)³ p(i) y Curtosis = (1/σ⁴) Σ (i−μ)⁴ p(i) − 3.",
            "Vector F=6 estandarizado (Z-Score) → K-Means (K=2, pp_centers).",
        ],
        RGBColor(106, 27, 154),
    )
    add_card(
        sl4, 6.8, 1.4, 5.9, 5.4,
        "Versión B — Matriz de Co-ocurrencia GLCM (w=11×11, L=16, d=1)",
        [
            "Considera la posición relativa entre pares de píxeles con distancia d=1 y orientaciones θ ∈ {0°, 45°, 90°, 135°} (promediadas, matriz simétrica):",
            "Contraste = ΣΣ (i − j)² p(i, j)  (penaliza cuadráticamente diferencias).",
            "Disimilitud = ΣΣ |i − j| p(i, j)  (ponderación lineal).",
            "Homogeneidad (IDM) = ΣΣ p(i, j) / (1 + (i − j)²).",
            "Segundo Momento Angular (ASM / Energía) = ΣΣ p(i, j)².",
            "Entropía GLCM = −ΣΣ p(i, j)·log₂ p(i, j).",
            "Vector F=5 estandarizado (Z-Score) → K-Means (K=2, pp_centers).",
        ],
        COLOR_ACCENT,
    )

    # 5. Diagrama dual Texturas A y B
    sl5 = new_slide("3.2 Diagrama de Flujo: Segmentadores de Textura (Versiones A y B)", "Extracción por ventana deslizante, normalización Z-Score, K-Means y prior de borde")
    add_picture_fit(sl5, RES / "diagramas" / "flujo_texturas_AB.png", 0.5, 1.25, 12.3, 5.75)

    # 6. Mapas Versión A
    sl6 = new_slide("3.3 Mapas de Textura — Versión A (Primer Orden)", "Visualización de los 6 descriptores locales sobre Corn (Gray Leaf Spot)")
    add_picture_fit(sl6, RES / "texturas" / "descriptores_orden1_corn.png", 0.4, 1.25, 12.5, 5.75)

    # 7. Mapas Versión B
    sl7 = new_slide("3.4 Mapas de Textura — Versión B (Segundo Orden GLCM)", "Visualización de los 5 descriptores de Haralick promediados en 4 ángulos sobre Corn (Gray Leaf Spot)")
    add_picture_fit(sl7, RES / "texturas" / "descriptores_orden2_glcm_corn.png", 0.4, 1.25, 12.5, 5.75)

    # 8-10. Diagramas de flujo Baja / Media / Alta
    flow_specs = [
        (
            "3.5 Esquema Mejorado — Complejidad Baja",
            "Preprocesamiento suave + fusión cromática Otsu(a*) ∪ Otsu(S) + morfología",
            RES / "diagramas" / "flujo_baja_p3.png",
            [
                "Filtro Mediana 3×3 + Gaussiano 5×5 (σ = 1.0).",
                "Otsu invertido en canal a* (T* = 121-122).",
                "Otsu en Saturación S (T* = 83-95) con guarda a* < 138.",
                "Morfología: Apertura + Cierre con elipse 5×5.",
                "Relleno de huecos (floodFill) + comp. ≥ 15%.",
                "Tiempo promedio: 1.3 ms por imagen.",
            ],
        ),
        (
            "3.6 Esquema Mejorado — Complejidad Media",
            "Bilateral + CLAHE(L*) + K-Means híbrido [a*, b*, S, Entropía, Suavidad] (invariante a sombra)",
            RES / "diagramas" / "flujo_media_p3.png",
            [
                "Filtro Bilateral: d = 7, σc = 50, σs = 50.",
                "CLAHE sobre luminancia L*: clipLimit = 2.0, grid 8×8.",
                "Textura 1er orden sobre L_eq: w = 9, L = 32 (E, R).",
                "K-Means híbrido (K=3) en [a*, b*, S, E, R] (sin L* crudo).",
                "Pesos Z-Score: [1.6, 1.2, 1.4, 0.7, 0.5]; prior borde 8 px.",
                "Apertura 5×5 + 2× Cierre 5×5 + relleno (≈ 45 ms).",
            ],
        ),
        (
            "3.7 Esquema Mejorado — Complejidad Alta",
            "Bilateral + CLAHE + K-Means [a*, b*, S, E_GLCM, IDM] + Refinamiento GrabCut",
            RES / "diagramas" / "flujo_alta_p3.png",
            [
                "Filtro Bilateral: d = 9, σc = 65, σs = 65.",
                "CLAHE sobre L*: clipLimit = 2.5, grid 8×8.",
                "GLCM: w = 9, L = 16, d = 1, θ = 0°/45°/90°/135° (E_GLCM, IDM).",
                "Etapa 1: K-Means (K=3), pesos [1.5, 1.3, 1.5, 0.8, 0.6], filtro fondo S < 55.",
                "Etapa 2: Trimap morfológico 11×11 + GrabCut (5 iteraciones).",
                "Cierre 5×5 + relleno + comp. ≥ 20% (≈ 257 ms).",
            ],
        ),
    ]
    for title, sub, img_p, params in flow_specs:
        sl = new_slide(title, sub)
        add_picture_fit(sl, img_p, 0.5, 1.3, 7.6, 5.6)
        add_card(sl, 8.3, 1.45, 4.45, 5.2, "Parámetros Reportados", params, COLOR_PRIMARY)

    # 11-13. Resultados Casos 1, 2, 3
    case_slides = [
        ("4.1 Resultados — Caso 1: Complejidad Baja (Raspberry Sana)", "Comparativa 2×4: Baselines P2 vs Textura A/B vs Esquema Mejorado", "caso_baja_1.png"),
        ("4.2 Resultados — Caso 2: Complejidad Media (Grape Black Rot)", "Eliminación de huecos en lesiones necróticas y descarte de sombra proyectada", "caso_media_1.png"),
        ("4.3 Resultados — Caso 3: Complejidad Alta (Corn Gray Leaf Spot)", "Recuperación completa de lámina con pérdida severa de clorofila mediante textura y fusión", "caso_alta_1.png"),
    ]
    for title, sub, fname in case_slides:
        sl = new_slide(title, sub)
        add_picture_fit(sl, RES / "comparaciones" / fname, 0.35, 1.25, 12.6, 5.75)

    # 14. Comparativa Global Principales
    sl14 = new_slide("4.4 Comparativa Global — 3 Casos Principales", "Vista consolidada de los 3 niveles de complejidad (Baja, Media y Alta)")
    add_picture_fit(sl14, RES / "comparaciones" / "comparativa_global_p3.png", 0.35, 1.25, 12.6, 5.75)

    # 15. Comparativa Validación (3 imágenes adicionales)
    sl15 = new_slide("4.5 Validación Adicional — 3 Imágenes Extra (6 Casos en Total)", "Comprobación de generalización en Potato (Sana), Apple (Scab) y Strawberry (Leaf Scorch)")
    add_picture_fit(sl15, RES / "comparaciones" / "comparativa_adicional_p3.png", 0.35, 1.25, 12.6, 5.75)

    # 16. Métricas cuantitativas
    sl16 = new_slide("4.6 Evaluación Cuantitativa (Promedio en 6 Imágenes)", "Reducción total de huecos internos, mejora de circularidad C(S) y separabilidad de Fisher")
    add_picture_fit(sl16, RES / "graficas" / "metricas_comparativas.png", 0.4, 1.22, 12.5, 3.65)

    summary_rows = [
        ("Método", "Huecos", "Comp.", "Circularidad C(S)", "Fisher J_ab", "Tiempo (ms)"),
        ("P2: Otsu (canal a*)", "9.0", "1.8", "0.492", "14.34", "0.9"),
        ("P2: K-Means (L*a*b*)", "9.2", "7.3", "0.262", "2.17", "56.6"),
        ("Textura A (1er Orden raw / +morf)", "21.3 / 0.0", "2.5 / 1.0", "0.513 / 0.604", "4.01 / 5.75", "38.1 / 38.8"),
        ("Textura B (GLCM raw / +morf)", "21.2 / 0.0", "9.2 / 1.0", "0.428 / 0.513", "2.23 / 5.30", "101.5 / 102.3"),
        ("Esquema Mejorado (Propuesto)", "0.0", "1.0", "0.632", "13.99", "101.0"),
    ]
    t2 = sl16.shapes.add_table(len(summary_rows), 6, Inches(0.6), Inches(4.95), Inches(12.1), Inches(2.05)).table
    widths = [3.9, 1.5, 1.3, 1.9, 1.7, 1.8]
    for i, w in enumerate(widths):
        t2.columns[i].width = Inches(w)
    for r_idx, row in enumerate(summary_rows):
        for c_idx, val in enumerate(row):
            cell = t2.cell(r_idx, c_idx)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(10.5)
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            if r_idx == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = COLOR_PRIMARY
                p.font.bold = True
                p.font.color.rgb = COLOR_WHITE
            elif r_idx == len(summary_rows) - 1:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(218, 240, 224)
                p.font.bold = True
                p.font.color.rgb = COLOR_PRIMARY
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = COLOR_SOFT if r_idx % 2 == 1 else COLOR_WHITE
                p.font.color.rgb = COLOR_DARK

    # 17. Conclusiones
    sl17 = new_slide("4.7 Discusión Crítica y Conclusiones", "Lecciones clave sobre segmentadores texturales y esquemas híbridos")
    add_card(
        sl17, 0.6, 1.4, 5.9, 5.4,
        "Análisis de Textura (Versión A vs Versión B)",
        [
            "Ventaja crítica: en hojas con pérdida severa de clorofila (Corn Gray Leaf Spot), Textura A (Fisher=5.15) y Textura B (3.79) superan claramente a Otsu (2.16) y K-Means Lab (0.003).",
            "Versión A (1er orden) es ~2.7× más rápida (38 ms vs 102 ms) y aprovecha la intensidad media local μ.",
            "Versión B (GLCM) modela transiciones direccionales de pares de grises con menor sensibilidad al brillo global.",
            "Limitación pura: sin información cromática, las regiones interiores lisas generan huecos y la ventana 11×11 produce un halo perimetral (~5 px).",
        ],
        COLOR_SECONDARY,
    )
    add_card(
        sl17, 6.8, 1.4, 5.9, 5.4,
        "Impacto de los Esquemas Mejorados Propuestos",
        [
            "Integridad del 100%: 0 huecos internos y 1 sola componente conexa en las 6 muestras (3 niveles de complejidad).",
            "Invarianza a sombras: eliminar L* crudo y combinar Filtro Bilateral + CLAHE + [a*, b*, S, textura] evita absorber sombras arrojadas.",
            "Máxima compacidad de contorno: circularidad promedio C(S) = 0.632 frente a 0.492 (Otsu) y 0.262 (K-Means Lab).",
            "Refinamiento GrabCut (Complejidad Alta) elimina el halo de ventana y aísla hojas severamente enfermas listas para extracción de rasgos de plagas.",
        ],
        COLOR_PRIMARY,
    )

    # 18. Referencias
    sl18 = new_slide("5. Referencias Bibliográficas", "Libros, artículos seminales, apuntes de clase y fuentes de datos")
    refs = [
        "[1] Gonzalez, R. C., & Woods, R. E. (2018). Digital Image Processing (4th ed.). Pearson.",
        "[2] Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. IEEE Trans. SMC, 3(6), 610-621.",
        "[3] Rodríguez-López, V. (2026). Representación y Descripción de Objetos (PDI 2027-A). Universidad Tecnológica de la Mixteca.",
        "[4] Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE Trans. SMC, 9(1), 62-66.",
        "[5] Canny, J. (1986). A computational approach to edge detection. IEEE TPAMI, 8(6), 679-698.",
        "[6] MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. 5th Berkeley Symp., 1(14), 281-297.",
        "[7] Tomasi, C., & Manduchi, R. (1998). Bilateral filtering for gray and color images. Proc. 6th IEEE ICCV, 839-846.",
        "[8] Rother, C., Kolmogorov, V., & Blake, A. (2004). GrabCut: Interactive foreground extraction using iterated graph cuts. ACM TOG, 23(3), 309-314.",
        "[9] Barbedo, J. G. A. (2016). A review on the main challenges in automatic plant disease identification. Biosystems Engineering, 144, 52-60.",
        "[10] OpenCV Development Team. (2026). OpenCV Documentation (imgproc). https://docs.opencv.org",
        "[11] Gaurav, V. (2019). New Plant Diseases Dataset (Augmented). Kaggle. https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset",
    ]
    tb_r = sl18.shapes.add_textbox(Inches(0.65), Inches(1.35), Inches(12.0), Inches(5.6))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True
    for i, r in enumerate(refs):
        p = tf_r.paragraphs[0] if i == 0 else tf_r.add_paragraph()
        p.text = r
        p.font.size = Pt(11.0)
        p.font.color.rgb = COLOR_DARK
        p.space_before = Pt(4.5)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"✓ Presentación PowerPoint generada: {OUT_PPTX}")


if __name__ == "__main__":
    build_pptx()
