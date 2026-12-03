"""Punto de entrada — Parcial 3: Mejora de Segmentación y Texturas (1er y 2do Orden).

Ejecuta sobre 6 imágenes representativas del *New Plant Diseases Dataset*
(2 por cada nivel de complejidad: Baja, Media y Alta):
  1. Baselines del Parcial 2 (Canny, Otsu en canal a*, K-Means en L*a*b*).
  2. Segmentador basado en texturas — Versión A (K-Means con 6 estadísticos de 1er orden).
  3. Segmentador basado en texturas — Versión B (K-Means con 5 estadísticos GLCM de 2do orden).
  4. Esquemas Mejorados Propuestos por nivel de complejidad (combinación de filtrado,
     fusión cromático-textural, morfología y GrabCut).

Uso:
    python -m parcial3.src.main --dataset dataset --salida parcial3/resultados
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from parcial2.src.segmentation import (
    preprocess_image,
    segment_canny,
    segment_kmeans,
    segment_otsu,
)
from parcial3.src.flowcharts import generate_all_flowcharts
from parcial3.src.schemes import (
    HighComplexityScheme,
    LowComplexityScheme,
    MediumComplexityScheme,
    evaluate_mask,
    run_texture_segmenter,
)
from parcial3.src.visualization import (
    generate_case_comparison_figure,
    generate_first_order_maps_figure,
    generate_glcm_maps_figure,
    generate_global_comparison_figure,
    generate_metrics_chart,
)


# Especificación reproducible de las 6 muestras (3 principales + 3 de validación)
SAMPLE_SPECS: List[Dict[str, Any]] = [
    {
        "key": "baja_1",
        "tier": "principal",
        "complexity": "baja",
        "complexity_label": "Complejidad Baja",
        "complexity_short": "Baja 1",
        "class_dir": "Raspberry___healthy",
        "short_species": "Raspberry (Sana)",
        "pick_idx": 0,
        "local_name": "baja_01_raspberry_healthy.jpg",
        "canny": {"low": 50, "high": 150, "morph": 5},
    },
    {
        "key": "media_1",
        "tier": "principal",
        "complexity": "media",
        "complexity_label": "Complejidad Media",
        "complexity_short": "Media 1",
        "class_dir": "Grape___Black_rot",
        "short_species": "Grape (Black Rot)",
        "pick_idx": 0,
        "local_name": "media_01_grape_black_rot.jpg",
        "canny": {"low": 50, "high": 150, "morph": 5},
    },
    {
        "key": "alta_1",
        "tier": "principal",
        "complexity": "alta",
        "complexity_label": "Complejidad Alta",
        "complexity_short": "Alta 1",
        "class_dir": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "short_species": "Corn (Gray Leaf Spot)",
        "pick_idx": 0,
        "local_name": "alta_01_corn_gray_leaf_spot.jpg",
        "canny": {"low": 30, "high": 120, "morph": 7},
    },
    {
        "key": "baja_2",
        "tier": "adicional",
        "complexity": "baja",
        "complexity_label": "Complejidad Baja",
        "complexity_short": "Baja 2",
        "class_dir": "Potato___healthy",
        "short_species": "Potato (Sana)",
        "pick_idx": 0,
        "local_name": "baja_02_potato_healthy.jpg",
        "canny": {"low": 50, "high": 150, "morph": 5},
    },
    {
        "key": "media_2",
        "tier": "adicional",
        "complexity": "media",
        "complexity_label": "Complejidad Media",
        "complexity_short": "Media 2",
        "class_dir": "Apple___Apple_scab",
        "short_species": "Apple (Scab)",
        "pick_idx": 0,
        "local_name": "media_02_apple_scab.jpg",
        "canny": {"low": 50, "high": 150, "morph": 5},
    },
    {
        "key": "alta_2",
        "tier": "adicional",
        "complexity": "alta",
        "complexity_label": "Complejidad Alta",
        "complexity_short": "Alta 2",
        "class_dir": "Strawberry___Leaf_scorch",
        "short_species": "Strawberry (Leaf Scorch)",
        "pick_idx": 1,
        "local_name": "alta_02_strawberry_scorch.jpg",
        "canny": {"low": 30, "high": 120, "morph": 7},
    },
]


def ensure_dirs(base_dir: Path) -> Dict[str, Path]:
    dirs = {
        "base":        base_dir,
        "comparisons": base_dir / "comparaciones",
        "flowcharts":  base_dir / "diagramas",
        "plots":       base_dir / "graficas",
        "textures":    base_dir / "texturas",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def find_train_dir(dataset_root: Path) -> Path | None:
    if not dataset_root.exists():
        return None
    direct = (
        dataset_root
        / "New Plant Diseases Dataset(Augmented)"
        / "New Plant Diseases Dataset(Augmented)"
        / "train"
    )
    if direct.exists():
        return direct
    found = list(dataset_root.rglob("train"))
    return found[0] if found else None


def resolve_sample_path(
    spec: Dict[str, Any],
    train_dir: Path | None,
    muestras_dir: Path,
) -> Path:
    """Resuelve la ruta de la imagen desde el dataset o desde muestras locales."""
    muestras_dir.mkdir(parents=True, exist_ok=True)
    local_copy = muestras_dir / spec["local_name"]

    if train_dir is not None:
        cls_path = train_dir / spec["class_dir"]
        if cls_path.exists():
            clean = [
                f for f in sorted(cls_path.glob("*.JPG"))
                if not any(tag in f.name.lower() for tag in ("deg", "flip", "new"))
            ]
            if not clean:
                clean = sorted(cls_path.glob("*.JPG"))
            if clean:
                chosen = clean[min(spec["pick_idx"], len(clean) - 1)]
                if not local_copy.exists():
                    shutil.copy2(chosen, local_copy)
                return chosen

    if local_copy.exists():
        return local_copy
    raise FileNotFoundError(
        f"No se encontró la muestra '{spec['class_dir']}' en {train_dir} ni en {local_copy}"
    )


def run_p2_baselines(bgr: np.ndarray, canny_cfg: Dict[str, int]) -> Dict[str, Any]:
    """Ejecuta las baselines del Parcial 2 con tiempos y métricas intrínsecas."""
    prep = preprocess_image(bgr)

    t0 = time.perf_counter()
    canny = segment_canny(
        prep["blurred_gray"],
        low_thresh=canny_cfg["low"],
        high_thresh=canny_cfg["high"],
        morph_kernel_size=canny_cfg["morph"],
    )
    canny["metrics"] = evaluate_mask(canny["mask"], bgr, (time.perf_counter() - t0) * 1000.0)

    t0 = time.perf_counter()
    otsu = segment_otsu(prep["a_channel"], invert=True)
    otsu["metrics"] = evaluate_mask(otsu["mask"], bgr, (time.perf_counter() - t0) * 1000.0)

    t0 = time.perf_counter()
    kmeans = segment_kmeans(prep["rgb"], k=3, use_lab=True)
    kmeans["metrics"] = evaluate_mask(kmeans["mask"], bgr, (time.perf_counter() - t0) * 1000.0)

    return {"prep": prep, "canny": canny, "otsu": otsu, "kmeans": kmeans}


def get_scheme_for_complexity(complexity: str):
    if complexity == "baja":
        return LowComplexityScheme()
    if complexity == "media":
        return MediumComplexityScheme()
    return HighComplexityScheme()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parcial 3 PDI — Mejora de Segmentación y Texturas (1er y 2do Orden)"
    )
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--salida", type=Path, default=Path("parcial3/resultados"))
    parser.add_argument("--muestras", type=Path, default=Path("parcial3/muestras"))
    args = parser.parse_args()

    dirs = ensure_dirs(args.salida)
    train_dir = find_train_dir(args.dataset)

    print("=" * 68)
    print("PARCIAL 3 PDI — MEJORAS DE SEGMENTACIÓN Y TEXTURAS (1er y 2do ORDEN)")
    print("=" * 68)

    cases: List[Dict[str, Any]] = []
    metrics_export: Dict[str, Any] = {}

    for idx, spec in enumerate(SAMPLE_SPECS, start=1):
        img_path = resolve_sample_path(spec, train_dir, args.muestras)
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"No se pudo leer la imagen: {img_path}")

        print(f"\n[{idx}/{len(SAMPLE_SPECS)}] {spec['complexity_label']} | {spec['short_species']} ({img_path.name})")

        # 1. Baselines Parcial 2
        p2 = run_p2_baselines(bgr, spec["canny"])

        # 2. Segmentador de Texturas — Versión A (1er orden)
        tex_a = run_texture_segmenter(bgr, order="A", k=2, win=11, levels=32)

        # 3. Segmentador de Texturas — Versión B (2do orden GLCM)
        tex_b = run_texture_segmenter(bgr, order="B", k=2, win=11, levels=16)

        # 4. Esquema Mejorado Propuesto
        scheme = get_scheme_for_complexity(spec["complexity"])
        improved = scheme.run(bgr)

        case_entry = {
            **spec,
            "filename": img_path.name,
            "rgb": p2["prep"]["rgb"],
            "p2_canny": p2["canny"],
            "p2_otsu": p2["otsu"],
            "p2_kmeans": p2["kmeans"],
            "tex_a": tex_a,
            "tex_b": tex_b,
            "improved": improved,
        }
        cases.append(case_entry)

        # Figura detallada 2x4 del caso
        generate_case_comparison_figure(
            case_entry,
            dirs["comparisons"] / f"caso_{spec['key']}.png",
        )

        # Guardar mapas de descriptores de textura para la hoja de complejidad alta (Corn)
        if spec["key"] == "alta_1":
            generate_first_order_maps_figure(
                case_entry["rgb"],
                tex_a,
                spec["short_species"],
                dirs["textures"] / "descriptores_orden1_corn.png",
            )
            generate_glcm_maps_figure(
                case_entry["rgb"],
                tex_b,
                spec["short_species"],
                dirs["textures"] / "descriptores_orden2_glcm_corn.png",
            )
        elif spec["key"] == "media_1":
            generate_first_order_maps_figure(
                case_entry["rgb"],
                tex_a,
                spec["short_species"],
                dirs["textures"] / "descriptores_orden1_grape.png",
            )
            generate_glcm_maps_figure(
                case_entry["rgb"],
                tex_b,
                spec["short_species"],
                dirs["textures"] / "descriptores_orden2_glcm_grape.png",
            )

        metrics_export[spec["key"]] = {
            "archivo": img_path.name,
            "tier": spec["tier"],
            "complejidad": spec["complexity_label"],
            "clase": spec["class_dir"],
            "especie": spec["short_species"],
            "p2_canny": p2["canny"]["metrics"],
            "p2_otsu_a": {
                **p2["otsu"]["metrics"],
                "T_star": p2["otsu"]["threshold"],
            },
            "p2_kmeans_lab": p2["kmeans"]["metrics"],
            "textura_A_raw": tex_a["metrics_raw"],
            "textura_A_refined": tex_a["metrics_refined"],
            "textura_B_raw": tex_b["metrics_raw"],
            "textura_B_refined": tex_b["metrics_refined"],
            "esquema_mejorado": {
                "nombre": improved["name"],
                **improved["metrics"],
                "parametros": improved["meta"]["params"],
            },
        }

        print(
            f"   Otsu a*: huecos={p2['otsu']['metrics']['holes']:2d} | "
            f"Tex A: huecos={tex_a['metrics_raw']['holes']:2d} | "
            f"Tex B: huecos={tex_b['metrics_raw']['holes']:2d} | "
            f"Mejorado: huecos={improved['metrics']['holes']:2d}, "
            f"area={improved['metrics']['area_pct']:.1f}%, "
            f"Fisher={improved['metrics']['fisher_ab']:.2f}, "
            f"t={improved['metrics']['time_ms']:.0f} ms"
        )

    # Figuras comparativas globales (3 principales y 3 adicionales)
    principales = [c for c in cases if c["tier"] == "principal"]
    adicionales = [c for c in cases if c["tier"] == "adicional"]

    generate_global_comparison_figure(
        principales,
        "Comparativa Global — Casos Principales (Baja, Media y Alta Complejidad)",
        dirs["comparisons"] / "comparativa_global_p3.png",
    )
    generate_global_comparison_figure(
        adicionales,
        "Comparativa de Validación — Casos Adicionales (Baja, Media y Alta Complejidad)",
        dirs["comparisons"] / "comparativa_adicional_p3.png",
    )

    # Gráfica de métricas cuantitativas
    generate_metrics_chart(cases, dirs["plots"] / "metricas_comparativas.png")

    # Diagramas de flujo
    generate_all_flowcharts(dirs)

    # Guardar métricas JSON
    metrics_path = args.salida / "metricas_parcial3.json"
    metrics_path.write_text(
        json.dumps(metrics_export, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print(f"✓ Parcial 3 finalizado. Resultados guardados en: {args.salida}")
    print("=" * 68)


if __name__ == "__main__":
    main()
