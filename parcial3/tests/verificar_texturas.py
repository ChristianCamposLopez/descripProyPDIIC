"""Verificación de ``texture.py`` contra una implementación ingenua.

Calcula, para píxeles interiores, los descriptores de 1er y 2º orden
recorriendo la ventana explícitamente (GLCM construida pareja por pareja) y
los compara con la versión vectorizada por filtros de caja.

Uso:
    python -m parcial3.tests.verificar_texturas
"""

from __future__ import annotations

import numpy as np

from parcial3.src.texture import (
    GLCM_OFFSETS,
    first_order_features,
    glcm_features,
    quantize,
)


def naive_first_order(gray, y, x, win, levels):
    r = win // 2
    patch = gray[y - r:y + r + 1, x - r:x + r + 1]
    g = patch.astype(np.float64) / 255.0
    mu = g.mean()
    var = ((g - mu) ** 2).mean()
    sigma = np.sqrt(var)
    eps = 1e-3
    mu3 = ((g - mu) ** 3).mean()
    mu4 = ((g - mu) ** 4).mean()
    skew = np.clip(mu3 / (sigma ** 3 + eps ** 3), -5, 30 if False else 5)
    kurt = np.clip(mu4 / (var ** 2 + eps ** 4) - 3.0, -3.0, 30.0)
    q = quantize(patch, levels).ravel()
    p = np.bincount(q, minlength=levels) / q.size
    nz = p > 0
    return {
        "media": mu,
        "suavidad_R": 1 - 1 / (1 + var),
        "uniformidad": (p ** 2).sum(),
        "entropia": -(p[nz] * np.log2(p[nz])).sum(),
        "asimetria": skew,
        "curtosis": kurt,
    }


def naive_glcm(gray, y, x, win, levels, d=1):
    """GLCM simétrica por ventana; el par se asigna si su 1er píxel está
    dentro de la ventana (misma definición que la versión vectorizada)."""
    q = quantize(gray, levels)
    r = win // 2
    acc = {k: 0.0 for k in
           ["contraste", "disimilitud", "homogeneidad_IDM", "ASM", "entropia_GLCM"]}
    for ang, (dx, dy) in GLCM_OFFSETS.items():
        dx, dy = dx * d, dy * d
        P = np.zeros((levels, levels))
        n = 0
        for yy in range(y - r, y + r + 1):
            for xx in range(x - r, x + r + 1):
                y2, x2 = yy + dy, xx + dx
                if 0 <= y2 < q.shape[0] and 0 <= x2 < q.shape[1]:
                    a, b = q[yy, xx], q[y2, x2]
                    P[a, b] += 1
                    P[b, a] += 1
                    n += 2
        P /= n
        i, j = np.indices(P.shape)
        nz = P > 0
        acc["contraste"] += ((i - j) ** 2 * P).sum()
        acc["disimilitud"] += (np.abs(i - j) * P).sum()
        acc["homogeneidad_IDM"] += (P / (1 + (i - j) ** 2)).sum()
        acc["ASM"] += (P ** 2).sum()
        acc["entropia_GLCM"] += -(P[nz] * np.log2(P[nz])).sum()
    return {k: v / 4.0 for k, v in acc.items()}


def main() -> None:
    rng = np.random.default_rng(3)
    # Imagen sintética con regiones lisas, rampas y ruido (todas las regiones de textura)
    h = w = 64
    img = np.zeros((h, w), np.float64)
    img[:, :32] = 60
    img[:, 32:] = np.linspace(80, 220, 32)[None, :]
    img[20:44, 10:50] += rng.normal(0, 25, (24, 40))
    gray = np.clip(img, 0, 255).astype(np.uint8)

    win, lv_a, lv_b = 9, 32, 16
    fo = first_order_features(gray, win=win, levels=lv_a)
    gl = glcm_features(gray, win=win, levels=lv_b)

    pts = [(15, 15), (30, 30), (32, 50), (50, 40), (25, 25), (40, 20)]
    worst = 0.0
    for (y, x) in pts:
        ref1 = naive_first_order(gray, y, x, win, lv_a)
        ref2 = naive_glcm(gray, y, x, win, lv_b)
        for k, v in ref1.items():
            err = abs(fo[k][y, x] - v)
            worst = max(worst, err)
            assert err < 1e-6, f"1er orden {k} en {(y, x)}: {fo[k][y, x]} vs {v}"
        for k, v in ref2.items():
            err = abs(gl[k][y, x] - v)
            worst = max(worst, err)
            assert err < 1e-6, f"GLCM {k} en {(y, x)}: {gl[k][y, x]} vs {v}"
    print(f"OK: {len(pts)} píxeles verificados; error máximo = {worst:.2e}")


if __name__ == "__main__":
    main()
