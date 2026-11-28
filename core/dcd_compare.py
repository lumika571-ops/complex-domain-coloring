# -*- coding: utf-8 -*-
"""
dcd_compare.py —— 运行时对比：基线 vs 优化 vs 开源库 (mpmath 逐点)
=================================================================

输出三类对比结果，并落盘一份 JSON 供撰写优化报告使用：

1. NumPy 基线 (core_engine/visualize) vs 优化版 (optimized_engine)
   —— 网格 / 求值 / 自适应范围 / 渲染 四阶段计时 + 关键数组 nbytes + 颜色误差。

2. 开源库 mpmath 逐点求值 vs NumPy 向量化 —— 同一表达式在不同小网格上的
   耗时，证明"向量化"带来的数量级加速。

3. 正确性校验 —— 网格、明度范围、渲染颜色是否一致。

用法:
    python dcd_compare.py
"""

import os
import sys
import json
import time

import numpy as np
import sympy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core_engine import create_complex_grid, parse_expression, calculate_adaptive_range
from visualize import render_domain_coloring
from optimized_engine import create_grid_opt, calc_range_opt, render_opt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_result.json")


def _fmt_t(s):
    if s < 1e-3:
        return f"{s*1e6:.1f} μs"
    if s < 1.0:
        return f"{s*1e3:.2f} ms"
    return f"{s:.3f} s"


def _best(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _mb(n):
    return n / (1024 * 1024)


def compare_baseline_vs_optimized(expr, resolution=800):
    z1 = create_complex_grid(-2, 2, -2, 2, resolution)
    z2 = create_grid_opt(-2, 2, -2, 2, resolution)
    f1 = parse_expression(expr)
    fz1 = f1(z1)
    fz2 = f1(z2)

    v1 = calculate_adaptive_range(fz1)
    v2 = calc_range_opt(fz2)

    # 正确性
    grid_err = float(np.max(np.abs(z1 - z2)))
    range_err = float(max(abs(v1[0]-v2[0]), abs(v1[1]-v2[1])))
    r1 = render_domain_coloring(fz1, v1[0], v1[1])
    r2 = render_opt(fz2, v2[0], v2[1])
    r1_u8 = (r1 * 255.0 + 0.5).astype(np.uint8)
    color_err = int(np.abs(r1_u8.astype(np.int16) - r2.astype(np.int16)).max())

    # 计时
    t = {
        "grid": _best(lambda: create_complex_grid(-2, 2, -2, 2, resolution)),
        "grid_opt": _best(lambda: create_grid_opt(-2, 2, -2, 2, resolution)),
        "eval": _best(lambda: f1(z1)),
        "eval_opt": _best(lambda: f1(z2)),
        "range": _best(lambda: calculate_adaptive_range(fz1)),
        "range_opt": _best(lambda: calc_range_opt(fz2)),
        "render": _best(lambda: render_domain_coloring(fz1, v1[0], v1[1])),
        "render_opt": _best(lambda: render_opt(fz2, v2[0], v2[1])),
    }

    # 关键数组 nbytes
    # meshgrid 默认 copy=True —— 会物化 float64 的 X、Y (各 res*res*8)，
    # 再做 X + 1j*Y 得到复数 Z (res*res*16)；广播版只保留一份复数 Z。
    res = resolution
    mem = {
        "grid_meshgrid": res * res * (8 + 8 + 16),
        "grid_broadcast": z2.nbytes,
        "rgb_float64": r1.nbytes,
        "rgb_uint8": r2.nbytes,
    }

    return {
        "expr": expr,
        "resolution": resolution,
        "timing": t,
        "memory_bytes": mem,
        "correctness": {
            "grid_max_abs_err": grid_err,
            "range_max_abs_err": range_err,
            "color_max_abs_u8": color_err,
        },
    }


def compare_mpmath(expr, resolutions=(50, 100, 200)):
    """mpmath 逐点 vs NumPy 向量化，同一表达式。"""
    z_sym = sympy.Symbol("z")
    expression = sympy.sympify(expr, locals={
        "z": z_sym, "pi": sympy.pi, "E": sympy.E, "e": sympy.E,
        "I": sympy.I, "i": sympy.I, "conj": sympy.conjugate,
    })
    fn_mp = sympy.lambdify(z_sym, expression, modules="mpmath")
    fn_np = sympy.lambdify(z_sym, expression, modules="numpy")

    rows = []
    for res in resolutions:
        xs = np.linspace(-2, 2, res)
        ys = np.linspace(-2, 2, res)
        Z = xs[None, :] + 1j * ys[:, None]

        # NumPy 向量化
        t_np = _best(lambda: fn_np(Z), 3)

        # mpmath 逐点
        import mpmath as mp
        def loop():
            out = np.empty(Z.shape, dtype=complex)
            for i in range(res):
                yi = mp.mpc(ys[i])
                for j in range(res):
                    out[i, j] = complex(fn_mp(yi + mp.mpc(1j) * mp.mpc(xs[j])))
            return out
        # 小网格才真正跑完整循环，避免过慢
        t_mp = _best(loop, 1 if res >= 100 else 2)

        rows.append({
            "resolution": res,
            "n_points": res * res,
            "numpy_s": t_np,
            "mpmath_s": t_mp,
            "speedup": t_mp / t_np if t_np > 0 else None,
        })
    return rows


def main():
    results = {}

    print("=" * 76)
    print("对比 1：NumPy 基线 vs 优化版  (分辨率 800x800)")
    print("=" * 76)
    expr = "z**3 + 1/z"
    cmp1 = compare_baseline_vs_optimized(expr, 800)
    results["baseline_vs_optimized"] = cmp1

    t = cmp1["timing"]
    print(f"\n表达式 {expr}   (耗时取最优)")
    print(f"{'阶段':<10}{'基线':>12}{'优化':>12}")
    print(f"{'网格':<10}{_fmt_t(t['grid']):>12}{_fmt_t(t['grid_opt']):>12}")
    print(f"{'求值':<10}{_fmt_t(t['eval']):>12}{_fmt_t(t['eval_opt']):>12}")
    print(f"{'范围':<10}{_fmt_t(t['range']):>12}{_fmt_t(t['range_opt']):>12}")
    print(f"{'渲染':<10}{_fmt_t(t['render']):>12}{_fmt_t(t['render_opt']):>12}")

    m = cmp1["memory_bytes"]
    print(f"\n[关键数组内存]")
    print(f"  网格:   meshgrid 版 ≈ {_mb(m['grid_meshgrid']):.1f} MB"
          f"  → 广播版 {_mb(m['grid_broadcast']):.1f} MB")
    print(f"  RGB :   float64 {_mb(m['rgb_float64']):.1f} MB"
          f"  → uint8 {_mb(m['rgb_uint8']):.1f} MB")
    c = cmp1["correctness"]
    print(f"\n[正确性] 网格误差 {c['grid_max_abs_err']:.1e}，"
          f"范围误差 {c['range_max_abs_err']:.1e}，"
          f"颜色误差 ≤ {c['color_max_abs_u8']} / 255")

    print("\n" + "=" * 76)
    print("对比 2：mpmath 逐点 vs NumPy 向量化")
    print("=" * 76)
    mp_rows = compare_mpmath(expr, (50, 100, 200))
    results["mpmath_vs_numpy"] = mp_rows
    print(f"\n{'网格':<8}{'点数':>8}{'NumPy':>12}{'mpmath':>12}{'加速比':>10}")
    for r in mp_rows:
        print(f"{r['resolution']:<8}{r['n_points']:>8}{_fmt_t(r['numpy_s']):>12}"
              f"{_fmt_t(r['mpmath_s']):>12}{r['speedup']:>9.0f}x")

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"\n结果已写入: {OUT}")


if __name__ == "__main__":
    main()