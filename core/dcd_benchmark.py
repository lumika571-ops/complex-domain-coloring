# -*- coding: utf-8 -*-
"""
dcd_benchmark.py —— 复变函数域着色 核心引擎 基线性能测试
===========================================================

对 zip 中 "第一个任务" 的底层核心引擎 core_engine.py 与 visualize.py
逐阶段计时 + 内存峰值测量：

    1. create_complex_grid    —— 复平面网格
    2. parse_expression       —— SymPy 解析 (只测一次，渲染阶段复用)
    3. func(z) 数值求值       —— NumPy 向量化求值
    4. calculate_adaptive_range —— 自适应明度范围
    5. render_domain_coloring —— HSV 域着色
    6. visualize_expression   —— 全流水线 (含 matplotlib 落盘 PNG)

内存测量：Windows 下通过 psapi.GetProcessMemoryInfo 读取进程峰值工作集
(PeakWorkingSetSize)，另用 np.ndarray.nbytes 累加各阶段临时数组的理论字节数。

用法:
    python dcd_benchmark.py
"""

import os
import sys
import time
import ctypes
import ctypes.wintypes as wt

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core_engine import (
    create_complex_grid,
    parse_expression,
    calculate_adaptive_range,
)
from visualize import render_domain_coloring, visualize_expression


# ---------------------------------------------------------------------------
# Windows 峰值内存测量
# ---------------------------------------------------------------------------

class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _peak_working_set_bytes():
    """当前进程 PeakWorkingSetSize (字节)。"""
    try:
        psapi = ctypes.windll.psapi
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wt.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb
        ):
            return 0
        return int(pmc.PeakWorkingSetSize)
    except Exception:
        return 0


def _mb(nbytes):
    return nbytes / (1024 * 1024)


def _fmt_t(seconds):
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} μs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.3f} s"


def _timeit(fn, repeats=5):
    """取 repeats 次的最优(最小)耗时，降低系统抖动影响。"""
    best = float("inf")
    for _ in range(repeats):
        gc_t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - gc_t0
        best = min(best, dt)
    return best


# ---------------------------------------------------------------------------
# 缓存表达式求值器，避免每个阶段重复 parse
# ---------------------------------------------------------------------------

def _build(expr, resolution):
    func = parse_expression(expr)
    if not callable(func):
        raise ValueError(func)
    z_grid = create_complex_grid(-2, 2, -2, 2, resolution)
    return func, z_grid


def stage_benchmark(expr, resolution=800, repeats=5):
    func, z_grid = _build(expr, resolution)

    # 各阶段独立测量
    t_grid = _timeit(lambda: create_complex_grid(-2, 2, -2, 2, resolution), repeats)
    f_z = func(z_grid)
    t_eval = _timeit(lambda: func(z_grid), repeats)
    t_range = _timeit(lambda: calculate_adaptive_range(f_z), repeats)
    vmin, vmax = calculate_adaptive_range(f_z)
    t_render = _timeit(lambda: render_domain_coloring(f_z, vmin, vmax), repeats)

    # 理论临时内存 (nbytes)
    grid_bytes = z_grid.nbytes
    fz_bytes = f_z.nbytes
    rgb = render_domain_coloring(f_z, vmin, vmax)
    rgb_bytes = rgb.nbytes

    return {
        "expr": expr,
        "resolution": resolution,
        "t_grid": t_grid,
        "t_eval": t_eval,
        "t_range": t_range,
        "t_render": t_render,
        "grid_bytes": grid_bytes,
        "fz_bytes": fz_bytes,
        "rgb_bytes": rgb_bytes,
    }


def pipeline_benchmark(expr, resolution=800, repeats=3):
    """完整 visualize_expression 流水线 (含 PNG 落盘) 的时间与进程峰值内存。"""
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "_bench_out.png")

    def run():
        return visualize_expression(expr, -2, 2, -2, 2, resolution,
                                    output_path=out)

    # 预热 + 清校验
    run()

    t_best = float("inf")
    peak = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        run()
        dt = time.perf_counter() - t0
        t_best = min(t_best, dt)
        peak = max(peak, _peak_working_set_bytes())

    os.path.exists(out) and os.remove(out)
    return t_best, peak


def main():
    print("=" * 72)
    print("复变函数域着色核心引擎 —— 基线性能测试")
    print("=" * 72)

    exprs = ["z**2", "1/z", "z**3 + 1/z", "exp(z)", "sin(z) + cos(z)"]
    resolutions = [300, 800, 1200]

    print(f"\n[阶段计时] repeats 取最优值, resolution=800")
    print(f"{'表达式':<18}{'网格':>10}{'求值':>10}{'范围':>10}{'渲染':>10}")
    for expr in exprs:
        r = stage_benchmark(expr, 800)
        print(f"{r['expr']:<18}{_fmt_t(r['t_grid']):>10}{_fmt_t(r['t_eval']):>10}"
              f"{_fmt_t(r['t_range']):>10}{_fmt_t(r['t_render']):>10}")

    print(f"\n[理论内存] 800x800 各阶段数组 nbytes")
    print(f"  {exprs[0]:<18} grid={_mb(stage_benchmark(exprs[0], 800)['grid_bytes']):.1f} MB"
          f", f_z={_mb(stage_benchmark(exprs[0], 800)['fz_bytes']):.1f} MB"
          f", rgb(float64)={_mb(stage_benchmark(exprs[0], 800)['rgb_bytes']):.1f} MB")

    print(f"\n[分辨率扩展] 表达式 z**3 + 1/z")
    for res in resolutions:
        r = stage_benchmark("z**3 + 1/z", res)
        print(f"  res={res:<5} 网格={_fmt_t(r['t_grid'])}  求值={_fmt_t(r['t_eval'])}"
              f"  范围={_fmt_t(r['t_range'])}  渲染={_fmt_t(r['t_render'])}")

    print(f"\n[全流水线] (含 matplotlib PNG 落盘), z**3 + 1/z")
    t_pipe, peak_mb = pipeline_benchmark("z**3 + 1/z", 800)
    print(f"  首次/最优耗时 : {_fmt_t(t_pipe)}")
    print(f"  进程峰值内存  : {peak_mb / (1024*1024):.1f} MB (PeakWorkingSetSize)")


if __name__ == "__main__":
    main()