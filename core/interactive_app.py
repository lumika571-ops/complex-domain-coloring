# -*- coding: utf-8 -*-
"""
interactive_app.py —— 交互式复变函数域着色 + 特征识别
=====================================================

在优化后的模块（core_engine / optimized_engine）基础上，提供：

1. 三种配色方案 A / B / C；
2. 特征识别：零点(红)、极点(白)、分支点(蓝)，并把边缘变暗；
3. matplotlib Slider 交互窗口（拖动缩放半径 + 切换配色方案）。

运行：
    python interactive_app.py                 # 弹出交互窗口（默认表达式 1/z）
    python interactive_app.py "z**3 + 1/z"    # 指定表达式
    python interactive_app.py --check "1/z"   # 离线渲染一张带特征标记图，不弹窗
"""

import argparse
import os

import numpy as np
import cv2
import matplotlib
# 支持中文标题与负号
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
from matplotlib.colors import hsv_to_rgb

# 复用优化后的核心模块：表达式解析走 core_engine，网格/范围/渲染走 optimized_engine
from core_engine import parse_expression
from optimized_engine import create_grid_opt, calc_range_opt, render_opt

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_EPS = 1e-12
_TWO_PI = float(2.0 * np.pi)

# 方案 A 沿用原交互的低饱和配色
_SCHEME_A_SATURATION = 0.35


# ---------------------------------------------------------------------------
# 配色方案 B / C（方案 A 直接复用 optimized_engine.render_opt）
# ---------------------------------------------------------------------------

def _scheme_B(f_z, vmin, vmax, use_log=True):
    """方案 B：分段色相（8 段）+ Canny 边缘涂黑。"""
    f_z = np.asarray(f_z)

    angle = np.angle(f_z).astype(np.float32)
    np.nan_to_num(angle, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    segments = 8
    seg_edges = np.linspace(-np.pi, np.pi, segments + 1, dtype=np.float32)
    mid_angles = (seg_edges[:-1] + seg_edges[1:]) / 2
    hue_vals = ((mid_angles / _TWO_PI + 0.5) % 1.0).astype(np.float32)
    indices = np.digitize(angle, seg_edges[1:-1])
    hue = np.take(hue_vals, indices)

    magnitude = np.abs(f_z).astype(np.float32)
    mag = np.where(np.isfinite(magnitude), magnitude, np.float32(vmax))
    mag = np.maximum(mag, np.float32(0.0))
    lower, upper = np.log(vmin + _EPS), np.log(vmax + _EPS)
    if upper <= lower:
        upper = lower + 1.0
    val = (np.log(mag + _EPS) - lower) / (upper - lower)
    val = np.clip(val, 0.0, 1.0).astype(np.float32)

    hsv = np.empty(f_z.shape + (3,), dtype=np.float32)
    hsv[..., 0] = hue
    hsv[..., 1] = np.float32(1.0)
    hsv[..., 2] = val
    rgb = hsv_to_rgb(hsv)

    # Canny 边缘涂黑
    gray = (np.clip(val, 0, 1) * 255).astype(np.uint8)
    edges = cv2.Canny(gray, 50, 150) > 0
    rgb[edges] = 0.0
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def _scheme_C(f_z, vmin, vmax, use_log=True):
    """方案 C：双色（上下半平面）+ 网格纹理。"""
    f_z = np.asarray(f_z)

    angle = np.angle(f_z)
    hue = np.where(angle >= 0, np.float32(0.08), np.float32(0.6))

    magnitude = np.abs(f_z).astype(np.float32)
    mag = np.where(np.isfinite(magnitude), magnitude, np.float32(vmax))
    mag = np.maximum(mag, np.float32(0.0))
    if use_log:
        lower, upper = np.log(vmin + _EPS), np.log(vmax + _EPS)
        if upper <= lower:
            upper = lower + 1.0
        val = (np.log(mag + _EPS) - lower) / (upper - lower)
    else:
        val = (mag - vmin) / (vmax - vmin)
    val = np.clip(val, 0.0, 1.0).astype(np.float32)

    # 网格纹理（广播实现，避免物化整张 X、Y）
    h, w = f_z.shape
    x = np.linspace(0, 1, w, dtype=np.float32)
    y = np.linspace(0, 1, h, dtype=np.float32)
    grid = (np.sin(x[None, :] * 50) * np.sin(y[:, None] * 50)) * np.float32(0.1)
    val = np.clip(val + grid, 0, 1).astype(np.float32)

    hsv = np.empty(f_z.shape + (3,), dtype=np.float32)
    hsv[..., 0] = hue
    hsv[..., 1] = np.float32(0.8)
    hsv[..., 2] = val
    rgb = hsv_to_rgb(hsv)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------
# 特征识别
# ---------------------------------------------------------------------------

def _local_minima_mask(mag):
    """返回 |f| 的局部极小点掩码（3×3 邻域，允许等值平台，边界不判定）。"""
    mag = np.asarray(mag, dtype=np.float64)
    padded = np.pad(mag, 1, mode='edge')
    h, w = mag.shape
    is_min = np.ones((h, w), dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            neighbor = padded[1 + di:1 + di + h, 1 + dj:1 + dj + w]
            # 相对容差吸收浮点舍入，避免对称平台只标出单个点
            is_min &= mag <= neighbor * (1.0 + 1e-9)
    # 边界像素邻域不完整，不参与判定
    is_min[0, :] = is_min[-1, :] = False
    is_min[:, 0] = is_min[:, -1] = False
    return is_min


def _local_maxima_mask(mag):
    """返回 |f| 的局部极大点掩码（3×3 邻域，允许等值平台，边界不判定）。"""
    mag = np.asarray(mag, dtype=np.float64)
    padded = np.pad(mag, 1, mode='edge')
    h, w = mag.shape
    is_max = np.ones((h, w), dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            neighbor = padded[1 + di:1 + di + h, 1 + dj:1 + dj + w]
            # 相对容差吸收浮点舍入，避免对称平台只标出单个点
            is_max &= mag >= neighbor * (1.0 - 1e-9)
    # 边界像素邻域不完整，不参与判定
    is_max[0, :] = is_max[-1, :] = False
    is_max[:, 0] = is_max[:, -1] = False
    return is_max


def detect_features(f_z, rgb, vmin=None, vmax=None):
    """
    在图上叠加特征标记：

    - 零点  → 红色（|f| 的局部极小点，且低于自适应下界 vmin）
    - 极点  → 白色（|f| 的局部极大点，且高于自适应上界 vmax）
    - 分支点 → 蓝色
    - 边缘  → 变暗（叠加 Canny 边缘）
    """
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    img = rgb.copy()
    mag = np.abs(f_z)

    # 1) 边缘
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 30, 100)

    # 2) 零点标红：局部极小 + 相对阈值（不依赖固定绝对阈值）
    local_min = _local_minima_mask(mag)
    zero_thr = 1e-3 if vmin is None else float(vmin)
    zeros = local_min & np.isfinite(mag) & (mag < zero_thr)
    img[zeros] = [255, 0, 0]

    # 3) 极点标白：局部极大 + 相对阈值（或直接发散）
    local_max = _local_maxima_mask(mag)
    pole_thr = 1e4 if vmax is None else float(vmax)
    poles = (local_max & np.isfinite(mag) & (mag > pole_thr)) | np.isinf(mag)
    img[poles] = [255, 255, 255]

    # 4) 分支点标蓝（x、y 两方向角度差之和超过阈值）
    ang = np.angle(f_z)
    d_ang = np.diff(ang, axis=0)[:, :-1] + np.diff(ang, axis=1)[:-1, :]
    d_ang = (d_ang + np.pi) % (2 * np.pi) - np.pi
    branch = np.zeros_like(ang, dtype=bool)
    branch[:-1, :-1] = np.abs(d_ang) > np.pi * 1.5
    branch = cv2.dilate(branch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    img[branch] = [0, 0, 255]

    # 5) 边缘变暗
    img[edges > 0] = (img[edges > 0] * 0.5).astype(np.uint8)
    return img


# ---------------------------------------------------------------------------
# 渲染调度
# ---------------------------------------------------------------------------

def render_domain_coloring(f_z, vmin, vmax, scheme='A', use_log=True, detect=False):
    """按配色方案渲染为 uint8 RGB，可选叠加特征标记。"""
    f_z = np.asarray(f_z)
    if scheme == 'A':
        rgb = render_opt(f_z, vmin, vmax, use_log=use_log,
                         saturation=_SCHEME_A_SATURATION)
    elif scheme == 'B':
        rgb = _scheme_B(f_z, vmin, vmax, use_log)
    elif scheme == 'C':
        rgb = _scheme_C(f_z, vmin, vmax, use_log)
    else:
        raise ValueError("未知配色方案，可选 A / B / C。")
    if detect:
        rgb = detect_features(f_z, rgb, vmin=vmin, vmax=vmax)
    return rgb


# ---------------------------------------------------------------------------
# 交互窗口
# ---------------------------------------------------------------------------

def interactive_visualize(expr_str):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    func = parse_expression(expr_str)
    if not callable(func):
        raise ValueError(func)

    radius0 = 3.0
    resolution = 300

    Z = create_grid_opt(-radius0, radius0, -radius0, radius0, resolution)
    f_z = func(Z)
    vmin, vmax = calc_range_opt(f_z)
    rgb = render_domain_coloring(f_z, vmin, vmax, scheme='A', detect=True)

    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(bottom=0.35)
    im = ax.imshow(rgb, extent=[-radius0, radius0, -radius0, radius0],
                   origin="lower")
    ax.set_title(f"动态交互 - f(z) = {expr_str}")

    ax_scale = plt.axes([0.15, 0.20, 0.65, 0.03])
    ax_scheme = plt.axes([0.15, 0.15, 0.65, 0.03])
    s_scale = Slider(ax_scale, '缩放半径', 0.5, 10.0, valinit=radius0)
    s_scheme = Slider(ax_scheme, '方案 (1A/2B/3C)', 1, 3, valinit=1, valstep=1)

    schemes = {1: 'A', 2: 'B', 3: 'C'}

    def update(val):
        radius = s_scale.val
        current_scheme = schemes[int(s_scheme.val)]

        Z = create_grid_opt(-radius, radius, -radius, radius, resolution)
        f_z = func(Z)
        vmin, vmax = calc_range_opt(f_z)
        new_rgb = render_domain_coloring(f_z, vmin, vmax,
                                         scheme=current_scheme, detect=True)
        im.set_data(new_rgb)
        im.set_extent([-radius, radius, -radius, radius])
        ax.set_title(f"动态交互 [{current_scheme}]: f(z) = {expr_str}"
                     f" (半径: {radius:.1f})")
        fig.canvas.draw_idle()

    s_scale.on_changed(update)
    s_scheme.on_changed(update)
    plt.show()


# ---------------------------------------------------------------------------
# 离线校验（不弹窗）
# ---------------------------------------------------------------------------

def _render_check(expr_str, out_path=None):
    import matplotlib.pyplot as plt

    func = parse_expression(expr_str)
    if not callable(func):
        raise ValueError(func)

    Z = create_grid_opt(-3, 3, -3, 3, 300)
    f_z = func(Z)
    vmin, vmax = calc_range_opt(f_z)
    rgb = render_domain_coloring(f_z, vmin, vmax, scheme='A', detect=True)

    if out_path is None:
        out_path = os.path.join(PROJECT_DIR, "images", "feature_check.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(rgb, extent=[-3, 3, -3, 3], origin="lower")
    ax.set_title(f"特征识别 - f(z) = {expr_str}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    mag = np.abs(f_z)
    local_min = _local_minima_mask(mag)
    local_max = _local_maxima_mask(mag)
    n_zero = int(np.sum(local_min & np.isfinite(mag) & (mag < vmin)))
    n_pole = int(np.sum((local_max & np.isfinite(mag) & (mag > vmax)) | np.isinf(mag)))
    return out_path, rgb.shape, n_zero, n_pole


def main():
    parser = argparse.ArgumentParser(description="交互式复变函数域着色")
    parser.add_argument("expr", nargs="?", default="z**2+1/z",
                        help="复变函数表达式，例如 z**3 + 1/z")
    parser.add_argument("--check", action="store_true",
                        help="离线渲染一张带特征标记图（不弹窗）")
    args = parser.parse_args()

    if args.check:
        matplotlib.use("Agg")
    else:
        matplotlib.use("TkAgg")

    if args.check:
        out, shape, n_zero, n_pole = _render_check(args.expr)
        print(f"图片已保存  : {out}")
        print(f"RGB 形状    : {shape}")
        print(f"标记零点像素: {n_zero}，标记极点像素: {n_pole}")
    else:
        print(f"正在启动动态可视化: {args.expr}")
        interactive_visualize(args.expr)


if __name__ == "__main__":
    main()
