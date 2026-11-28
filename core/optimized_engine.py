# -*- coding: utf-8 -*-
"""
optimized_engine.py —— NumPy 向量化优化版渲染核心
=================================================

针对 zip 中基础核心引擎的两处内存/耗时热点做优化：

1. ``create_grid_opt``
   用一维 linspace + 广播直接构造复数网格，绕开 ``np.meshgrid``
   产生的两张完整 float64 中间网格 (X、Y)，把网格阶段的瞬态内存
   降低约一半。

2. ``render_opt``
   域着色渲染全程改用 float32 中间量，并在最终一步直接产出
   uint8 (0~255) RGB；避免 float64 的 HSV 三通道堆叠与 float64
   RGB 副本，显著降低渲染阶段的峰值内存与内存带宽。

3. ``calc_range_opt``
   自适应明度范围改为原地把非有限值置 NaN 后调用 ``np.nanpercentile``，
   免去布尔掩码切片产生的整份拷贝。

其余接口与底层 ``core_engine.parse_expression`` 保持一致，可直接替换。
"""

import numpy as np
from matplotlib.colors import hsv_to_rgb

from core_engine import parse_expression

__all__ = [
    "create_grid_opt",
    "calc_range_opt",
    "render_opt",
    "pipeline_opt",
]

_EPS = 1e-12
_TWO_PI = float(2.0 * np.pi)


def create_grid_opt(xmin, xmax, ymin, ymax, resolution=800):
    """省内存版复平面网格：不物化整张 X、Y，直接广播成复数矩阵。"""
    x = np.linspace(float(xmin), float(xmax), int(resolution))
    y = np.linspace(float(ymin), float(ymax), int(resolution))
    return x[None, :] + 1j * y[:, None]


def calc_range_opt(f_z):
    """省内存版自适应明度范围：原地置 NaN + nanpercentile。"""
    f_z = np.asarray(f_z)
    mag = np.abs(f_z)
    # 原地把 inf / nan 置成 NaN，避免布尔切片再复制一整份
    mag[~np.isfinite(mag)] = np.nan
    if np.isnan(mag).all():
        return (0.0, 1.0)
    vmin, vmax = np.nanpercentile(mag, [1.0, 99.0])
    vmin, vmax = float(vmin), float(vmax)
    if not (np.isfinite(vmin) and np.isfinite(vmax)) or vmax <= vmin:
        if vmax <= vmin:
            vmax = vmin + 1.0
        else:
            return (0.0, 1.0)
    return (vmin, vmax)


def _magnitude_to_value32(mag, vmin, vmax, use_log):
    """float32 版明度映射。"""
    mag = np.asarray(mag, dtype=np.float32)
    vmin = float(vmin)
    vmax = float(vmax)
    if not (np.isfinite(vmin) and np.isfinite(vmax)) or vmax <= vmin:
        vmin, vmax = 0.0, 1.0
    mag = np.where(np.isfinite(mag), mag, np.float32(vmax))
    mag = np.maximum(mag, np.float32(0.0))
    if use_log:
        lower = np.log(vmin + _EPS)
        upper = np.log(vmax + _EPS)
        if upper <= lower:
            upper = lower + 1.0
        value = (np.log(mag + _EPS) - lower) / (upper - lower)
    else:
        value = (mag - vmin) / (vmax - vmin)
    return np.clip(value, 0.0, 1.0).astype(np.float32)


def render_opt(f_z, vmin, vmax, use_log=True, saturation=1.0):
    """
    直接把复数矩阵渲染为 uint8 RGB (H, W, 3)，取值 0~255。

    与 visualize.render_domain_coloring 颜色映射一致 (H=arg, S=1, V=log|f|)，
    仅中间精度为 float32、输出为 uint8。

    saturation: HSV 饱和度，默认 1.0；原交互配色方案 A 采用低饱和 0.35。
    """
    f_z = np.asarray(f_z)
    finite_mask = np.isfinite(f_z)

    # 1) 色相 H (float32)
    angle = np.angle(f_z).astype(np.float32)
    np.nan_to_num(angle, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    hue = (angle + np.float32(np.pi)) / np.float32(_TWO_PI)
    np.mod(hue, np.float32(1.0), out=hue)

    # 2) 明度 V (float32)
    magnitude = np.abs(f_z)
    value = _magnitude_to_value32(magnitude, vmin, vmax, use_log)
    # 奇异点 (inf / nan) 填黑
    value = np.where(finite_mask, value, np.float32(0.0))

    # 3) HSV 三通道 (float32)，预分配避免额外 ones 临时数组
    hsv = np.empty(f_z.shape + (3,), dtype=np.float32)
    hsv[..., 0] = hue
    hsv[..., 1] = np.float32(saturation)
    hsv[..., 2] = value

    # 4) HSV -> RGB (float32) -> uint8
    rgb = hsv_to_rgb(hsv)
    rgb = np.clip(rgb, 0.0, 1.0)
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def pipeline_opt(expr, xmin, xmax, ymin, ymax, resolution=800, use_log=True):
    """优化版完整计算链路：解析 → 网格 → 求值 → 范围 → uint8 渲染。"""
    func = parse_expression(expr)
    if not callable(func):
        raise ValueError(func)
    z_grid = create_grid_opt(xmin, xmax, ymin, ymax, resolution)
    f_z = func(z_grid)
    vmin, vmax = calc_range_opt(f_z)
    rgb = render_opt(f_z, vmin, vmax, use_log=use_log)
    return rgb, (z_grid, f_z, vmin, vmax)