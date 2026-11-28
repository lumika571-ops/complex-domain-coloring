# -*- coding: utf-8 -*-
"""
复变函数域着色可视化模块
========================

把 :mod:`core_engine` 计算出的复数矩阵渲染成彩色图像：

- 色相 H ← 辐角 arg(f(z))
- 饱和度 S ← 暂时固定为 1
- 明度 V ← 模长 |f(z)|，按自适应范围（1%~99% 分位数）做对数缩放

直接运行本文件会生成 ``images/test_plot.png``。
"""

import os

import numpy as np

import matplotlib
# 使用无界面后端，保证在命令行 / 服务器环境下也能稳定渲染并保存图片
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

from core_engine import (
    create_complex_grid,
    parse_expression,
    calculate_adaptive_range,
)

__all__ = [
    "render_domain_coloring",
    "visualize_expression",
    "PROJECT_DIR",
    "DEFAULT_OUTPUT_PATH",
]

# 项目根目录（本文件所在目录），用于把图片稳定保存到项目下的 images/
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_PATH = os.path.join(PROJECT_DIR, "images", "test_plot.png")

# 对数缩放时用于避免 log(0) 的极小值
_EPS = 1e-12


def _magnitude_to_value(mag, vmin, vmax, use_log=True):
    """
    把模长 ``|f(z)|`` 映射为 [0, 1] 的明度 V。

    - 非有限值（inf / nan，例如极点处）先饱和到上限；
    - ``use_log=True`` 时按 ``log(|f(z)| + eps)`` 在 ``[vmin, vmax]`` 内线性插值，
      这样数量级差异很大的区域也能同时看清；
    - 结果统一截断到 [0, 1]，超出范围的值做截断处理。
    """
    mag = np.asarray(mag, dtype=np.float64)
    vmin = float(vmin)
    vmax = float(vmax)

    # 范围异常时退回 0~1，避免后面除零
    if not (np.isfinite(vmin) and np.isfinite(vmax)) or vmax <= vmin:
        vmin, vmax = 0.0, 1.0

    # inf / nan 属于奇异点，先按上限处理（后续在 render 中会被涂黑）
    mag = np.where(np.isfinite(mag), mag, vmax)
    mag = np.maximum(mag, 0.0)

    if use_log:
        # 加 epsilon 避免 log(0)
        lower = np.log(vmin + _EPS)
        upper = np.log(vmax + _EPS)
        if upper <= lower:  # vmin 与 vmax 极度接近时的兜底
            upper = lower + 1.0
        value = (np.log(mag + _EPS) - lower) / (upper - lower)
    else:
        value = (mag - vmin) / (vmax - vmin)

    return np.clip(value, 0.0, 1.0)


def render_domain_coloring(f_z, vmin, vmax, use_log=True):
    """
    把复数矩阵渲染成 RGB 图像数组。

    参数
    ----
    f_z : numpy.ndarray
        复数矩阵，通常形状为 ``(H, W)``。
    vmin, vmax : float
        明度映射范围，一般来自 :func:`core_engine.calculate_adaptive_range`。
    use_log : bool
        是否使用对数缩放；模长跨越多个数量级时推荐 True。

    返回
    ----
    numpy.ndarray
        形状为 ``(H, W, 3)``、取值在 [0, 1] 的 RGB 数组。
    """
    f_z = np.asarray(f_z)

    # 1) 色相 H：np.angle 的范围是 [-pi, pi]，线性归一化到 [0, 1]
    angle = np.angle(f_z)
    # 奇异点处的辐角没有意义，先填 0（这些像素随后会被涂黑）
    angle = np.nan_to_num(angle, nan=0.0, posinf=0.0, neginf=0.0)
    hue = (angle + np.pi) / (2.0 * np.pi)
    hue = np.mod(hue, 1.0)  # angle == pi 时结果恰为 1.0，取模归到 0

    # 2) 明度 V：由模长经自适应范围缩放得到
    magnitude = np.abs(f_z)
    value = _magnitude_to_value(magnitude, vmin, vmax, use_log=use_log)

    # 3) 饱和度 S：暂时固定为 1，后续可由配色方案进一步优化
    saturation = np.ones_like(value)

    # 奇异点（inf / nan）统一渲染为黑色，避免 NaN 造成花屏
    finite_mask = np.isfinite(f_z)
    value = np.where(finite_mask, value, 0.0)

    # 组合成 HSV 数组，最后一维依次为 [H, S, V]
    hsv = np.stack([hue, saturation, value], axis=-1)

    # HSV -> RGB（输入输出均为 [0, 1] 浮点数）
    return hsv_to_rgb(hsv)


def visualize_expression(expr_str, xmin=-2.0, xmax=2.0, ymin=-2.0, ymax=2.0,
                         resolution=800, output_path=None, use_log=True):
    """
    完整流水线：解析表达式 → 生成复数网格 → 计算 f(z) → 自适应明度范围
    → HSV 上色 → ``imshow`` 渲染并保存为 PNG。

    参数
    ----
    expr_str : str
        复变函数表达式，例如 ``"z**2 + 1/z"``。
    xmin, xmax, ymin, ymax : float
        绘图范围，默认 x、y 均为 [-2, 2]。
    resolution : int
        网格分辨率，默认 800。
    output_path : str or None
        图片保存路径；默认 ``<项目目录>/images/test_plot.png``。
    use_log : bool
        明度是否使用对数缩放。

    返回
    ----
    dict
        包含 ``path``（图片绝对路径）、``shape``、``vmin``、``vmax``。
    """
    if output_path is None:
        output_path = DEFAULT_OUTPUT_PATH

    # 1) 解析表达式（失败时 parse_expression 返回中文提示字符串）
    func = parse_expression(expr_str)
    if not callable(func):
        raise ValueError(f"表达式 “{expr_str}” 解析失败：{func}")

    # 2) 生成网格并计算复数结果
    z_grid = create_complex_grid(xmin, xmax, ymin, ymax, resolution)
    f_z = func(z_grid)

    # 3) 自适应明度范围（剔除 inf / nan 后取 1% ~ 99% 分位数）
    vmin, vmax = calculate_adaptive_range(f_z)

    # 4) HSV 域着色
    rgb = render_domain_coloring(f_z, vmin, vmax, use_log=use_log)

    # 5) 确保输出目录（例如 images/）存在
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)

    # 6) 渲染：extent 保证坐标轴范围正确，origin="lower" 让 y 轴自下而上
    fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
    ax.imshow(
        rgb,
        extent=[xmin, xmax, ymin, ymax],
        origin="lower",
        interpolation="nearest",
    )
    ax.set_xlabel("Re(z)")
    ax.set_ylabel("Im(z)")
    ax.set_title(f"Domain Coloring:  f(z) = {expr_str}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)  # 及时释放画布，方便后续批量生成图片

    return {
        "path": os.path.abspath(output_path),
        "shape": f_z.shape,
        "vmin": float(vmin),
        "vmax": float(vmax),
    }


if __name__ == "__main__":
    print("=" * 60)
    print("复变函数域着色 - 可视化")
    print("=" * 60)

    expression = "z**2 + 1/z"
    images_dir = os.path.join(PROJECT_DIR, "images")
    output_path = os.path.join(images_dir, "test_plot.png")

    # 确保 images/ 目录存在，不存在则自动创建
    os.makedirs(images_dir, exist_ok=True)

    print(f"表达式       : {expression}")
    try:
        result = visualize_expression(expression, output_path=output_path)
    except ValueError as exc:
        print(f"[错误] {exc}")
        raise SystemExit(1)

    print(f"网格形状     : {result['shape']}")
    print(f"动态范围     : vmin={result['vmin']:.6g}, vmax={result['vmax']:.6g}")
    print(f"图片保存路径 : {result['path']}")
