# -*- coding: utf-8 -*-
"""
export_module.py —— 数据导出与图像导出接口
===========================================

提供第三部分要求的两种导出能力：

A. 数据导出
   - ``export_csv``  坐标 + f(z) 值导出为 CSV (分块写入，控制峰值内存)
   - ``export_json`` 元信息 + 采样点导出为 JSON

B. 图像导出
   - ``export_image_raw``    直接把 uint8 RGB 数组存成 PNG (无坐标轴)
   - ``export_image_figure`` 带坐标轴、标题的可视化 PNG

所有导出均支持 ``max_points`` 均匀降采样，避免 800x800=64 万行
直接把文件撑得过大；默认 CSV/JSON 都做降采样，也可传 None 导出全量。
"""

import os
import json

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

__all__ = [
    "export_csv",
    "export_json",
    "export_image_raw",
    "export_image_figure",
    "export_all",
]

_HEADERS = ["x", "y", "re", "im", "mag", "arg"]


def _safe_float(v):
    """把非有限值转成 None (JSON 合法的 null)，其余转 float。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _sample_stride(shape, max_points):
    """按总点数上限计算两个方向上的均匀采样步长。"""
    if max_points is None:
        return 1
    h, w = shape
    n = h * w
    if n <= max_points:
        return 1
    stride = int(np.ceil(np.sqrt(n / max_points)))
    return max(1, stride)


def _build_columns(z_grid, f_z, stride):
    x = z_grid.real[::stride, ::stride]
    y = z_grid.imag[::stride, ::stride]
    re = f_z.real[::stride, ::stride]
    im = f_z.imag[::stride, ::stride]
    mag = np.abs(f_z[::stride, ::stride])
    arg = np.angle(f_z[::stride, ::stride])
    return x, y, re, im, mag, arg


def export_csv(z_grid, f_z, path, max_points=20000, chunk=20000):
    """
    导出坐标与 f(z) 逐点为 CSV。

    列：``x, y, re, im, mag, arg``。
    ``max_points`` 控制最大行数 (均匀降采样)，``chunk`` 控制分块写盘，
    双双降低峰值内存。
    """
    stride = _sample_stride(z_grid.shape, max_points)
    cols = _build_columns(z_grid, f_z, stride)
    n = cols[0].size

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write(",".join(_HEADERS) + "\n")
        flat = [c.ravel() for c in cols]
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            rows = np.column_stack([c[start:stop] for c in flat])
            np.savetxt(fh, rows, delimiter=",", fmt="%.12g")
    return {"path": os.path.abspath(path), "rows": int(n)}


def export_json(z_grid, f_z, path, max_points=20000):
    """
    导出元信息 + 采样点为 JSON。

    结构：:

        {
          "meta":   {"resolution", "xmin/xmax/ymin/ymax", "n_points"},
          "points": [[x, y, re, im, mag, arg], ...]
        }

    非有限值 (奇异点) 写成 ``null``，保证输出是合法 JSON。
    """
    h, w = z_grid.shape
    stride = _sample_stride(z_grid.shape, max_points)
    cols = _build_columns(z_grid, f_z, stride)

    points = []
    for i in range(cols[0].shape[0]):
        for j in range(cols[0].shape[1]):
            row = [_safe_float(c[i, j]) for c in cols]
            points.append(row)

    payload = {
        "meta": {
            "resolution": [int(h), int(w)],
            "xmin": float(z_grid.real.min()),
            "xmax": float(z_grid.real.max()),
            "ymin": float(z_grid.imag.min()),
            "ymax": float(z_grid.imag.max()),
            "stride": int(stride),
            "n_points": len(points),
        },
        "points": points,
    }

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    return {"path": os.path.abspath(path), "n_points": len(points)}


def export_image_raw(rgb, path):
    """把 RGB 数组直接存为 PNG (自动按 float/uint8 处理)。"""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0.0, 1.0)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mpimg.imsave(path, rgb)
    return {"path": os.path.abspath(path), "shape": list(rgb.shape)}


def export_image_figure(expr, rgb, path, extent=(-2, 2, -2, 2), dpi=150):
    """带坐标轴的完整可视化图 (matplotlib)。"""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0.0, 1.0)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)
    ax.imshow(rgb, extent=list(extent), origin="lower", interpolation="nearest")
    ax.set_xlabel("Re(z)")
    ax.set_ylabel("Im(z)")
    ax.set_title(f"Domain Coloring:  f(z) = {expr}")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return {"path": os.path.abspath(path)}


def export_all(expr, z_grid, f_z, rgb, out_dir, max_points=20000,
               extent=(-2, 2, -2, 2)):
    """一键导出 CSV + JSON + 两张 PNG，返回各产物路径。"""
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    result["csv"] = export_csv(z_grid, f_z,
                               os.path.join(out_dir, "data.csv"), max_points)
    result["json"] = export_json(z_grid, f_z,
                                 os.path.join(out_dir, "data.json"), max_points)
    result["image_raw"] = export_image_raw(rgb, os.path.join(out_dir, "plot_raw.png"))
    result["image_figure"] = export_image_figure(
        expr, rgb, os.path.join(out_dir, "plot_figure.png"), extent)
    return result