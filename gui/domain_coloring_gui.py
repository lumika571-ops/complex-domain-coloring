# -*- coding: utf-8 -*-
"""
复变函数域着色可视化工作台（PyQt5 + Matplotlib）
=====================================================================
单文件版本：在原「完整可视化界面」基础上，新增边缘检测与零点／极点／
分支点识别，其余功能（配色、预览、导出、网格、等比例等）保持不变。

-------------------------------------------------------------------------
一、界面与交互（原需求「3. 完整可视化界面开发」）
-------------------------------------------------------------------------
(1) 分区一体化界面   ①函数输入 ②参数设置 ③特征识别 ④操作 ⑤结果输出，
                     右栏图像画布 + Matplotlib 工具栏；QSplitter 分隔，
                     窗口按屏幕可用区域自适应，小屏左栏纵向滚动。
(2) 交互             一键生成、重置画布、参数微调、实时预览（防抖 220 ms）
(3) 基础设置         分辨率调节（滑杆 + 数值框联动）、配色切换（A/B/C）、
                     网格开关、点位标记开关（零点/极点/分支点分类控制）
(4) 兼容性修复       卡顿：HLS→RGB 全向量化（原 colorsys 逐点循环 16 万次 → 3 次
                     numpy 运算）、预览降采样、坐标轴复用、纯显示开关走缓存；
                     缩放异常：aspect='equal' 锁定比例 + constrained_layout +
                     高分屏 AA_EnableHighDpiScaling；
                     按钮失效：槽函数异常隔离并打印回溯、渲染重入保护、
                     首帧延迟到事件循环启动后再绘制。

-------------------------------------------------------------------------
二、边缘检测与特征识别（原需求「第二个任务：边沿/特征识别」）
-------------------------------------------------------------------------
边缘检测（三种模式，均可叠加到图像上）
    · 亮度 Canny   —— 对渲染图的亮度做 Canny（与 interactive_app 的做法一致，
                      需要 opencv；缺失时用 numpy 复刻：Sobel 梯度按 99% 分位定标、
                      四方向非极大值抑制、双阈值 + 滞后连接）
    · 模长梯度     —— 对 log|f(z)| 取梯度，按「边缘占比」取分位数阈值，
                      刻画等模线的密集处
    · 相位跳变     —— 相邻像素相位差超过 π/2 的位置（相位剧变，落在奇点与割线附近）
    描边样式：变暗 50% / 描黑 / 描白

特征识别（幂律指数法：对 log|f| 关于 log r 做最小二乘拟合，比相位绕数稳）
    在候选点周围若干同心圆环上采样 |f|，拟合 log|f| ≈ m·log r + c：
        · m = +k（整数）          → 零点，阶数 k        （z**2 → 2 阶）
        · m = -k（整数）          → 极点，阶数 k        （1/(z-1)**2 → 2 阶）
        · m = 半整数 / 分数       → 分支点，绕数 m      （sqrt z → 0.5，z**(1/3) → 1/3）
        · m ≈ 0 且 |f| 在该点发散  → 对数型分支点（log z 在 0 处，绕数记为 1）
    候选点取 |f| 的局部极小（趋于 0）/ 局部极大（发散）/ 非有限像素，
    阈值用全图中位数的倍数，免去按函数调参。
    之所以不用相位绕数：sqrt 类分支点的相位在支割线上正好跳 π，折回 (-π, π]
    后绕数被抹成 0；而 z**2 这类高阶零点在紧贴奇点的小环上又会相位混叠丢阶数。
    |f| 在支割线两侧连续，圆环采样不受割线影响，所以幂律法对这两类都稳。
    颜色沿用本项目 interactive_app 的约定：零点红、极点白、分支点蓝

运行：conda activate test  →  python domain_coloring_gui.py
依赖：numpy / matplotlib / PyQt5；opencv-python 可选（仅 Canny 模式用到）
"""

import sys
import time
import traceback
import warnings

import numpy as np

import matplotlib as mpl

mpl.use("Qt5Agg")                                   # 显式绑定 Qt5 后端，避免被 TkAgg 抢占
mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
mpl.rcParams["axes.unicode_minus"] = False

from matplotlib.figure import Figure
from matplotlib.colors import hsv_to_rgb
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

try:                                                # 边缘检测的 Canny 分支，缺失时自动回退
    import cv2
    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

_TWO_PI = float(2.0 * np.pi)

# 特征点样式：沿用 interactive_app 的配色约定（红零点 / 白极点 / 蓝分支点）
FEATURE_STYLE = {
    "zero": ("零点", "#e11d48", "o"),
    "pole": ("极点", "#ffffff", "s"),
    "branch": ("分支点", "#2563eb", "^"),
}
FEATURE_ORDER = ("branch", "pole", "zero")          # 去重时的优先级：分支点最高


# =====================================================================
# 一、配色内核（与参考图 interactive_app / optimized_engine 一致：HSV + 对数分位数）
# =====================================================================
_EPS = 1e-12


def _adaptive_range(mod):
    """按 |f| 的 1% / 99% 分位数取明度自适应上下界（剔除 inf / nan）。"""
    m = np.asarray(mod, dtype=float).copy()
    m[~np.isfinite(m)] = np.nan
    if np.isnan(m).all():
        return 0.0, 1.0
    vmin, vmax = np.nanpercentile(m, [1.0, 99.0])
    vmin, vmax = float(vmin), float(vmax)
    if not (np.isfinite(vmin) and np.isfinite(vmax)) or vmax <= vmin:
        return 0.0, 1.0
    return vmin, vmax


def _magnitude_to_value(mod, vmin, vmax, use_log=True):
    """把模长按对数（或线性）在 [vmin, vmax] 内归一化到 [0, 1]。"""
    mag = np.where(np.isfinite(mod), mod, vmax)
    mag = np.maximum(mag, 0.0)
    if use_log:
        lower = np.log(vmin + _EPS)
        upper = np.log(vmax + _EPS)
        if upper <= lower:
            upper = lower + 1.0
        value = (np.log(mag + _EPS) - lower) / (upper - lower)
    else:
        value = (mag - vmin) / (vmax - vmin)
    return np.clip(value, 0.0, 1.0)


def colorize(field, scheme="A", saturation=0.35, hue_offset=0.0,
             mod_contours=(0.5, 1.0, 2.0, 4.0), line_width=0.6):
    """把 (arg, |f|) 映射成 RGB 图像（HSV 域着色，与参考图一致）。field 由 compute_field 产生。"""
    arg = field["arg"]
    mod = field["mod"]
    finite = np.isfinite(mod)
    vmin, vmax = _adaptive_range(mod)
    val = _magnitude_to_value(mod, vmin, vmax, use_log=True)
    val = np.where(finite, val, 0.0)                       # 奇异点填黑

    if scheme == "A":
        # 方案 A：低饱和渐变，色相=辐角，明度 V=对数归一化 |f|
        hue = (arg / _TWO_PI + 0.5 + hue_offset) % 1.0
        hsv = np.stack([hue, np.full(arg.shape, saturation, dtype=float), val], axis=-1)

    elif scheme == "B":
        # 方案 B：8 段离散色相 + 等相位线（分段交界处涂黑；不含等模线）
        segments = 8
        edges = np.linspace(-np.pi, np.pi, segments + 1)
        mid = 0.5 * (edges[:-1] + edges[1:])
        h_vals = ((mid / _TWO_PI + 0.5 + hue_offset) % 1.0)
        idx = np.digitize(arg, edges[1:-1])
        hue = np.take(h_vals, idx)

        # 等相位线：分段索引在相邻像素处变化的位置（扇区分界线）
        mask = np.zeros(arg.shape, dtype=bool)
        mask |= (idx != np.roll(idx, 1, axis=0))
        mask |= (idx != np.roll(idx, 1, axis=1))

        V = val.copy()
        S = np.ones(arg.shape, dtype=float)
        V[mask] = 0.0
        S[mask] = 0.0
        hsv = np.stack([hue, S, V], axis=-1)

    elif scheme == "C":
        # 方案 C：双色（上半平面橙 / 下半平面蓝）+ 正弦网格纹理
        hue = np.where(arg >= 0, 0.08, 0.60)
        hue = (hue + hue_offset) % 1.0
        h, w = arg.shape
        gx = np.linspace(0.0, 1.0, w)
        gy = np.linspace(0.0, 1.0, h)
        grid = (np.sin(gx[None, :] * 50.0) * np.sin(gy[:, None] * 50.0)) * 0.1
        V = np.clip(val + grid, 0.0, 1.0)
        hsv = np.stack([hue, np.full(arg.shape, 0.8, dtype=float), V], axis=-1)

    else:
        raise ValueError("未知配色方案：%r" % (scheme,))

    return np.clip(hsv_to_rgb(hsv), 0.0, 1.0)


# =====================================================================
# 二、场计算
# =====================================================================
def compute_field(f, x_range, y_range, res):
    """在复平面矩形上采样 f，返回坐标、W、辐角、模。"""
    res = int(res)
    x = np.linspace(x_range[0], x_range[1], res)
    y = np.linspace(y_range[0], y_range[1], res)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y
    W = f(Z)
    return {
        "x": x, "y": y, "Z": Z, "W": W,
        "arg": np.angle(W),
        "mod": np.abs(W),
    }


def _wrap_pi(delta):
    """把角差折回 (-π, π]。"""
    return (delta + np.pi) % _TWO_PI - np.pi


def _local_extreme(values, find_max=True):
    """3×3 邻域局部极值掩膜（补边处理，边界像素不参与判定）。"""
    padded = np.pad(values, 1, mode="edge")
    h, w = values.shape
    flag = np.ones((h, w), dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            nb = padded[1 + di:1 + di + h, 1 + dj:1 + dj + w]
            if find_max:
                flag &= (values >= nb)
            else:
                flag &= (values <= nb)
    flag[0, :] = flag[-1, :] = False
    flag[:, 0] = flag[:, -1] = False
    return flag


def _cluster_points(points, tol, max_points=800):
    """把邻接的候选像素合并成一个点（取均值）。points 为 (N, 2) 的 (x, y)。"""
    if len(points) == 0:
        return []
    pts = np.asarray(points, dtype=float)
    if len(pts) > max_points:
        pts = pts[:max_points]
    used = np.zeros(len(pts), dtype=bool)
    out = []
    for i in range(len(pts)):
        if used[i]:
            continue
        d = np.hypot(pts[:, 0] - pts[i, 0], pts[:, 1] - pts[i, 1])
        sel = d <= tol
        used |= sel
        out.append((float(pts[sel, 0].mean()), float(pts[sel, 1].mean())))
    return out


def _index_of(z, x, y):
    """复数坐标 → 最近的网格下标 (i, j)。"""
    j = int(np.argmin(np.abs(x - z.real)))
    i = int(np.argmin(np.abs(y - z.imag)))
    return i, j


# =====================================================================
# 三、特征识别：零点 / 极点 / 分支点
# =====================================================================
# 判定思路
# ---------------------------------------------------------------------
# 单纯用相位绕数在离散网格上并不可靠：
#   · sqrt(z)、z**(1/3) 这类分支点的相位在支割线上正好跳 π，折回 (-π, π]
#     后既不算 +π 也不算 -π，绕数被抹成 0，根本认不出分支点；
#   · z**2 这类高阶零点在紧贴奇点的 2×2 小环上相位一步转过半圈以上，
#     发生混叠，只得到 1 阶。
# 因此这里改用"模长的幂律指数"：
#       |f(z)| ≈ C · |z - z0|^m
# 在以候选点为中心的若干同心圆环上采样 log|f|，对 log r 做最小二乘，斜率即 m：
#   m = +k（整数）     → 零点，阶数 k          (z**2   → 2)
#   m = -k（整数）     → 极点，阶数 k          (1/(z-1)**2 → 2)
#   m = 半整数 / 分数  → 分支点，绕数 m        (sqrt z → 0.5，z**(1/3) → 1/3)
#   m ≈ 0 且 |f| 发散  → 对数型分支点          (log z 在 0 处，绕数记为 1)
# |f| 在支割线两侧连续，圆环采样不受割线影响，比相位法稳。

def _slope_exponent(field, i, j, radii=(2.0, 3.0, 4.5, 6.5, 9.0), samples=16):
    """
    在 (i, j) 周围取若干同心圆环，采样 log|f| 并对 log r 做最小二乘，
    返回 (幂律指数 m, 拟合优度 R²)；有效数据不足时返回 (None, 0.0)。

    radii 以像素计：最近的环要离开奇点 2 个像素，避免网格量化误差；
    最远的环控制在 10 个像素内，避免把邻近的另一个奇点算进来。
    """
    mod = field["mod"]
    h, w = mod.shape
    theta = np.linspace(0.0, _TWO_PI, samples, endpoint=False)
    lr, lm = [], []
    for r in radii:
        ii = i + np.round(r * np.sin(theta)).astype(int)
        jj = j + np.round(r * np.cos(theta)).astype(int)
        ok = (ii >= 0) & (ii < h) & (jj >= 0) & (jj < w)
        if not ok.any():
            continue
        vals = mod[ii[ok], jj[ok]]
        vals = vals[np.isfinite(vals) & (vals > 0.0)]
        if vals.size < samples // 2:
            continue
        lr.append(np.log(r))
        lm.append(float(np.mean(np.log(vals))))
    if len(lr) < 3:
        return None, 0.0

    lr = np.asarray(lr, dtype=float)
    lm = np.asarray(lm, dtype=float)
    slope, intercept = np.polyfit(lr, lm, 1)
    pred = slope * lr + intercept
    ss_tot = float(((lm - lm.mean()) ** 2).sum())
    ss_res = float(((lm - pred) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return float(slope), float(r2)


# 常见分数指数（分支点绕数）与吸附容差
_FRACTIONS = (1.0 / 4.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 3.0 / 4.0)


def _snap_order(m):
    """把拟合出的指数吸附到常见分数（1/4、1/3、1/2、2/3、3/4），便于读数。"""
    a = abs(m)
    for val in _FRACTIONS:
        if abs(a - val) <= 0.06:
            return val if m > 0 else -val
    return float(round(m, 2))


def _classify_feature(m, r2, is_small, is_big):
    """
    由幂律指数判定类别与阶数/绕数，返回 (kind, order)，无法判定时 (None, 0.0)。
    is_small / is_big 表示该点 |f| 明显小于 / 大于全图中位数（即趋于 0 / 发散）。
    """
    if m is not None and r2 >= 0.90:
        k = int(round(m))
        frac = abs(m - float(k))
        if frac <= 0.18 and k >= 1:
            return "zero", float(k)
        if frac <= 0.18 and k <= -1:
            return "pole", float(abs(k))
        if abs(m) >= 0.20:
            if is_big and abs(m) < 0.45:
                return "branch", 1.0            # 对数型：|f| 发散但无边界的幂次
            return "branch", _snap_order(m)
    # 幂律不明显（贴边、被邻近奇点干扰、或非幂律奇点）：退回模长行为
    if is_small:
        return "zero", 1.0
    if is_big:
        return "pole", 1.0
    return None, 0.0


def _feature_seeds(field, tol):
    """
    候选位置 = |f| 的局部极小（零点候选）∪ 局部极大（极点候选）∪ 非有限像素。

    阈值取全图 |f| 中位数的倍数（0.3 倍以下判为"趋于 0"，2 倍以上判为"发散"），
    这样对不同函数的模长量级都适用，不需要用户调参。
    """
    mod = field["mod"]
    finite = mod[np.isfinite(mod)]
    finite = finite[finite > 0.0]
    med = float(np.median(finite)) if finite.size else 1.0
    if not np.isfinite(med) or med <= 0.0:
        med = 1.0

    m_safe = np.nan_to_num(mod, nan=np.inf, posinf=np.inf)
    small = _local_extreme(m_safe, find_max=False) & (mod < 0.30 * med)
    big = _local_extreme(m_safe, find_max=True) & (mod > 2.0 * med)
    bad = ~np.isfinite(mod)

    parts = []
    for mask in (small, big, bad):
        ii, jj = np.nonzero(mask)
        if ii.size:
            parts.append(np.column_stack([field["x"][jj], field["y"][ii]]))
    if not parts:
        return [], med

    pts = np.vstack(parts)
    if len(pts) > 600:                          # 割线之类造成的候选过多时截断
        pts = pts[:600]
    seeds = [_index_of(complex(cx, cy), field["x"], field["y"])
             for cx, cy in _cluster_points(pts, tol)]
    return seeds, med


def detect_features(field):
    """
    识别零点、极点、分支点。

    返回 {"zero": [...], "pole": [...], "branch": [...]}，
    每项为 {"z": complex, "order": float}：零点/极点的 order 是阶数，
    分支点的 order 是绕数（0.5 表示相位只转了半圈，1/3 表示三分之一圈）。
    """
    x, y = field["x"], field["y"]
    mod = field["mod"]
    dx = abs(float(x[1] - x[0])) if x.size > 1 else 1.0
    dy = abs(float(y[1] - y[0])) if y.size > 1 else 1.0
    tol = 1.6 * max(dx, dy)

    seeds, med = _feature_seeds(field, tol)
    raw = []                                    # (z, kind, order)
    for i, j in seeds:
        m_ij = float(mod[i, j])
        is_div = not np.isfinite(m_ij)
        is_small = (not is_div) and m_ij < 0.30 * med
        is_big = is_div or m_ij > 2.0 * med
        m, r2 = _slope_exponent(field, i, j)
        kind, order = _classify_feature(m, r2, is_small, is_big)
        if kind is not None:
            raw.append((complex(float(x[j]), float(y[i])), kind, float(order)))

    # 去重：分支点优先，相邻候选合并（同一奇点周围的多个环只报一次）
    merged = {"zero": [], "pole": [], "branch": []}
    kept = []
    for kind in FEATURE_ORDER:
        for z, k, order in [r for r in raw if r[1] == kind]:
            hit = False
            for kz, kk in kept:
                if abs(z - kz) <= (2.0 * tol if kk == "branch" else tol):
                    hit = True
                    break
            if hit:
                continue
            merged[kind].append({"z": z, "order": order})
            kept.append((z, kind))

    for key in merged:
        merged[key].sort(key=lambda it: abs(it["z"]))
    return merged


# =====================================================================
# 四、边缘检测
# =====================================================================
def _luminance_u8(rgb):
    """RGB([0,1]) → 8 位灰度（Canny 的输入）。"""
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.ascontiguousarray(np.clip(gray * 255.0 + 0.5, 0, 255).astype(np.uint8))


def _dilate(mask, r=1):
    """把布尔掩膜向外膨胀 r 个像素（让细线在缩略图上仍然看得见）。"""
    out = mask.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di == 0 and dj == 0:
                continue
            out |= np.roll(np.roll(mask, di, axis=0), dj, axis=1)
    return out


def _blur3(g):
    """3×3 均值平滑：先用它抑制配色带来的细碎高频，再做梯度，边缘更干净。"""
    p = np.pad(g, 1, mode="edge")
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0


def _canny_mask(base_rgb, low, high):
    """
    Canny 边缘：环境里有 opencv 就直接调用；否则用 numpy 复刻等价流程
    （3×3 平滑 → Sobel 梯度按 99% 分位定标到 0..255 → 四方向非极大值抑制
    → 双阈值 + 滞后连接）。

    定标这一步是必要的：直接拿 threshold=150 去比原始梯度，稍平缓的配色
    全图梯度都达不到，会得到一个空掩膜。
    """
    gray = _blur3(_luminance_u8(base_rgb).astype(np.float32))
    if _HAS_CV2:
        try:
            return cv2.Canny(np.clip(gray + 0.5, 0, 255).astype(np.uint8),
                             int(low), int(high), L2gradient=True) > 0
        except Exception:
            pass                                    # 落到下面的纯 numpy 复刻

    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    pos = mag[mag > 0]
    if pos.size < 16:
        return np.zeros(gray.shape, dtype=bool)
    scale = float(np.percentile(pos, 99.0))
    if scale <= 1e-6:
        return np.zeros(gray.shape, dtype=bool)
    norm = mag * (255.0 / scale)

    # 梯度方向量化为 4 个方向：0 水平、1 45°、2 垂直、3 135°
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    d = np.zeros(ang.shape, dtype=np.int8)
    d[(ang >= 22.5) & (ang < 67.5)] = 1
    d[(ang >= 67.5) & (ang < 112.5)] = 2
    d[(ang >= 112.5)] = 3

    def shifted(a, s0, s1):
        return np.roll(np.roll(a, s0, axis=0), s1, axis=1)

    nb1 = np.select([d == 0, d == 2, d == 1, d == 3],
                    [shifted(norm, 0, -1), shifted(norm, -1, 0),
                     shifted(norm, -1, -1), shifted(norm, 1, -1)], 0.0)
    nb2 = np.select([d == 0, d == 2, d == 1, d == 3],
                    [shifted(norm, 0, 1), shifted(norm, 1, 0),
                     shifted(norm, 1, 1), shifted(norm, -1, 1)], 0.0)
    ridge = (norm >= nb1) & (norm >= nb2)       # 非极大值抑制，得到单像素宽候选

    strong = ridge & (norm >= float(high))
    weak = ridge & (norm >= float(low))
    if not strong.any():                        # 阈值相对图像过严时自适应放宽
        if not ridge.any():
            return np.zeros(gray.shape, dtype=bool)
        strong = ridge & (norm >= float(np.percentile(norm[ridge], 97.0)))
        weak = strong
    return weak & _dilate(strong, 1)            # 滞后连接：弱边缘须与强边缘相邻


def _modulus_gradient_mask(mod, ratio):
    """log|f| 的梯度：按"边缘占比"取分位数阈值，刻画等模线密集处。"""
    m = np.abs(mod)
    pos = m[np.isfinite(m) & (m > 0)]
    fill = float(np.median(pos)) if pos.size else 1.0
    safe = np.where(np.isfinite(m) & (m > 0), m, fill)
    lm = np.log(safe)
    gx = 0.5 * (np.roll(lm, -1, axis=1) - np.roll(lm, 1, axis=1))
    gy = 0.5 * (np.roll(lm, -1, axis=0) - np.roll(lm, 1, axis=0))
    grad = np.hypot(gx, gy)
    pct = float(np.percentile(grad, max(0.0, 100.0 - float(ratio))))
    return grad > max(pct, 0.05 * float(grad.max()))


def _phase_jump_mask(arg, mod):
    """
    相位跳变：相邻像素的相位差超过 π/2 的位置。

    相位在一步内转过半圈以上，只可能发生在零点、极点附近或支割线上，
    所以这张掩膜勾出的就是"相位剧变"的骨架。
    """
    ok = np.isfinite(mod) & (mod > 0.0)
    dh = np.abs(_wrap_pi(np.diff(arg, axis=1)))
    dv = np.abs(_wrap_pi(np.diff(arg, axis=0)))
    h = (dh > 0.5 * np.pi) & ok[:, :-1] & ok[:, 1:]
    v = (dv > 0.5 * np.pi) & ok[:-1, :] & ok[1:, :]
    mask = np.zeros(arg.shape, dtype=bool)
    mask[:, :-1] |= h
    mask[:, 1:] |= h
    mask[:-1, :] |= v
    mask[1:, :] |= v
    return _dilate(mask, 1)


def detect_edges(field, base_rgb, mode="canny", canny_low=50, canny_high=150, ratio=4.0):
    """返回布尔边缘掩膜（H, W）。mode: canny / gradient / phase。"""
    if mode == "gradient":
        return _modulus_gradient_mask(field["mod"], ratio)
    if mode == "phase":
        return _phase_jump_mask(field["arg"], field["mod"])
    return _canny_mask(base_rgb, canny_low, canny_high)


def apply_edge_style(rgb, edges, style="dim", factor=0.5):
    """把边缘按指定样式叠加到 RGB 上：变暗 / 描黑 / 描白。"""
    if edges is None or not bool(edges.any()):
        return rgb
    out = np.array(rgb, copy=True)
    if style == "black":
        out[edges] = 0.0
    elif style == "white":
        out[edges] = 1.0
    else:
        out[edges] *= factor
    return out


# =====================================================================
# 五、表达式编译与安全求值（编译一次，多次调用）
# =====================================================================
class FunctionSpec(object):
    """把用户输入的字符串编译成 f(z)，并提供常用函数别名。"""

    def __init__(self, expr):
        self.expr = expr
        try:
            self.code = compile(expr, "<f(z)>", "eval")
        except SyntaxError as exc:
            raise ValueError("表达式语法错误：%s" % (exc,))

        self.namespace = {
            "np": np,
            "exp": np.exp, "log": np.log, "ln": np.log,
            "log10": np.log10, "log2": np.log2, "sqrt": np.sqrt,
            "sin": np.sin, "cos": np.cos, "tan": np.tan,
            "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
            "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
            "abs": np.abs, "angle": np.angle, "conj": np.conj,
            "re": np.real, "im": np.imag, "power": np.power,
            "pi": np.pi, "e": np.e,
        }

    def __call__(self, z):
        ns = dict(self.namespace)
        ns["z"] = z
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = eval(self.code, {"__builtins__": {}}, ns)
        return np.broadcast_to(np.asarray(w, dtype=np.complex128), np.shape(z))


def _parse_float_list(text, fallback):
    vals = []
    for tok in str(text).replace("，", ",").replace("、", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = float(tok)
        except ValueError:
            continue
        if v > 0:
            vals.append(v)
    return tuple(vals) if vals else fallback


# =====================================================================
# 六、主窗口
# =====================================================================
APP_STYLE = """
QGroupBox { font-weight: 600; border: 1px solid #c8ccd4; border-radius: 6px;
            margin-top: 9px; padding-top: 8px; background: #fbfcfd; }
QGroupBox::title { subcontrol-origin: margin; left: 9px; padding: 0 4px; color: #24344d; }
QPushButton { padding: 5px 12px; border-radius: 5px; border: 1px solid #b9c0cb; background: #ffffff; }
QPushButton:hover { background: #eef3fb; }
QPushButton:pressed { background: #e1e9f6; }
QPushButton#primary { background: #2563eb; color: #ffffff; border: 1px solid #1d4ed8; font-weight: 600; }
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#primary:pressed { background: #1a45c4; }
QLabel#hint { color: #6b7280; }
QLabel#readout { color: #374151; padding: 2px 4px; }
QPlainTextEdit { border: 1px solid #c8ccd4; border-radius: 5px; background: #ffffff; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { padding: 2px 4px; }
"""


class DomainColoringWindow(QMainWindow):
    # 函数库：显示名 → 可执行表达式
    PRESETS = [
        ("z²", "z**2"),
        ("1/z（单极点）", "1/z"),
        ("e^z", "np.exp(z)"),
        ("sin z", "np.sin(z)"),
        ("log z（支割线）", "np.log(z)"),
        ("z³ - 1", "z**3 - 1"),
        ("(z²-1)/(z²+1)", "(z**2 - 1)/(z**2 + 1)"),
        ("tan z（多极点）", "np.tan(z)"),
        ("√z（分支点）", "np.sqrt(z)"),
        ("1/(z³-1)", "1/(z**3 - 1)"),
        # —— 以下为参考图对应的补充函数（配色方案仍由左侧下拉框手动选择）——
        ("z² + 1/z", "z**2 + 1/z"),
    ]
    SCHEMES = [
        ("A - 低饱和渐变", "A", 0.35),
        ("B - 蚀刻版画", "B", 1.00),
        ("C - 双色调网格", "C", 0.80),
    ]
    EDGE_MODES = [
        ("亮度 Canny", "canny"),
        ("模长梯度", "gradient"),
        ("相位跳变", "phase"),
    ]
    EDGE_STYLES = [
        ("变暗 50%", "dim"),
        ("描黑", "black"),
        ("描白", "white"),
    ]
    DEFAULT = dict(expr="z**2", xmin=-3.0, xmax=3.0, ymin=-3.0, ymax=3.0,
                   res=512, scheme_index=0, saturation=0.35, hue=0.0,
                   grid=True, markers=True, marker_zero=True,
                   marker_pole=True, marker_branch=True,
                   edge_on=True, edge_mode=0, canny_low=50, canny_high=150,
                   edge_ratio=4, edge_style=0,
                   lock_aspect=True, auto_preview=True, contours="0.5, 1, 2, 4")

    PREVIEW_DELAY_MS = 220      # 实时预览防抖间隔
    PREVIEW_MAX_RES = 384       # 预览用的最高采样数（降采样换响应速度）

    def __init__(self):
        super().__init__()
        self.setWindowTitle("复变函数域着色 · 可视化工作台（含边缘 / 特征识别）")
        self.setMinimumSize(1000, 640)   # 1366×768 笔记本也能完整显示

        self._suppress = True        # 程序化改控件时屏蔽预览
        self._rendering = False      # 渲染重入保护
        self._cache = None           # 上一次的场 / 图像缓存，用于纯显示类重绘
        self._current_f = None

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(lambda: self.render(preview=True))

        self._build_ui()
        self._connect_signals()
        self._fit_to_screen()
        self._suppress = False
        self._sync_edge_widgets()

        self.statusBar().showMessage("就绪：修改参数后自动预览，点击「一键生成」可获得全分辨率图像")
        # 首帧延迟到事件循环启动后再画，避免窗口未显示就渲染造成的白屏 / 假死
        QTimer.singleShot(0, lambda: self.render(preview=False))

    # ---------------------------------------------------------------- 界面搭建
    def _build_ui(self):
        self.setStyleSheet(APP_STYLE)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.setCentralWidget(splitter)

        # -------- 左：功能面板（可滚动，适配小屏） --------
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(8, 8, 8, 8)
        panel_layout.setSpacing(7)
        panel_layout.addWidget(self._build_input_group())
        panel_layout.addWidget(self._build_param_group())
        panel_layout.addWidget(self._build_feature_group())
        panel_layout.addWidget(self._build_action_group())
        panel_layout.addWidget(self._build_output_group(), 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # 只允许纵向滚动
        scroll.setMinimumWidth(372)
        scroll.setMaximumWidth(500)
        splitter.addWidget(scroll)

        # -------- 右：图像展示画布 --------
        canvas_box = QWidget()
        canvas_layout = QVBoxLayout(canvas_box)
        canvas_layout.setContentsMargins(6, 6, 6, 6)
        canvas_layout.setSpacing(4)

        self.figure = Figure(figsize=(7.2, 6.2), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.ax = self.figure.add_subplot(111)          # 坐标轴只建一次，后续 clear 复用

        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setIconSize(self.toolbar.iconSize() * 0.85)

        self.readout = QLabel("光标：把鼠标移到画布上，可实时读取 z 与 f(z)")
        self.readout.setObjectName("readout")
        self.readout.setTextInteractionFlags(Qt.TextSelectableByMouse)

        canvas_layout.addWidget(self.toolbar)
        canvas_layout.addWidget(self.canvas, 1)
        canvas_layout.addWidget(self.readout)
        splitter.addWidget(canvas_box)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([392, 900])

        self.canvas.mpl_connect("motion_notify_event", self._on_motion)

    def _build_input_group(self):
        box = QGroupBox("① 函数输入")
        lay = QVBoxLayout(box)
        lay.setSpacing(6)

        row = QHBoxLayout()
        row.addWidget(QLabel("f(z) ="))
        self.input_expr = QLineEdit(self.DEFAULT["expr"])
        self.input_expr.setPlaceholderText("例如  z**2 / 1/z / np.exp(z) / np.log(z+1)")
        self.input_expr.setClearButtonEnabled(True)
        self.input_expr.setMinimumWidth(180)
        row.addWidget(self.input_expr, 1)
        lay.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("函数库"))
        self.cb_preset = QComboBox()
        for name, expr in self.PRESETS:
            self.cb_preset.addItem(name, expr)
        row2.addWidget(self.cb_preset, 1)
        lay.addLayout(row2)

        hint = QLabel("自变量统一为 z；可用 np.* 函数及 exp / sin / log / sqrt / abs / angle / conj / re / im / pi / e")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        return box

    def _build_param_group(self):
        box = QGroupBox("② 参数设置")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(7)
        grid.setColumnStretch(1, 1)

        self.sp_xmin = self._mk_dspin(-50.0, 50.0, 0.1, self.DEFAULT["xmin"])
        self.sp_xmax = self._mk_dspin(-50.0, 50.0, 0.1, self.DEFAULT["xmax"])
        self.sp_ymin = self._mk_dspin(-50.0, 50.0, 0.1, self.DEFAULT["ymin"])
        self.sp_ymax = self._mk_dspin(-50.0, 50.0, 0.1, self.DEFAULT["ymax"])

        grid.addWidget(QLabel("Re 范围"), 0, 0)
        grid.addWidget(self.sp_xmin, 0, 1)
        grid.addWidget(QLabel("~"), 0, 2)
        grid.addWidget(self.sp_xmax, 0, 3)

        grid.addWidget(QLabel("Im 范围"), 1, 0)
        grid.addWidget(self.sp_ymin, 1, 1)
        grid.addWidget(QLabel("~"), 1, 2)
        grid.addWidget(self.sp_ymax, 1, 3)

        # 分辨率：滑杆 + 数值框双向联动，方便"参数微调"
        self.sld_res = QSlider(Qt.Horizontal)
        self.sld_res.setRange(100, 1600)
        self.sld_res.setSingleStep(16)
        self.sld_res.setValue(self.DEFAULT["res"])
        self.sp_res = QSpinBox()
        self.sp_res.setRange(100, 1600)
        self.sp_res.setSingleStep(64)
        self.sp_res.setSuffix(" px")
        self.sp_res.setValue(self.DEFAULT["res"])
        res_row = QHBoxLayout()
        res_row.addWidget(self.sld_res, 1)
        res_row.addWidget(self.sp_res)
        grid.addWidget(QLabel("分辨率"), 2, 0)
        grid.addLayout(res_row, 2, 1, 1, 3)

        self.cb_scheme = QComboBox()
        for text, _, _ in self.SCHEMES:
            self.cb_scheme.addItem(text)
        self.cb_scheme.setCurrentIndex(self.DEFAULT["scheme_index"])
        grid.addWidget(QLabel("配色方案"), 3, 0)
        grid.addWidget(self.cb_scheme, 3, 1, 1, 3)

        self.sp_sat = self._mk_dspin(0.0, 1.0, 0.05, self.DEFAULT["saturation"], decimals=2)
        grid.addWidget(QLabel("饱和度"), 4, 0)
        grid.addWidget(self.sp_sat, 4, 1, 1, 3)

        self.sp_hue = self._mk_dspin(-0.5, 0.5, 0.02, self.DEFAULT["hue"], decimals=2)
        grid.addWidget(QLabel("色相偏移"), 5, 0)
        grid.addWidget(self.sp_hue, 5, 1, 1, 3)

        self.ed_contours = QLineEdit(self.DEFAULT["contours"])
        self.ed_contours.setToolTip("仅方案 B 生效：等模线的 |f| 取值，逗号分隔")
        grid.addWidget(QLabel("等模线"), 6, 0)
        grid.addWidget(self.ed_contours, 6, 1, 1, 3)

        self.chk_grid = QCheckBox("显示网格")
        self.chk_grid.setChecked(self.DEFAULT["grid"])
        self.chk_aspect = QCheckBox("等比例锁定")
        self.chk_aspect.setToolTip("勾选后图像不会被窗口拉伸变形")
        self.chk_aspect.setChecked(self.DEFAULT["lock_aspect"])
        self.chk_preview = QCheckBox("实时预览")
        self.chk_preview.setChecked(self.DEFAULT["auto_preview"])
        chk_row = QHBoxLayout()
        for w in (self.chk_grid, self.chk_aspect, self.chk_preview):
            chk_row.addWidget(w)
        chk_row.addStretch()
        grid.addLayout(chk_row, 7, 0, 1, 4)
        return box

    def _build_feature_group(self):
        box = QGroupBox("③ 特征识别")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(7)
        grid.setColumnStretch(1, 1)

        # ---- 边缘检测 ----
        self.chk_edge = QCheckBox("边缘检测")
        self.chk_edge.setChecked(self.DEFAULT["edge_on"])
        grid.addWidget(self.chk_edge, 0, 0, 1, 2)

        self.cb_edge_mode = QComboBox()
        for text, _ in self.EDGE_MODES:
            self.cb_edge_mode.addItem(text)
        self.cb_edge_mode.setCurrentIndex(self.DEFAULT["edge_mode"])
        grid.addWidget(QLabel("模式"), 1, 0)
        grid.addWidget(self.cb_edge_mode, 1, 1, 1, 2)

        self.sp_canny_low = QSpinBox()
        self.sp_canny_low.setRange(0, 255)
        self.sp_canny_low.setValue(self.DEFAULT["canny_low"])
        self.sp_canny_high = QSpinBox()
        self.sp_canny_high.setRange(1, 255)
        self.sp_canny_high.setValue(self.DEFAULT["canny_high"])
        self.lbl_canny = QLabel("Canny 低 / 高")
        self.lbl_canny.setObjectName("hint")
        grid.addWidget(self.lbl_canny, 2, 0)
        canny_row = QHBoxLayout()
        canny_row.addWidget(self.sp_canny_low)
        canny_row.addWidget(self.sp_canny_high)
        grid.addLayout(canny_row, 2, 1, 1, 2)

        self.sp_edge_ratio = QSpinBox()
        self.sp_edge_ratio.setRange(1, 30)
        self.sp_edge_ratio.setSuffix(" %")
        self.sp_edge_ratio.setValue(self.DEFAULT["edge_ratio"])
        self.sp_edge_ratio.setToolTip("按梯度分位数取边缘，值越大边缘越多")
        grid.addWidget(QLabel("边缘占比"), 3, 0)
        grid.addWidget(self.sp_edge_ratio, 3, 1, 1, 2)

        self.cb_edge_style = QComboBox()
        for text, _ in self.EDGE_STYLES:
            self.cb_edge_style.addItem(text)
        self.cb_edge_style.setCurrentIndex(self.DEFAULT["edge_style"])
        grid.addWidget(QLabel("边缘样式"), 4, 0)
        grid.addWidget(self.cb_edge_style, 4, 1, 1, 2)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color:#d6dbe4;")
        grid.addWidget(sep, 5, 0, 1, 3)

        # ---- 零点 / 极点 / 分支点 ----
        self.chk_markers = QCheckBox("点位标记")
        self.chk_markers.setChecked(self.DEFAULT["markers"])
        self.chk_markers.setToolTip("自动识别并标注零点、极点、分支点")
        grid.addWidget(self.chk_markers, 6, 0, 1, 2)

        self.chk_zero = QCheckBox("零点")
        self.chk_zero.setChecked(self.DEFAULT["marker_zero"])
        self.chk_zero.setStyleSheet("color:#e11d48;")
        self.chk_pole = QCheckBox("极点")
        self.chk_pole.setChecked(self.DEFAULT["marker_pole"])
        self.chk_branch = QCheckBox("分支点")
        self.chk_branch.setChecked(self.DEFAULT["marker_branch"])
        self.chk_branch.setStyleSheet("color:#2563eb;")
        mark_row = QHBoxLayout()
        for w in (self.chk_zero, self.chk_pole, self.chk_branch):
            mark_row.addWidget(w)
        mark_row.addStretch()
        grid.addLayout(mark_row, 7, 0, 1, 3)

        hint = QLabel("判定依据：|f| 随 |z−z₀| 变化的幂律指数 m——正/负整数为零点/极点阶数，"
                      "分数为分支点绕数，发散而 m≈0 为对数型")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        grid.addWidget(hint, 8, 0, 1, 3)
        return box

    def _build_action_group(self):
        box = QGroupBox("④ 操作")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(7)

        self.btn_generate = QPushButton("一键生成图像")
        self.btn_generate.setObjectName("primary")
        self.btn_generate.setMinimumHeight(34)

        self.btn_reset = QPushButton("重置画布")
        self.btn_save = QPushButton("保存图像")

        grid.addWidget(self.btn_generate, 0, 0, 1, 2)
        grid.addWidget(self.btn_reset, 1, 0)
        grid.addWidget(self.btn_save, 1, 1)
        return box

    def _build_output_group(self):
        box = QGroupBox("⑤ 结果输出")
        lay = QVBoxLayout(box)
        self.txt_output = QPlainTextEdit()
        self.txt_output.setReadOnly(True)
        self.txt_output.setMinimumHeight(160)
        self.txt_output.setFont(QFont("Consolas", 9))
        self.txt_output.setPlainText("等待生成……")
        lay.addWidget(self.txt_output)
        return box

    @staticmethod
    def _mk_dspin(low, high, step, value, decimals=2):
        sp = QDoubleSpinBox()
        sp.setRange(low, high)
        sp.setSingleStep(step)
        sp.setDecimals(decimals)
        sp.setValue(value)
        sp.setKeyboardTracking(False)   # 输入过程中不逐字符触发，避免连续重算
        return sp

    # ---------------------------------------------------------------- 信号连接
    def _connect_signals(self):
        self.input_expr.returnPressed.connect(lambda: self.render(preview=False))
        self.input_expr.textEdited.connect(self._schedule_preview)
        self.cb_preset.currentIndexChanged.connect(self._load_preset)

        for sp in (self.sp_xmin, self.sp_xmax, self.sp_ymin, self.sp_ymax,
                   self.sp_sat, self.sp_hue):
            sp.valueChanged.connect(self._schedule_preview)
        self.sp_res.valueChanged.connect(self._on_res_spin)
        self.sld_res.valueChanged.connect(self._on_res_slider)
        self.ed_contours.editingFinished.connect(self._schedule_preview)

        self.cb_scheme.currentIndexChanged.connect(self._on_scheme_changed)

        # 纯显示 / 叠加层开关：走缓存重绘，不重算场
        self.chk_grid.toggled.connect(lambda *_: self._recompose())
        self.chk_aspect.toggled.connect(lambda *_: self._recompose())

        self.chk_edge.toggled.connect(self._on_edge_toggled)
        self.cb_edge_mode.currentIndexChanged.connect(self._on_edge_mode_changed)
        self.cb_edge_style.currentIndexChanged.connect(lambda *_: self._recompose())
        for sp in (self.sp_canny_low, self.sp_canny_high, self.sp_edge_ratio):
            sp.valueChanged.connect(lambda *_: self._recompose())

        for chk in (self.chk_markers, self.chk_zero, self.chk_pole, self.chk_branch):
            chk.toggled.connect(lambda *_: self._recompose())

        self.chk_preview.toggled.connect(self._on_preview_toggled)

        self.btn_generate.clicked.connect(lambda: self.render(preview=False))
        self.btn_reset.clicked.connect(self._reset_all)
        self.btn_save.clicked.connect(self._save_image)

    # ---------------------------------------------------------------- 槽函数
    def _schedule_preview(self, *_):
        if self._suppress:
            return
        if self.chk_preview.isChecked():
            self._preview_timer.start(self.PREVIEW_DELAY_MS)
            self.statusBar().showMessage("参数已改变，正在预览……")
        else:
            self.statusBar().showMessage("参数已修改，点击「一键生成图像」更新")

    def _on_res_spin(self, value):
        if self._suppress:
            return
        self.sld_res.blockSignals(True)
        self.sld_res.setValue(int(value))
        self.sld_res.blockSignals(False)
        self._schedule_preview()

    def _on_res_slider(self, value):
        if self._suppress:
            return
        self.sp_res.blockSignals(True)
        self.sp_res.setValue(int(value))
        self.sp_res.blockSignals(False)
        self._schedule_preview()

    def _on_scheme_changed(self, index):
        if self._suppress:
            return
        self._suppress = True
        try:
            self.sp_sat.setValue(self.SCHEMES[index][2])   # 换方案时恢复建议饱和度
        finally:
            self._suppress = False
        self._schedule_preview()

    def _on_preview_toggled(self, checked):
        if checked:
            self._schedule_preview()
        else:
            self.statusBar().showMessage("已关闭实时预览，参数改变后请手动生成")

    def _load_preset(self, index):
        if self._suppress or index < 0:
            return
        expr = self.cb_preset.itemData(index)
        if not expr:
            return
        self._suppress = True
        try:
            self.input_expr.setText(expr)
        finally:
            self._suppress = False
        self._schedule_preview()

    def _edge_mode(self):
        return self.EDGE_MODES[self.cb_edge_mode.currentIndex()][1]

    def _edge_style(self):
        return self.EDGE_STYLES[self.cb_edge_style.currentIndex()][1]

    def _sync_edge_widgets(self):
        """按"边缘开关 + 模式"启用/禁用参数控件，避免用户改了不生效的控件。"""
        on = self.chk_edge.isChecked()
        is_canny = self._edge_mode() == "canny"
        for w in (self.cb_edge_mode, self.cb_edge_style):
            w.setEnabled(on)
        for w in (self.sp_canny_low, self.sp_canny_high, self.lbl_canny):
            w.setEnabled(on and is_canny)
        self.sp_edge_ratio.setEnabled(on and not is_canny)

    def _on_edge_toggled(self, *_):
        self._sync_edge_widgets()
        self._recompose()

    def _on_edge_mode_changed(self, *_):
        self._sync_edge_widgets()
        self._recompose()

    def _set_value(self, widget, value):
        widget.blockSignals(True)
        try:
            if isinstance(widget, QLineEdit):
                widget.setText(str(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                widget.setCurrentIndex(int(value))
            elif isinstance(widget, (QSpinBox, QSlider)):
                widget.setValue(int(value))
            else:
                widget.setValue(float(value))
        finally:
            widget.blockSignals(False)

    def _reset_all(self):
        """重置画布：恢复全部默认参数，然后按默认参数重绘。"""
        self._preview_timer.stop()
        self._suppress = True
        try:
            d = self.DEFAULT
            self._set_value(self.input_expr, d["expr"])
            self._set_value(self.cb_preset, 0)
            self._set_value(self.sp_xmin, d["xmin"])
            self._set_value(self.sp_xmax, d["xmax"])
            self._set_value(self.sp_ymin, d["ymin"])
            self._set_value(self.sp_ymax, d["ymax"])
            self._set_value(self.sp_res, d["res"])
            self._set_value(self.sld_res, d["res"])
            self._set_value(self.cb_scheme, d["scheme_index"])
            self._set_value(self.sp_sat, d["saturation"])
            self._set_value(self.sp_hue, d["hue"])
            self._set_value(self.ed_contours, d["contours"])
            self._set_value(self.chk_grid, d["grid"])
            self._set_value(self.chk_aspect, d["lock_aspect"])
            self._set_value(self.chk_preview, d["auto_preview"])
            self._set_value(self.chk_edge, d["edge_on"])
            self._set_value(self.cb_edge_mode, d["edge_mode"])
            self._set_value(self.sp_canny_low, d["canny_low"])
            self._set_value(self.sp_canny_high, d["canny_high"])
            self._set_value(self.sp_edge_ratio, d["edge_ratio"])
            self._set_value(self.cb_edge_style, d["edge_style"])
            self._set_value(self.chk_markers, d["markers"])
            self._set_value(self.chk_zero, d["marker_zero"])
            self._set_value(self.chk_pole, d["marker_pole"])
            self._set_value(self.chk_branch, d["marker_branch"])
        finally:
            self._suppress = False

        self._sync_edge_widgets()
        self._cache = None
        self.readout.setText("光标：把鼠标移到画布上，可实时读取 z 与 f(z)")
        self.txt_output.setPlainText("画布已重置，按默认参数重新生成……")
        self.render(preview=False)
        self.statusBar().showMessage("已重置为默认设置")

    def _save_image(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "保存图像", "域着色.png",
            "PNG 图片 (*.png);;JPEG 图片 (*.jpg);;PDF 文件 (*.pdf)")
        if not path:
            return
        try:
            self.figure.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
            self.statusBar().showMessage("图像已保存：" + path)
        except Exception as exc:
            self._show_error(exc)

    def _on_motion(self, event):
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        z = complex(event.xdata, event.ydata)
        text = "光标：z = %.3f %+.3fi" % (z.real, z.imag)
        if self._current_f is not None:
            try:
                w = complex(self._current_f(np.array([z]))[0])
                text += "    f(z) = %.4f %+.4fi" % (w.real, w.imag)
            except Exception:
                pass
        self.readout.setText(text)

    # ---------------------------------------------------------------- 渲染主流程
    def render(self, preview=False):
        if self._rendering:
            return
        self._preview_timer.stop()
        self._rendering = True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            expr = self.input_expr.text().strip() or "z"
            xr = (self.sp_xmin.value(), self.sp_xmax.value())
            yr = (self.sp_ymin.value(), self.sp_ymax.value())
            if xr[0] >= xr[1] or yr[0] >= yr[1]:
                raise ValueError("视窗范围不合法：最小值必须小于最大值")

            res = self.sp_res.value()
            if preview:
                res = max(160, min(res, self.PREVIEW_MAX_RES))

            scheme_text, scheme, _ = self.SCHEMES[self.cb_scheme.currentIndex()]
            contours = _parse_float_list(self.ed_contours.text(), (0.5, 1.0, 2.0, 4.0))

            f = FunctionSpec(expr)
            t0 = time.perf_counter()
            field = compute_field(f, xr, yr, res)
            base_rgb = colorize(field, scheme, self.sp_sat.value(), self.sp_hue.value(), contours)
            dt_core = (time.perf_counter() - t0) * 1000.0

            self._current_f = f
            self._cache = {
                "field": field, "base_rgb": base_rgb, "rgb": base_rgb,
                "edges": None, "features": {"zero": [], "pole": [], "branch": []},
                "expr": expr, "scheme_text": scheme_text, "preview": preview,
                "xr": xr, "yr": yr, "res": res, "dt_core": dt_core, "dt": dt_core,
            }
            self._compose()
        except Exception as exc:
            self._show_error(exc)
        finally:
            QApplication.restoreOverrideCursor()
            self._rendering = False

    def _recompose(self):
        """显示类开关（网格 / 边缘 / 标记 / 比例）：用缓存重算叠加层，不重新采样场。"""
        if self._suppress:
            return
        if not self._cache:
            self._schedule_preview()
            return
        try:
            self._compose()
            self.statusBar().showMessage("显示设置已更新（边缘 / 标记 / 网格 / 比例）")
        except Exception as exc:
            self._show_error(exc)

    def _compose(self):
        """由 field 生成最终显示图：配色 → 边缘叠加 → 特征识别 → 绘制 + 报表。"""
        cache = self._cache
        field = cache["field"]
        t0 = time.perf_counter()

        rgb = cache["base_rgb"]
        edges = None
        if self.chk_edge.isChecked():
            edges = detect_edges(field, cache["base_rgb"],
                                 mode=self._edge_mode(),
                                 canny_low=self.sp_canny_low.value(),
                                 canny_high=self.sp_canny_high.value(),
                                 ratio=self.sp_edge_ratio.value())
            rgb = apply_edge_style(rgb, edges, style=self._edge_style())

        feats = {"zero": [], "pole": [], "branch": []}
        if self.chk_markers.isChecked():
            detected = detect_features(field)
            for kind, chk in (("zero", self.chk_zero),
                              ("pole", self.chk_pole),
                              ("branch", self.chk_branch)):
                if chk.isChecked():
                    feats[kind] = detected[kind]

        cache["rgb"] = rgb
        cache["edges"] = edges
        cache["features"] = feats
        cache["dt"] = cache["dt_core"] + (time.perf_counter() - t0) * 1000.0

        self._draw(cache)
        self._write_report(cache)
        self.statusBar().showMessage(
            "%s · %d×%d · %.0f ms" % ("预览" if cache["preview"] else "生成完成",
                                      cache["res"], cache["res"], cache["dt"]))

    def _draw(self, cache):
        field = cache["field"]
        rgb = cache["rgb"]
        ax = self.ax
        ax.clear()
        extent = (field["x"][0], field["x"][-1], field["y"][0], field["y"][-1])
        ax.imshow(rgb, extent=extent, origin="lower",
                  aspect="equal" if self.chk_aspect.isChecked() else "auto",
                  interpolation="bilinear", zorder=2)
        ax.set_xlabel("实部 Re(z)", fontsize=10)
        ax.set_ylabel("虚部 Im(z)", fontsize=10)
        title = "f(z) = %s" % cache["expr"]
        if cache["preview"]:
            title += "     （预览 %d×%d）" % (rgb.shape[0], rgb.shape[1])
        ax.set_title(title, fontsize=11)

        # 注意：ax.grid(False, color=...) 会被 matplotlib 判为"给了线属性即视为开启"，
        # 必须分两支写，否则网格开关形同虚设
        if self.chk_grid.isChecked():
            ax.grid(True, color="white", alpha=0.28, linewidth=0.6,
                    linestyle="--", zorder=3)
        else:
            ax.grid(False)

        handles = []
        if self.chk_markers.isChecked():
            for kind in ("zero", "pole", "branch"):
                pts = cache["features"].get(kind) or []
                if not pts:
                    continue
                label, color, marker = FEATURE_STYLE[kind]
                xs = [p["z"].real for p in pts]
                ys = [p["z"].imag for p in pts]
                ln, = ax.plot(xs, ys, linestyle="none", marker=marker,
                              markersize=9 if kind != "branch" else 10,
                              markerfacecolor=color, markeredgecolor="#111111",
                              markeredgewidth=1.1, zorder=5, label=label)
                handles.append(ln)
        if handles:
            ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.75)

        self.canvas.draw_idle()

    def _write_report(self, cache):
        field = cache["field"]
        xr, yr, res, dt = cache["xr"], cache["yr"], cache["res"], cache["dt"]
        feats = cache["features"]
        markers_on = self.chk_markers.isChecked()

        mod = field["mod"]
        finite = mod[np.isfinite(mod)]
        vmin = float(finite.min()) if finite.size else float("nan")
        vmax = float(finite.max()) if finite.size else float("nan")

        lines = []
        lines.append("[%s]  f(z) = %s" % ("预览" if cache["preview"] else "生成完成", cache["expr"]))
        lines.append("-" * 48)
        lines.append("网格分辨率 : %d × %d        耗时 : %.0f ms" % (res, res, dt))
        lines.append("Re 视窗    : [%.3f, %.3f]     Im 视窗 : [%.3f, %.3f]"
                     % (xr[0], xr[1], yr[0], yr[1]))
        lines.append("配色方案   : %s（饱和度 %.2f）" % (cache["scheme_text"], self.sp_sat.value()))
        lines.append("|f(z)| 范围: %.3e ~ %.3e" % (vmin, vmax))

        # ---- 边缘检测 ----
        if self.chk_edge.isChecked():
            edges = cache["edges"]
            n_edge = int(edges.sum()) if edges is not None else 0
            total = edges.size if edges is not None else 1
            mode_text = self.cb_edge_mode.currentText()
            if self._edge_mode() == "canny" and not _HAS_CV2:
                mode_text += "（无 opencv，用 numpy 复刻）"
            lines.append("边缘检测   : %s · %s" % (mode_text, self.cb_edge_style.currentText()))
            lines.append("边缘像素   : %d（%.2f%%）" % (n_edge, 100.0 * n_edge / max(total, 1)))
        else:
            lines.append("边缘检测   : 未开启")

        # ---- 特征识别 ----
        if markers_on:
            n = {k: len(feats.get(k, [])) for k in ("zero", "pole", "branch")}
            lines.append("特征识别   : 零点 %d · 极点 %d · 分支点 %d"
                         % (n["zero"], n["pole"], n["branch"]))
            lines.append("零点       : %s" % self._fmt_features(feats["zero"], "zero"))
            lines.append("极点       : %s" % self._fmt_features(feats["pole"], "pole"))
            lines.append("分支点     : %s" % self._fmt_features(feats["branch"], "branch"))
            lines.append("标记       : 红圆=零点  白方=极点  蓝三角=分支点")
            if cache["preview"]:
                lines.append("提示       : 预览分辨率下特征为近似定位，生成全分辨率更准")
        else:
            lines.append("特征识别   : 未开启（勾选「点位标记」后可标注）")

        self.txt_output.setPlainText("\n".join(lines))

    @staticmethod
    def _fmt_features(items, kind, limit=2):
        if not items:
            return "无"
        shown = []
        for it in items[:limit]:
            z = it["z"]
            order = it.get("order", 0.0)
            if kind == "branch":
                tag = "绕数 %.2f" % order
                for val, txt in ((0.25, "1/4"), (1.0 / 3.0, "1/3"), (0.5, "1/2"),
                                 (2.0 / 3.0, "2/3"), (0.75, "3/4")):
                    if abs(abs(order) - val) <= 0.03:
                        tag = "绕数 %s%s" % ("-" if order < 0 else "", txt)
                        break
            else:
                tag = "%d 阶" % int(round(order)) if order else "阶数待定"
            shown.append("(%+.3f%+.3fi)[%s]" % (z.real, z.imag, tag))
        if len(items) > limit:
            shown.append("…共 %d 处" % len(items))
        return "  ".join(shown)

    def _show_error(self, exc):
        """异常隔离：画布上给提示，结果区给完整回溯，绝不让按钮看起来"点了没反应"。"""
        msg = "%s: %s" % (type(exc).__name__, exc)
        try:
            self.ax.clear()
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.ax.text(0.5, 0.56, "生成失败", ha="center", va="center",
                         fontsize=15, color="#b91c1c", transform=self.ax.transAxes)
            self.ax.text(0.5, 0.42, msg, ha="center", va="center", wrap=True,
                         fontsize=10, color="#374151", transform=self.ax.transAxes)
            self.canvas.draw_idle()
        except Exception:
            pass
        detail = traceback.format_exc(limit=4)
        self.txt_output.setPlainText("[错误] 表达式或参数有误\n\n%s\n\n%s" % (msg, detail))
        self.statusBar().showMessage("生成失败：" + msg)

    # ---------------------------------------------------------------- 尺寸适配
    def _fit_to_screen(self):
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1340, 840)
            return
        geo = screen.availableGeometry()
        w = int(min(1480, max(1060, geo.width() * 0.86)))
        h = int(min(940, max(660, geo.height() * 0.86)))
        self.resize(w, h)
        self.move(geo.center().x() - w // 2, geo.center().y() - h // 2)


# =====================================================================
# 七、程序入口
# =====================================================================
def main():
    # 高分屏适配必须在 QApplication 实例化之前设置，否则缩放会错位 / 模糊
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    try:
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    except AttributeError:
        pass

    app = QApplication(sys.argv)
    app.setStyle("Fusion")                      # 统一控件观感，避免原生样式下尺寸错位
    app.setFont(QFont("Microsoft YaHei UI", 9))

    window = DomainColoringWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
