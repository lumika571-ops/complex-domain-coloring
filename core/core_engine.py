# -*- coding: utf-8 -*-
"""
复变函数域着色核心引擎
======================

本模块实现域着色（domain coloring）流程中最基础的三块能力：

1. :func:`create_complex_grid`      —— 生成复平面上的均匀采样网格；
2. :func:`parse_expression`         —— 把用户输入的字符串表达式安全地转换成
                                       NumPy 可向量化调用的函数；
3. :func:`calculate_adaptive_range` —— 依据模长分位数计算明度映射范围，
                                       防止图像过曝或全黑。

直接运行本文件（``python core_engine.py``）会执行内置自检。
"""

import re
from typing import Callable, Tuple, Union

import numpy as np
import sympy

__all__ = [
    "ExpressionParseError",
    "create_complex_grid",
    "parse_expression",
    "calculate_adaptive_range",
]


# ---------------------------------------------------------------------------
# 表达式解析相关常量
# ---------------------------------------------------------------------------

# 表达式长度上限：防止超长字符串拖慢解析
_MAX_EXPRESSION_LENGTH = 500

# 允许出现的字符：数字、字母、四则运算、乘方、括号、逗号、空白。
# 采用白名单可以挡掉引号、分号、方括号、下划线等可能引发代码注入的字符。
_ALLOWED_CHAR_PATTERN = re.compile(r"[0-9A-Za-z+\-*/().,^\s]")

# 允许在表达式中调用的函数（以小写类名比对）。
_ALLOWED_FUNCTIONS = frozenset({
    "sin", "cos", "tan", "cot", "sec", "csc",
    "asin", "acos", "atan", "acot",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "exp", "log", "sqrt", "cbrt",
    "abs", "sign", "conjugate", "arg", "re", "im",
})

_FUNCTION_HINT = "可用的函数包括 sin、cos、tan、exp、log、sqrt、abs、conj、re、im 等"


class ExpressionParseError(ValueError):
    """表达式解析失败时使用的内部异常，消息均为通俗中文。"""


# ---------------------------------------------------------------------------
# 1. 复数网格
# ---------------------------------------------------------------------------

def create_complex_grid(xmin, xmax, ymin, ymax, resolution=800):
    """
    生成复平面上的均匀采样网格。

    参数
    ----
    xmin, xmax : 实轴（x 方向）的取值下限与上限
    ymin, ymax : 虚轴（y 方向）的取值下限与上限
    resolution : 每个方向上的采样点数，默认 800

    返回
    ----
    numpy.ndarray
        形状为 ``(resolution, resolution)`` 的复数矩阵 ``Z = X + 1j * Y``。
    """
    # 先转成浮点数，避免用户传入字符串等类型时在后续计算中崩溃
    try:
        xmin, xmax = float(xmin), float(xmax)
        ymin, ymax = float(ymin), float(ymax)
    except (TypeError, ValueError):
        raise ValueError("坐标范围必须是实数。") from None

    try:
        resolution = int(resolution)
    except (TypeError, ValueError):
        raise ValueError("分辨率 resolution 必须是正整数。") from None

    if resolution <= 0:
        raise ValueError("分辨率 resolution 必须是正整数。")
    if not all(np.isfinite(v) for v in (xmin, xmax, ymin, ymax)):
        raise ValueError("坐标范围必须是有限实数，不能是 inf 或 nan。")
    if xmin == xmax or ymin == ymax:
        raise ValueError("x、y 的取值范围不能是零长度，请保证 xmin < xmax 且 ymin < ymax。")

    # 在实轴和虚轴上分别均匀取点
    x_values = np.linspace(xmin, xmax, resolution)
    y_values = np.linspace(ymin, ymax, resolution)

    # indexing="xy"：X 沿列方向变化，Y 沿行方向变化，
    # 得到与常见图像坐标系一致的 (resolution, resolution) 网格
    x_grid, y_grid = np.meshgrid(x_values, y_values, indexing="xy")

    # 组合成复数矩阵 Z = X + iY
    return x_grid + 1j * y_grid


# ---------------------------------------------------------------------------
# 2. 表达式解析
# ---------------------------------------------------------------------------

def _make_numpy_evaluator(raw_func, expression, source, uses_z):
    """
    把 SymPy 的 lambdify 结果包装成统一的 NumPy 向量化函数。

    包装层负责：
    - 把输入统一转换为 complex128 数组；
    - 关闭除零 / 溢出等运行期警告（这些位置的 inf、nan 交给后续步骤过滤）；
    - 当表达式与 z 无关时，把常数结果广播成与输入相同的形状。
    """

    def evaluate(z_values):
        z_array = np.asarray(z_values, dtype=np.complex128)

        try:
            # 关闭警告：1/z 在 z=0 附近会产生 inf / nan，这是预期行为
            with np.errstate(divide="ignore", invalid="ignore",
                             over="ignore", under="ignore"):
                try:
                    result = raw_func(z_array)
                except TypeError:
                    # 常量表达式（例如 "1"）生成的函数可能不需要参数
                    if uses_z:
                        raise
                    result = raw_func()
        except Exception:
            raise ValueError(
                f"表达式 “{source}” 在计算时出错，请确认该写法适用于复数运算。"
            ) from None

        result = np.asarray(result)

        # 常数表达式只会得到标量，这里广播到网格形状，保证“返回同形状数组”
        if result.shape != z_array.shape:
            result = np.array(np.broadcast_to(result, z_array.shape), copy=True)

        return result

    evaluate.__doc__ = f"由表达式 “{source}” 生成的 NumPy 向量化函数。"
    evaluate.source = source            # 便于上层展示 / 调试
    evaluate.expression = expression    # 保存 SymPy 原始表达式
    return evaluate


def _build_evaluator(expr_str):
    """实际的解析流程；失败时抛出 :class:`ExpressionParseError`。"""
    if not isinstance(expr_str, str):
        raise ExpressionParseError("表达式必须是字符串，例如 “z**2 + 1/z”。")

    text = expr_str.strip()
    if not text:
        raise ExpressionParseError(
            "表达式不能为空，请输入例如 “z**2 + 1/z” 这样的复变函数。"
        )
    if len(text) > _MAX_EXPRESSION_LENGTH:
        raise ExpressionParseError(
            f"表达式太长了（超过 {_MAX_EXPRESSION_LENGTH} 个字符），请化简后再试。"
        )

    # 复数不支持整除（// 会被 SymPy 解释成 floor 运算），提前给出明确提示
    if "//" in text:
        raise ExpressionParseError(
            "不支持整除运算符 “//”（它不适用于复数），请改用普通除法 “/”。"
        )

    # 字符白名单检查：非法字符直接给出友好的中文提示
    bad_chars = sorted({ch for ch in text if not _ALLOWED_CHAR_PATTERN.fullmatch(ch)})
    if bad_chars:
        shown = "、".join(repr(ch) for ch in bad_chars)
        raise ExpressionParseError(
            f"表达式中含有不支持的字符：{shown}。"
            "只允许数字、字母、+ - * / ^ ( ) . , 和空格。"
        )

    # 变量 z 与常用常数、别名
    z = sympy.Symbol("z")
    local_dict = {
        "z": z,
        "pi": sympy.pi,
        "E": sympy.E,
        "e": sympy.E,
        "I": sympy.I,
        "i": sympy.I,
        "conj": sympy.conjugate,
    }

    try:
        expression = sympy.sympify(text, locals=local_dict)
    except Exception:
        raise ExpressionParseError(
            "表达式语法有误，无法解析。请检查运算符和括号是否配对，"
            "正确写法例如 “z**2 + 1/z”。"
        ) from None

    # 只接受数学表达式（排除 True、列表、元组等非数值结果）
    if not isinstance(expression, sympy.Expr):
        raise ExpressionParseError(
            "没能得到有效的数学表达式，请输入例如 “z**2 + 1/z” 这样的函数。"
        )

    # 变量白名单：只允许 z，其余未知变量友好提示
    unknown_symbols = sorted(str(s) for s in expression.free_symbols if s != z)
    if unknown_symbols:
        names = "、".join(f"“{name}”" for name in unknown_symbols)
        raise ExpressionParseError(
            f"表达式中出现了未知变量 {names}，目前只支持变量 z"
            "（常数可用 pi、E、I）。"
        )

    # 函数白名单：防止用户调用未定义或不支持的函数
    for applied in expression.atoms(sympy.Function):
        func_name = getattr(applied.func, "__name__", str(applied.func)).lower()
        if func_name not in _ALLOWED_FUNCTIONS:
            raise ExpressionParseError(
                f"不支持函数 “{func_name}”。{_FUNCTION_HINT}。"
            )

    # 转换为 NumPy 可调用的函数（SymPy 会自动处理 Abs -> numpy.absolute 等映射）
    try:
        raw_func = sympy.lambdify(z, expression, modules=["numpy"])
    except Exception:
        raise ExpressionParseError(
            "该表达式无法转换为 NumPy 数值函数，请换一种写法试试。"
        ) from None

    uses_z = z in expression.free_symbols
    return _make_numpy_evaluator(raw_func, expression, text, uses_z)


def parse_expression(expr_str):
    """
    解析用户输入的复变函数表达式字符串。

    参数
    ----
    expr_str : str
        例如 ``"z**2"``、``"1/z"``、``"z**2 + 1/z"``。
        乘方推荐写作 ``**``（也兼容 ``^``）。

    返回
    ----
    callable 或 str
        * 解析成功：返回一个接收 NumPy 复数数组、返回同形状数组的函数；
        * 解析失败：返回一段通俗的中文报错信息（不会抛出异常）。
        调用方可用 ``callable(result)`` 判断是否解析成功。

    示例
    ----
    >>> f = parse_expression("z**2 + 1/z")
    >>> Z = create_complex_grid(-2, 2, -2, 2, 100)
    >>> f(Z).shape
    (100, 100)
    """
    try:
        return _build_evaluator(expr_str)
    except ExpressionParseError as exc:
        return str(exc)
    except Exception:
        # 兜底：任何意外都不让程序崩溃，只返回中文提示
        return "解析表达式时发生了意外错误，请检查输入后重试。"


# ---------------------------------------------------------------------------
# 3. 自适应明度范围
# ---------------------------------------------------------------------------

def calculate_adaptive_range(f_z):
    """
    根据 |f(z)| 的分位数计算明度映射范围 ``(vmin, vmax)``。

    处理步骤
    --------
    1. 提取模长 ``|f_z|``；
    2. 剔除 ``inf`` 与 ``nan``（例如 1/z 在 z=0 处的结果）；
    3. 取 1% 与 99% 分位数作为下界、上界，
       避免个别极端值把整幅图压成全黑或过曝。

    参数
    ----
    f_z : numpy.ndarray
        复数矩阵（任意形状）。

    返回
    ----
    tuple[float, float]
        ``(vmin, vmax)``；若没有任何有限值，则返回 ``(0.0, 1.0)``。
    """
    # 1. 取模长
    magnitudes = np.abs(np.asarray(f_z))

    # 2. 过滤掉 inf / nan，只保留有限值
    finite_values = magnitudes[np.isfinite(magnitudes)]

    if finite_values.size == 0:
        # 全是 inf / nan（或输入为空）时，给一个安全的默认范围
        return (0.0, 1.0)

    # 3. 用 1% ~ 99% 分位数作为明度上下界
    vmin, vmax = np.percentile(finite_values, [1.0, 99.0])
    vmin, vmax = float(vmin), float(vmax)

    if vmax <= vmin:
        # 例如常数函数：分位数完全重合，人为给一个最小跨度，避免后续映射除零
        vmax = vmin + 1.0

    return (vmin, vmax)


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 64)
    print("复变函数域着色核心引擎 - 自检")
    print("=" * 64)

    # 1) 生成 800x800 的复数网格
    Z = create_complex_grid(-2, 2, -2, 2, resolution=800)
    print("\n[1] create_complex_grid(-2, 2, -2, 2, resolution=800)")
    print(f"    网格形状 : {Z.shape}")
    print(f"    数据类型 : {Z.dtype}")
    print(f"    网格一角 : Z[0, 0] = {Z[0, 0]:.4g}，Z[-1, -1] = {Z[-1, -1]:.4g}")

    # 2) 与 3) 分别测试 z**2 和 1/z
    for index, source in ((2, "z**2"), (3, "1/z")):
        print(f"\n[{index}] 表达式: {source}")
        func = parse_expression(source)
        if not callable(func):
            print(f"    [解析失败] {func}")
            continue

        f_z = func(Z)
        vmin, vmax = calculate_adaptive_range(f_z)

        magnitudes = np.abs(f_z)
        finite_magnitudes = magnitudes[np.isfinite(magnitudes)]
        if finite_magnitudes.size:
            raw_min = finite_magnitudes.min()
            raw_max = finite_magnitudes.max()
            print(f"    f(Z) 形状 : {f_z.shape}")
            print(f"    |f(Z)| 原始范围 : [{raw_min:.6g}, {raw_max:.6g}]")
        print(f"    自适应明度范围 (1%~99% 分位数): vmin={vmin:.6g}, vmax={vmax:.6g}")

    # 4) 非法输入：确认输出的是通俗中文提示而不是英文 traceback
    print("\n[4] 非法输入测试")
    bad_inputs = ["z***abc", "z + ", "z + x", "z + $"]
    for bad in bad_inputs:
        result = parse_expression(bad)
        if callable(result):
            print(f"    {bad!r} -> [警告] 该非法表达式没有被拦截！")
        else:
            print(f"    {bad!r} -> {result}")

    print("\n自检结束。")
