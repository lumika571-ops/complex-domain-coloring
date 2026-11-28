import sys
import numpy as np
import matplotlib.pyplot as plt
from colorsys import hls_to_rgb
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QLineEdit, QComboBox,
                             QPushButton)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

# ==================== 1. 核心配置：解决中文和负号显示问题 ====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False
# ======================================================================

# ==================== 2. 工具函数（原代码保持不变） ====================
def hls_to_rgb_vec(H, L, S):
    shape = H.shape
    H_flat = H.flatten()
    L_flat = L.flatten()
    S_flat = S.flatten()
    rgb_list = [hls_to_rgb(h, l, s) for h, l, s in zip(H_flat, L_flat, S_flat)]
    rgb_array = np.array(rgb_list)
    return rgb_array.reshape(*shape, 3)


def domain_coloring(f, x_range, y_range, res=400, scheme='A', **kwargs):
    x = np.linspace(x_range[0], x_range[1], res)
    y = np.linspace(y_range[0], y_range[1], res)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y
    W = f(Z)
    arg = np.angle(W)
    mod = np.abs(W)
    mod = np.nan_to_num(mod, nan=0.0, posinf=1e10)

    if scheme == 'A':
        H = (arg / (2 * np.pi) + 0.5 + kwargs.get('hue_offset', 0.0)) % 1.0
        S = np.full_like(H, kwargs.get('saturation', 0.3))
        L = 0.4 + 0.6 * (2 / np.pi) * np.arctan(mod)
        L = np.clip(L, 0, 1)

    elif scheme == 'B':
        segments = 6
        seg_edges = np.linspace(-np.pi, np.pi, segments + 1)
        mid_angles = (seg_edges[:-1] + seg_edges[1:]) / 2
        H_vals = (mid_angles / (2 * np.pi) + 0.5) % 1.0
        indices = np.digitize(arg, seg_edges[1:-1])
        H = np.take(H_vals, indices)
        S = np.full_like(H, kwargs.get('saturation', 1.0))
        L = 0.3 + 0.7 * (mod / (1 + mod))
        L = np.clip(L, 0, 1)

        angle_thresh = kwargs.get('angle_thresh', 5 * np.pi / 180)
        angle_edges = np.linspace(-np.pi, np.pi, 13)
        angle_mask = np.zeros_like(arg, dtype=bool)
        for edge in angle_edges:
            angle_mask |= (np.abs(arg - edge) < angle_thresh)
        mod_thresh = kwargs.get('mod_thresh', 0.05)
        mod_vals = kwargs.get('mod_contours', [0.5, 1, 2, 4])
        mod_mask = np.zeros_like(mod, dtype=bool)
        for mv in mod_vals:
            mod_mask |= (np.abs(mod - mv) < mod_thresh)
        contour_mask = angle_mask | mod_mask
        L[contour_mask] = 0.0
        S[contour_mask] = 0.0

    elif scheme == 'C':
        H = np.where(arg >= 0, 30 / 360, 210 / 360)
        S = np.full_like(H, kwargs.get('saturation', 0.9))
        L = 0.2 + 0.8 * (2 / np.pi) * np.arctan(mod)
        L = np.clip(L, 0, 1)
        texture_strength = kwargs.get('texture_strength', 0.05)
        noise = np.random.normal(0, texture_strength, size=L.shape)
        L = L + noise
        L = np.clip(L, 0, 1)
    else:
        raise ValueError("未知配色方案，请选择 'A', 'B' 或 'C'")

    rgb = hls_to_rgb_vec(H, L, S)
    return rgb, (x[0], x[-1], y[0], y[-1])


# ==================== 3. PyQt5 主窗口 ====================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("复变函数域着色 · 自定义表达式")
        self.setGeometry(100, 100, 900, 700)

        # 中央部件和主布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)

        # --- 控制区域 ---
        control_layout = QHBoxLayout()
        main_layout.addLayout(control_layout)

        # 表达式输入
        control_layout.addWidget(QLabel("f(z) ="))
        self.input_expr = QLineEdit("z**2")
        self.input_expr.setMinimumWidth(200)
        control_layout.addWidget(self.input_expr)

        # 配色方案选择
        control_layout.addWidget(QLabel("配色"))
        self.combo_scheme = QComboBox()
        self.combo_scheme.addItems(["A - 低饱和渐变", "B - 蚀刻版画", "C - 双色调网格"])
        control_layout.addWidget(self.combo_scheme)

        # 生成按钮
        self.btn_generate = QPushButton("生成图像")
        self.btn_generate.clicked.connect(self.on_generate)
        control_layout.addWidget(self.btn_generate)

        # 示例按钮（方便测试）
        self.btn_example = QPushButton("示例")
        self.btn_example.clicked.connect(self.set_example)
        control_layout.addWidget(self.btn_example)

        # 弹簧将控件推到左边
        control_layout.addStretch()

        # --- 绘图画布 ---
        self.figure = plt.Figure(figsize=(6, 5), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        main_layout.addWidget(self.canvas)

        # 首次自动生成
        self.on_generate()

    def on_generate(self):
        """读取表达式和配色，生成域着色图像"""
        expr = self.input_expr.text().strip()
        scheme_idx = self.combo_scheme.currentIndex()
        scheme = ['A', 'B', 'C'][scheme_idx]

        try:
            # 编译表达式（提高重复调用效率）
            code = compile(expr, '<string>', 'eval')

            # 定义可调用的函数，提供常用函数别名
            def f(z):
                # 局部命名空间包含 numpy 及常用函数
                safe_dict = {
                    'np': np,
                    'exp': np.exp,
                    'sin': np.sin,
                    'cos': np.cos,
                    'tan': np.tan,
                    'log': np.log,
                    'log10': np.log10,
                    'sqrt': np.sqrt,
                    'abs': np.abs,
                    'angle': np.angle,
                    'pi': np.pi,
                    'e': np.e,
                    'z': z          # 传入数组
                }
                return eval(code, {'__builtins__': None}, safe_dict)

            # 快速测试（抛错则捕获）
            test_z = np.array([1+1j])
            _ = f(test_z)

            # 生成图像
            img, extent = domain_coloring(
                f,
                x_range=(-3, 3),
                y_range=(-3, 3),
                res=400,
                scheme=scheme
            )

            # 清空并重新绘制
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.imshow(img, extent=extent, origin='lower', aspect='auto')
            ax.set_xlabel('实部 Re(z)')
            ax.set_ylabel('虚部 Im(z)')
            ax.set_title(f'f(z) = {expr}  ·  {self.combo_scheme.currentText()}')
            ax.grid(False)
            self.canvas.draw()

        except Exception as e:
            # 出错时在画布上显示错误信息
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, f"错误: {str(e)}", ha='center', va='center',
                    transform=ax.transAxes, fontsize=14, color='red')
            ax.set_xticks([])
            ax.set_yticks([])
            self.canvas.draw()

    def set_example(self):
        """填充几个示例表达式"""
        examples = ["z**2", "1/z", "np.exp(z)", "np.sin(z)", "np.log(z+1)", "z**3 - 1"]
        current = self.input_expr.text()
        # 循环切换示例
        if current in examples:
            idx = (examples.index(current) + 1) % len(examples)
        else:
            idx = 0
        self.input_expr.setText(examples[idx])
        self.on_generate()   # 自动生成


# ==================== 4. 主程序入口 ====================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
