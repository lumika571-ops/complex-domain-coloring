# 复变函数域着色可视化

在复平面取样，计算函数值 f(z)，再通过颜色展示幅角、模长等信息。本仓库归档了团队从早期小单元尝试到核心算法扩充、再到最终交互界面的三个阶段。

## 团队分工

| 成员 | 工作 | 对应成果 |
| --- | --- | --- |
| 杨晴文、邓心语、刘婧 | 核心算法 | [核心代码与优化报告](core/) |
| 王宇珊、张誉千 | 界面生成 | [最终可视化界面](gui/domain_coloring_gui.py) |
| 刘珂萌 | 统筹报告 | 代码归档、成果整理与汇报 |

## 代码索引

| 工作内容 | 交付文件 | 可以在代码中查看什么 |
| --- | --- | --- |
| 前期小单元验证 | [prototype/main.py](prototype/main.py) | 域着色计算、颜色转换与初步界面 |
| 核心算法与绘图 | [core/core_engine.py](core/core_engine.py)、[core/visualize.py](core/visualize.py) | 构造复网格、解析表达式、计算自适应范围并渲染 |
| 交互与特征识别 | [core/interactive_app.py](core/interactive_app.py) | 切换配色、检测特征、交互显示 |
| 性能优化、对比与导出 | [core/optimized_engine.py](core/optimized_engine.py)、[core/export_module.py](core/export_module.py)、[原优化报告](core/优化报告.md) | 向量化渲染、数据与图像导出，附团队提交的对比记录 |
| 最终界面 | [gui/domain_coloring_gui.py](gui/domain_coloring_gui.py) | 输入复函数、预览着色结果、标记零点／极点／分支点并导出 |
| 项目统筹 | 本仓库目录及说明 | 整理三个阶段的交付版本，建立源码索引，准备汇报材料 |

## 查看最终界面

在有桌面图形环境、已安装 NumPy、Matplotlib 和 PyQt5 的 Python 环境中，从仓库根目录运行：

```sh
python3 gui/domain_coloring_gui.py
```

扩充后的核心代码来自团队提交的“大创 (2).zip”。原报告及对比数据随源码保留。早期原型与最终界面分别归档，可独立阅读。
