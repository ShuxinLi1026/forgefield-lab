# 工业智能体复现 · 第一天

这个仓库从零实现两个本地工业助手。第一天的时序工具可以读取乱序 CSV，按时间排序，计算每一天的均值，生成可离线打开的交互图。参考项目为 `industrial-ai-agents`，对照提交为 `6dc8d1d7f6cba63a4855e8c4b9288a282a486957`。

## 在这台电脑上重跑

在 PowerShell 执行以下命令。终端会打印本次结果目录，每次自动分配一个新目录。

```powershell
Set-Location D:\WorkSpace\industrial-ai-agents-repro
.\.venv\Scripts\industrial-series.exe fixtures/series.csv --columns x y
```

打开输出目录里的 `daily_means.html`，将鼠标移到数据点上查看数值。`daily_means.csv` 保存绘图所用的数据。`summary.json` 保存文件名、行列数、时间范围、列名、缺失数和描述统计。省略 `--columns` 会对全部数值列求均值，时间列使用其他名称时可加 `--time-column 列名`。

## 先自己算一遍

样本从 2025-01-01 00:00 起连续记录 72 小时，每小时一行，文件中的行序已经打乱。第一天的 `x` 是 0 至 23，均值等于 `(0 + 23) / 2 = 11.5`。每行的 `y` 都是 `x` 的两倍，所以每日均值也翻倍。

| 日期 | x 的日均值 | y 的日均值 |
|---|---:|---:|
| 2025-01-01 | 11.5 | 23 |
| 2025-01-02 | 35.5 | 71 |
| 2025-01-03 | 59.5 | 119 |

建议按这个顺序读代码。

1. 打开[固定样本](fixtures/series.csv)和[标准答案](fixtures/expected.json)，先看日期和 `x` 列。
2. 在[时序实现](src/industrial_agents/timeseries.py)里依次看 `load_csv`、`summarize`、`daily_means` 和 `write_daily_plot`。留意先解析时间再排序，以及计算均值时怎样排除文本列。
3. 看[命令行入口](src/industrial_agents/cli.py)如何把前面的函数接起来。试着输入 `--columns pressure`，观察程序怎样指出样本里没有这个列。

## 在新环境复现

项目以 Python 3.11 为起点。已安装 uv 的电脑，在仓库目录运行以下命令即可按锁定版本安装。样本、测试和报表均可在本地运行。

```powershell
uv sync --locked --python 3.11
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\industrial-series.exe fixtures/series.csv --columns x y
```

第一天验证环境为 Windows、Python 3.11.18、pandas 2.3.3、Plotly 6.9.0。可用 `--output-dir` 指定输出路径。如果里面已经有同名报表，命令会给出提示并保留已有文件。

## 首日验收记录

| 验收项 | 实际结果 |
|---|---|
| 加载和计算 | 72 行、4 个测量列，排序后的范围为 2025-01-01 00:00 至 2025-01-03 23:00。两列共 6 个日均值均与手算一致 |
| 对照参考项目 | 拷贝原版加载、聚合模块到临时目录，仅将工具注册装饰器替换为空操作，使用真实 pandas 和 Plotly。相同输入的形状、列名、时间范围、缺失统计、描述统计和图上 6 个点与复现版一致 |
| 浏览器 | Chrome 158 在离线模式打开 HTML，从两个实际渲染的图层读回日期和全部 6 个值，页面无脚本错误 |
| 自动测试 | 7 项通过，涵盖固定答案、自定义时间列、缺失值、无效时间或列名、生成完整报表、已有结果保留和默认目录重复运行。另在干净目录按锁文件重建虚拟环境，测试和命令行报表均再次通过 |
| 文档与后续样本 | [两份虚构 SOP](fixtures/documents/) 分别写明 P-101 为 80°C、P-102 为 65°C。已准备同一份 A 的 PDF、PNG 和一张空白图。[演示事件](fixtures/events/)提供一次明确的事件 ID 关联和一个同名异厂反例。CSV 还包含 24 小时周期及两个有标注的尖峰 |
| 原版完整入口 | 用本机注册的 Python 3.13.17 试启，IDOCA 在导入 `PIL` 时退出，ITISA 在导入 `dotenv` 时退出。本机默认 Ollama 地址 `127.0.0.1:11434` 连接被拒绝。真实问答、嵌入和模型选工具留待模型接入阶段验收 |

下一个可以独立验收的功能是相关性分析。这份 CSV 的 `x` 与 `y` 的 Pearson 相关系数应为 1.0。可以先实现数值计算，再生成热图，继续使用同一份标准答案。
