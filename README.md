# ForgeField Lab

ForgeField Lab 有三个模块。**Trend Desk** 用于分析测量数据，**Manual Desk** 用于查阅手册，**Site Foundry** 用于生成模拟厂区资料。两个助手各自启动，共用本地 Ollama。只读异常联查能把同一厂区设备的曲线、事件和手册放在一起查阅。[改进验收](docs/改进验收.md) · [参考对照](docs/复现验收记录.md) · [项目许可](LICENSE)

## 安装

在项目目录用 uv 创建 Python 3.11 环境。Windows 实测版本为 Python 3.11.18。

```powershell
uv sync --locked --all-extras --python 3.11
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

按需安装可以使用 `--extra trends`、`--extra manuals` 和 `--extra simulation`。`--extra local-vectors` 安装 Milvus Lite 服务。离线日均报表包含在基础安装中。本机也可用 `.\.tools\uv.exe` 执行相同命令。

在单独的窗口启动 Ollama。时序问答需要为工具说明和执行结果留出上下文，本次验收设为 8192。

```powershell
$env:OLLAMA_CONTEXT_LENGTH = '8192'
ollama serve
```

在另一个窗口准备模型。

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:0.6b
ollama pull qwen3:4b
ollama list
```

系统代理拦截本机连接时，在启动应用的 PowerShell 窗口设置本机地址例外。

```powershell
$env:NO_PROXY = 'localhost,127.0.0.1,::1'
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
```

## Trend Desk 时序助手

```powershell
$env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
$env:FORGEFIELD_TREND_REASONING_EFFORT = 'none'
.\.venv\Scripts\forgefield-trends.exe --bind 127.0.0.1 --listen-port 7861 --model qwen3:4b
```

上传 `fixtures/series.csv` 并发送 `Load the uploaded CSV using timestamp as the time column, then plot the daily mean of x at frequency D and give the HTML path.`。页面逐步显示工具代码、结果和最终回答。打开生成的 HTML，可以核对 `x` 的三个日均值为 11.5、35.5、59.5。[打开 Trend Desk](http://127.0.0.1:7861)

```powershell
.\.venv\Scripts\forgefield-trends.exe --headless --model qwen3:4b --ask "Load fixtures/series.csv and plot the daily mean of x."
.\.venv\Scripts\forgefield-report.exe fixtures/series.csv --signals x y
```

网页会记住当前数据集和最近的对话，后续提问可以直接使用当前数据。每个网页会话各有自己的数据和图表，历史图表保存在 `forgefield_runs/trends/sessions/web/` 的数据集和运行编号目录中，可以按原路径重新打开。

`forgefield-trends --headless` 用模型调度五种时序工具，每次调用使用独立的命令行会话。`forgefield-report` 直接在 `forgefield_runs/offline/` 下生成 `dataset_profile.json`、`day_average.csv` 和 `day_average.html`，可用 `--destination` 指定目录。两个命令都接受以 `timestamp` 为时间列的现有 CSV。`FORGEFIELD_TREND_REASONING_EFFORT=none` 会通过 LiteLLM 向 Ollama 发送 `think:false`。

## Manual Desk 文档助手

```powershell
.\.venv\Scripts\forgefield-manuals.exe --bind 127.0.0.1 --listen-port 7860 --compute cpu
```

上传 `fixtures/documents/sop-a.md` 和 `sop-b.md`，点击 **Extract Files**，再点击 **Build Manual Catalog**。分批导入也会合并到待入库资料。改名重传同一内容会被跳过，解析失败的文件会显示原因。在 **Source Answers** 中问 `What is the P-101 test limit? Cite the source.`，预期为 `80°C`，出处为 `sop-a.md`。输出含文件名、可用的页码或章节、原文摘录。验证多步骤时，在建库前选择 `qwen3:4b`，在 **Tool-Guided Answers** 中要求先查手册，再换算为华氏度。[打开 Manual Desk](http://127.0.0.1:7860)

支持 PDF、CSV、TXT、MD、JPG、JPEG 和 PNG。首次转换 PDF 或图像需要 SmolDocling 权重和 MiniLM tokenizer，可以预先下载。`--compute` 可选 `cpu`、`auto` 或 `cuda`。使用 `cuda` 需要已安装 CUDA 版 PyTorch。

本机已缓存权重，启动前可把 `DOCLING_ARTIFACTS_PATH` 设为 `(Resolve-Path .tools/manual-models).Path`。需要在新环境准备缓存时，运行下面的命令。

```powershell
$vlmFiles = @('added_tokens.json', 'chat_template.json', 'config.json', 'generation_config.json', 'merges.txt', 'model.safetensors', 'preprocessor_config.json', 'processor_config.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json')
.\.venv\Scripts\hf.exe download docling-project/SmolDocling-256M-preview --revision ce51f56c4ebe36e0b1c3a55f67b261ba22a50bf8 --local-dir forgefield_runs/models/docling-project--SmolDocling-256M-preview @vlmFiles
.\.venv\Scripts\hf.exe download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt
$env:DOCLING_ARTIFACTS_PATH = (Resolve-Path forgefield_runs/models).Path
```

Chroma 的存储目录留空即使用内存，持久化时默认写到 `forgefield-manual-index/chroma`。FAISS 默认写到 `forgefield-manual-index/faiss`。Milvus 可以指定主机、端口和集合名称前缀。每次持久化建库都有一个独立名称，页面会显示实际名称。本地 TCP 服务可在另一窗口启动。

```powershell
.\.venv\Scripts\milvus-lite.exe server --host 127.0.0.1 --port 19530 --data-dir forgefield_runs/vector-store
```

**Reset Desk** 清空当前会话，已保存索引仍留在磁盘或服务上。重启后，通过 **Saved catalogs** 填入原 FAISS 目录和完整名称，再点击 **Reopen Saved FAISS Catalog**，会沿用建库时记录的嵌入模型。早期 `.faiss` 和 `.pkl` 文件可保留，重新导入原文件后生成当前版本的 `.manualdesk.json` 索引。要删除特定索引，在当前存储后端和位置下填写完整索引名称，输入 `DELETE 完整索引名称` 后点击 **Delete Selected Saved Catalog**。

## Site Foundry 模拟厂区

```powershell
.\.venv\Scripts\forgefield-simulate.exe
.\.venv\Scripts\forgefield-simulate.exe --destination forgefield_runs/rivermere --site RVM
.\.venv\Scripts\forgefield-simulate.exe --destination forgefield_runs/labelled --seed 1729 --as-of 2026-11-29T12:00:00 --evaluate-anomalies
```

默认在 `foundry_runs/` 生成三座虚构厂区的资料，包括 `RVM`（Rivermere Works）、`RGH`（Ridgehaven Works）和 `BXC`（Baycross Works）。例如 `RVM-MLT-EAF1` 是 Rivermere 熔炼区的一台电炉。`site_manifest.json` 保存相对路径、厂区、材料类型、设备位号和关联 ID。可以通过同一设备位号查找遥测文件，再按事件 ID 回查报告和运行记录。

同时指定 `--seed` 和 `--as-of`，可以在同一版本环境下重现同一批资料。`foundry_run.json` 记录实际参数，`anomaly_truth.json` 记录每段注入异常的设备、测点、时间、幅度和单位。装好 `trends` 后，`--evaluate-anomalies` 会按固定参数检测并保存命中、漏报和误报计数。

## 异常联查

在仓库根目录运行下列命令即可查样本，无需启动模型。若同一位号出现在多个厂区，在问题里写出厂区或使用 `--site`。

```powershell
.\.venv\Scripts\forgefield-investigate.exe '找出 DEMO-A 的 P-101 的异常时刻及对应记录'
.\.venv\Scripts\forgefield-investigate.exe 'DEMO-B 的 P-101 在 2025-01-02 11:00 的异常对应哪条记录？'
```

终端列出异常时间和值、按编号确认的事件、同一时刻出现的记录以及手册出处。每次运行生成可离线打开的 `anomalies.html` 和 `investigation.json`。样本约定在 `fixtures/events/investigation.json`，定制案例时用 `--data-root` 指向同样结构的资料目录。

[固定样本与标准答案](fixtures/expected.json)供重复验收使用。改名前的输出继续作为历史证据保存在 `outputs/`。
