# 工业智能体复现

这是 `industrial-ai-agents` 的独立复现，参考提交为 `6dc8d1d7f6cba63a4855e8c4b9288a282a486957`。项目包含时序助手 ITISA、文档助手 IDOCA 和三厂合成数据生成器。两个助手各自启动，共用本地 Ollama。原项目版权和许可见 [LICENSE](LICENSE)。

## 安装

在项目目录用 uv 创建 Python 3.11 环境。Windows 实测为 Python 3.11.18。

```powershell
uv sync --locked --all-extras --python 3.11
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

也可只安装所需的 `--extra itisa`、`--extra idoca` 或 `--extra generator`。`--extra milvus-local` 安装可通过主机和端口连接的 Milvus Lite 服务。离线时序报表依赖包含在基础安装里，用 `uv sync --locked --python 3.11` 即可。

本机已有项目虚拟环境和便携版 uv。PowerShell 找不到全局 `uv` 时，可以直接用 `.\.tools\uv.exe` 运行上面的安装命令。

安装并启动 Ollama。若安装的是命令行版，在单独的 PowerShell 窗口运行下面两行。时序问答需要为工具说明和执行结果留出上下文，本次验收设为 8192。

```powershell
$env:OLLAMA_CONTEXT_LENGTH = '8192'
ollama serve
```

在另一个窗口下载模型。

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:0.6b
ollama pull qwen3:4b
ollama list
```

Ollama 默认侦听 `127.0.0.1:11434`。系统代理拦截本机连接时，在每个启动应用的 PowerShell 窗口中指定本机地址例外。

```powershell
$env:NO_PROXY = 'localhost,127.0.0.1,::1'
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
```

## ITISA 时序助手

```powershell
$env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
$env:ITISA_OLLAMA_REASONING_EFFORT = 'none'
.\.venv\Scripts\industrial-itisa.exe --server_name 127.0.0.1 --server_port 7861 --ollama-model qwen3:4b
```

打开 [ITISA](http://127.0.0.1:7861)，上传 `fixtures/series.csv`，选择 `qwen3:4b`，发送 `Load the uploaded CSV using timestamp as the time column, then plot the daily mean of x at frequency D and give the HTML path.`。页面逐步显示模型执行的代码、工具输出和最终回答。图表以本地 HTML 路径交付，可用浏览器打开。样本的 `x` 日均值是 11.5、35.5、59.5。可选设置 `ITISA_OLLAMA_REASONING_EFFORT=none` 会通过 LiteLLM 向 Ollama 发送 `think:false`。

```powershell
.\.venv\Scripts\industrial-itisa.exe --no-ui --ollama-model qwen3:4b --query "Load fixtures/series.csv and plot the daily mean of x."
.\.venv\Scripts\industrial-series.exe fixtures/series.csv --columns x y
```

第一个命令用模型调度工具，第二个命令直接生成离线日均报表。可直接调用的工具覆盖读表和统计、按频率聚合、Pearson 相关性、Isolation Forest 异常检测和季节分解。智能体入口沿用参考版的 `itisa/data/` 和 `itisa/results/`，重复运行会覆盖同名文件。

## IDOCA 文档助手

```powershell
.\.venv\Scripts\industrial-idoca.exe --host 127.0.0.1 --port 7860 --device cpu
```

打开 [IDOCA](http://127.0.0.1:7860)。一起上传 `fixtures/documents/sop-a.md` 和 `sop-b.md`，点击 **Process New Files**，再点击 **Initialize / Re-initialize**。在 **Simple RAG** 中问 `What is the P-101 test limit? Cite the source.`，预期是 `80°C`，出处是 `sop-a.md`。验证多步骤问题时，在初始化前选择 `qwen3:4b`，再在 **Agentic RAG** 中问 `请先调用知识库查询设备 P-101 的测试上限，拿到摄氏度数值后，再单独调用数值工具换算成华氏度。最后告诉我换算结果和文件名。`

IDOCA 支持 PDF、CSV、TXT、MD、JPG、JPEG 和 PNG。Docling 的首次 PDF 或图像转换需要缓存 SmolDocling 和分块所用的 MiniLM tokenizer。`--device cpu` 使用 CPU，也可指定 `auto` 或在已安装 CUDA 版 PyTorch 的环境指定 `cuda`。

如果需要提前缓存 CPU 路径使用的权重，可以用项目环境中的 Hugging Face CLI 下载。设置 `DOCLING_ARTIFACTS_PATH` 后，在同一个窗口启动 IDOCA。

```powershell
$vlmFiles = @('added_tokens.json', 'chat_template.json', 'config.json', 'generation_config.json', 'merges.txt', 'model.safetensors', 'preprocessor_config.json', 'processor_config.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json')
.\.venv\Scripts\hf.exe download docling-project/SmolDocling-256M-preview --revision ce51f56c4ebe36e0b1c3a55f67b261ba22a50bf8 --local-dir outputs/docling-models/docling-project--SmolDocling-256M-preview @vlmFiles
.\.venv\Scripts\hf.exe download sentence-transformers/all-MiniLM-L6-v2 config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt
$env:DOCLING_ARTIFACTS_PATH = (Resolve-Path outputs/docling-models).Path
```

Chroma 的持久化目录留空即使用内存，填写目录则将索引写入该路径。FAISS 支持保存目录和索引名称。Milvus 支持主机、端口、集合名称和重建集合选项。可在另一个窗口运行 Milvus Lite 的 TCP 服务，IDOCA 中填 `127.0.0.1` 和 `19530`。

```powershell
.\.venv\Scripts\milvus-lite.exe server --host 127.0.0.1 --port 19530 --data-dir outputs/milvus-data
```

待建库文件以最后一次“处理”为准，需要共同检索的文件放进同一批次，或每批处理后初始化。清空会话会清空应用的当前状态，已保存的索引仍留在磁盘或服务上。

## 合成数据生成器

```powershell
.\.venv\Scripts\industrial-generate.exe --output-dir outputs/generated
.\.venv\Scripts\industrial-generate.exe --output-dir outputs/enp --plant ENP
```

默认生成 ENP、ENS 和 ENK 三厂的数据。`metadata_inventory.json` 保存相对路径、工厂、类型、设备位号和关联 ID。可用同一设备位号查找它的传感器文件。EAF 有数值测点，部分非 EAF 设备在参考版仅生成时间戳。传感器尖峰与报警日志分别随机生成。

[固定样本](fixtures/)和[标准答案](fixtures/expected.json)用于重复验收。逐项对照、模型和数据库版本见[复现验收记录](docs/复现验收记录.md)。
