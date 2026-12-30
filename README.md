# agent-kb

一个面向个人学习资料与文档的代码优先 RAG / Agent 项目。目标是把文档导入、切分、检索、带来源回答和工具调用的完整链路自己实现出来，而不是只拖拽工作流。

## 项目目标

最小可用版本（MVP）的链路：

```text
本地文档 -> 文本切分 -> 检索相关片段 -> 生成带来源的回答
```

第一版先支持纯文本和 Markdown；PDF、更多文件格式、Web 界面、多 Agent 和复杂部署放到后续迭代。

## 当前进度

- [x] Python 虚拟环境与依赖安装
- [x] FastAPI 项目骨架和 `GET /health`
- [x] 文本滑窗切分器 `app/chunking.py`
- [x] pytest 单元测试
- [x] `.txt` / `.md` 本地文档加载器 `app/documents.py`
- [x] 文档加载 → 切分 → 带 source / chunk_index 的片段列表 `app/ingest.py`
- [x] 无外部依赖的 BM25 关键词检索 baseline `app/retrieval.py`
- [x] FastAPI 接口：`POST /ingest` 与 `POST /search`
- [x] `POST /ask`：带引用校验与无答案拒答的 RAG 回答
- [x] `POST /agent/run`：最小工具调用循环（search_kb、list_sources、max_steps、trace、引用校验）
- [x] 固定评测语料：6 篇原创文档 + 17 个问题
- [x] 可复用的 BM25 评测脚本与基线结果文件
- [x] 本地中文 Embedding 检索（BAAI/bge-small-zh-v1.5）与同集评测
- [x] BM25 + Embedding 的 RRF 混合检索与同集评测；`/ingest` 支持 `bm25`、`embedding`、`hybrid` 三种模式
- [ ] 向量数据库与持久化索引
- [ ] 多轮对话记忆、复杂规划、Agent 专项评测与公网部署

## 技术栈

- Python 3.11
- FastAPI、Uvicorn
- pytest
- sentence-transformers、BAAI/bge-small-zh-v1.5
- OpenAI 兼容的 LLM HTTP 接口
- 后续计划：重排、向量数据库/持久化、多轮对话记忆、Agent 专项评测、Docker/CI

## 快速开始

在 Windows PowerShell 中，从项目根目录创建虚拟环境并安装依赖：

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

启动服务：

```powershell
./.venv/Scripts/python.exe -m uvicorn app.main:app --reload
```

启动后可访问：

- 健康检查：http://127.0.0.1:8000/health
- 接口文档：http://127.0.0.1:8000/docs

`/health` 应返回：

```json
{"status":"ok","service":"agent-kb"}
```

## 运行测试

```powershell
./.venv/Scripts/python.exe -m pytest -q
```

## 目录结构

```text
agent-kb/
  app/
    __init__.py
    main.py           FastAPI 入口与 /health
    chunking.py       文本滑窗切分器
    documents.py      本地 .txt / .md 文档加载器
    ingest.py         文档 → 带元数据片段列表的入库管线
    retrieval.py      BM25 关键词检索 baseline
    embedding_retrieval.py 本地 Embedding 向量检索
    hybrid.py         RRF 混合检索
    llm.py            OpenAI 兼容 LLM 客户端
    qa.py             带引用校验与拒答的 RAG 问答
    agent.py          有界工具调用 Agent 循环
  tests/
    test_chunking.py  切分器单元测试
    test_documents.py 文档加载器单元测试
    test_ingest.py    入库管线单元测试
    test_retrieval.py 检索单元测试
    test_api.py       API 逻辑单元测试
    test_embedding_retrieval.py Embedding 检索单元测试
    test_hybrid.py    RRF 与 API retriever 模式测试
    test_qa.py        引用校验、拒答与 LLM 客户端测试
    test_agent.py     Agent 工具循环与引用校验测试
  .env.example        LLM 环境变量示例（不要提交 .env）
  data/
    docs/             6 篇固定评测文档（RAG、切分、BM25、Embedding、API、Agent）
  eval/
    questions.json    17 个评测问题与参考答案
    README.md         指标与问题集说明
  .gitignore
  README.md
```

## 文本切分器

当前提供纯 Python 函数：

```python
split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]
```

行为约定：

- 空字符串或只含空白字符的文本返回空列表；
- 文本长度不超过 `chunk_size` 时返回只含原文本的一个片段；
- 超长文本按 `chunk_size` 切分，相邻片段重叠 `overlap` 个字符；
- `chunk_size <= 0`、`overlap < 0` 或 `overlap >= chunk_size` 时抛出 `ValueError`。

切分器目前只处理字符窗口，不涉及语义分段、标题识别或 token 计数；这些属于后续迭代。

## 文档加载器

`app/documents.py` 目前支持两种用法：

- `load_document(path)`：读取单个 `.txt` 或 `.md` 文件，返回 `{"source": 文件名, "text": 文本}`；
- `load_documents(root)`：递归读取目录下的 `.txt` / `.md`，忽略其他文件，按相对路径排序返回文档列表。

读取时使用 `utf-8-sig`，可兼容带 BOM 的 UTF-8 文件。文档加载器只负责把文件变成文本；切分和元数据组装由下一层入库管线完成。

## 文档入库管线

`app/ingest.py` 把前两层串起来：

```python
from app.ingest import ingest_directory

chunks = ingest_directory("data", chunk_size=500, overlap=50)
```

返回的每条记录形如：

```python
{
    "source": "notes/rag.md",
    "chunk_index": 2,
    "text": "第三个片段的文本……",
}
```

`chunk_index` 从 0 开始，并且在每篇文档内重新计数。当前只生成片段列表，还没有 Embedding、索引或检索接口。

## 检索 baseline

`app/retrieval.py` 提供一个纯 Python 的 BM25 关键词检索器，先用它验证“问题 → 片段 → 来源”的链路：

```python
from app.retrieval import BM25Index

index = BM25Index(chunks)
results = index.search("RAG 如何检索文档", top_k=3)
```

每条结果保留 `source`、`chunk_index`、`text`，并增加 `score`。当前分词规则会把英文单词和数字转小写，并把连续中文切成相邻两字组合（bigram），适合作为不依赖额外模型或网络服务的 baseline。它还不是语义向量检索，后续会和 Embedding 检索做对比。

## API

先调用 `/ingest` 把文档片段装入当前进程的内存索引：

```json
POST /ingest
{
  "documents": [
    {"source": "rag.md", "text": "RAG 使用向量检索查找相关文档。"}
  ],
  "chunk_size": 500,
  "overlap": 50,
  "retriever": "bm25"
}
```

`retriever` 可选 `bm25`、`embedding`、`hybrid`，默认 `bm25`。选择 `embedding` 或 `hybrid` 前需要先准备本地 BGE 模型；模型已缓存后可设置 `EMBEDDING_LOCAL_FILES_ONLY=1`（API 默认按离线缓存加载），首次下载可运行一次 `eval/evaluate_embedding.py`。

再调用 `/search` 检索 Top-k 片段：

```json
POST /search
{
  "query": "RAG 如何检索文档",
  "top_k": 3
}
```

每次 `/ingest` 会替换当前进程中的旧索引；索引只存在内存里，重启服务后需要重新导入。`/search` 会使用 `/ingest` 时选定的检索模式；默认 BM25，也可以选择 Embedding 或混合检索。

## 带引用的 RAG 回答：POST /ask

`POST /ask` 会检索当前索引的 Top-k 片段，把它们作为上下文交给 LLM，并要求回答中的事实使用 `[source#chunk_index]` 引用。先设置 OpenAI 兼容接口环境变量（不要把 Key 写入仓库）：

```powershell
$env:LLM_API_KEY = "your-api-key"
$env:LLM_BASE_URL = "https://api.deepseek.com"
$env:LLM_MODEL = "deepseek-chat"
```

`LLM_BASE_URL` 和 `LLM_MODEL` 可替换为任意兼容 `/chat/completions` 的服务地址和模型名。`LLM_TIMEOUT` 可选，默认 30 秒。

先调用 `/ingest`，再调用 `/ask`：

```json
POST /ask
{
  "question": "RAG 的基本流程是什么？",
  "top_k": 3
}
```

返回示例：

```json
{
  "question": "RAG 的基本流程是什么？",
  "answer": "RAG 先检索相关片段，再把片段作为上下文交给模型生成回答 [01-rag-overview.md#0]。",
  "citations": [{"source": "01-rag-overview.md", "chunk_index": 0}],
  "contexts": []
}
```

`contexts` 会包含实际检索到的片段和分数。安全规则是：非拒答回答必须至少包含一个与检索结果完全匹配的有效引用；没有引用、引用被模型编造或检索没有命中时，接口返回 `当前知识库没有足够依据回答这个问题。`。未导入文档调用 `/ask` 返回 409；未配置 `LLM_API_KEY` 返回 503；模型服务调用失败返回 502。

当前 `/ask` 和 `/agent/run` 使用 `/ingest` 时选定的索引（默认 BM25，可显式选择 Embedding 或 hybrid）；多轮对话记忆和 Agent 专项评测作为后续迭代。

## 最小 Agent：POST /agent/run

`POST /agent/run` 在 `/ask` 基础上增加了有界工具调用循环。模型可以自行决定是否调用工具、调用哪个工具以及多步检索，直到给出最终答案或达到最大步数。

当前可用工具：

- `search_kb(query, top_k)`：调用当前检索索引，返回片段、来源、序号和分数；`top_k` 限制为 1 到 5。
- `list_sources()`：列出知识库里的来源文档及各自片段数。

请求示例：

```json
POST /agent/run
{
  "task": "比较 BM25 与 Embedding 的优缺点，并给出文档依据",
  "max_steps": 5
}
```

响应包含：

- `answer`：最终回答；
- `citations`：经过校验的 `source + chunk_index`；
- `contexts`：工具实际返回过的唯一片段；
- `trace`：每一步的工具名、参数、观察结果或最终回答；
- `steps`：实际使用的模型回合数。

控制规则：默认 `max_steps=5`，允许 1 到 10；未知工具、非法参数和工具错误会作为 observation 返回给模型；非拒答最终回答必须至少包含一个来自 `contexts` 的有效引用，否则统一返回无依据答复；达到最大步数仍未形成有效回答时返回步数上限提示。工具循环使用 `/ingest` 时选定的当前索引，DeepSeek 的 `deepseek-chat` 支持 OpenAI 风格的工具调用协议。

## 固定评测集与 BM25 基线

`data/docs/` 下有 6 篇原创短文，`eval/questions.json` 包含 13 个事实题、2 个语义改写题和 2 个知识库无法回答的干扰题。在 `chunk_size=500, overlap=50` 下，更新项目说明文档后的当前 BM25 基线结果为：15 道可回答题 Hit@1 = 13/15、Hit@3 = 15/15、MRR@3 ≈ 0.9222；两道不可回答题仍会返回一些关键词重合片段，说明 BM25 无法判断“检索到的材料是否足以回答问题”。这些结果用于和 Embedding、混合检索及 LLM 回答对比。

重新运行评测并生成完整结果：

```powershell
./.venv/Scripts/python.exe eval/evaluate_retrieval.py
```

结果写入 `eval/results/bm25_baseline.json`，包含每个问题的排名、返回来源和分数。

## Embedding 检索对比

`app/embedding_retrieval.py` 使用本地 `BAAI/bge-small-zh-v1.5` 模型把查询和片段编码成归一化向量，再按余弦相似度排序。模型在首次使用时下载并缓存，后续可离线运行。用同一套 17 个问题评测：

```powershell
./.venv/Scripts/python.exe eval/evaluate_embedding.py
```

结果写入 `eval/results/embedding_bge_small_zh.json`，可与 `bm25_baseline.json` 对比。Embedding 检索解决的是同义改写和语义相近问题，不是生成答案；API 默认仍为 BM25，但可在 `/ingest` 时传入 `retriever="embedding"` 选择此模式。

模型已经缓存后，可以加 `--local-files-only` 完全离线运行：

```powershell
./.venv/Scripts/python.exe eval/evaluate_embedding.py --local-files-only
```

当前同一评测集上的对比结果：

| 方法 | Hit@1 | Hit@3 | MRR@3 | 不可回答题仍返回片段 |
|---|---:|---:|---:|---:|
| BM25 | 0.8667 | 1.0000 | 0.9222 | 2/2 |
| BGE-small-zh-v1.5 Embedding | 0.9333 | 1.0000 | 0.9556 | 2/2 |
| BM25 + Embedding RRF | 0.9333 | 1.0000 | 0.9556 | 2/2 |

在这套很小的评测集上，Embedding 把 q03 从 BM25 的第 2 名提升到第 1 名，Top-1 和 MRR 更高；RRF 在本集上与单独 Embedding 指标相同。三种方法在 q16、q17 这类“知识库没有答案”的问题上仍会返回片段，说明仅靠检索排序不能完成拒答，仍需 LLM 依据上下文判断。

## 混合检索（RRF）

`app/hybrid.py` 将 BM25 和 Embedding 的排名按 Reciprocal Rank Fusion 融合：每个结果贡献 `1 / (rrf_k + rank)`，默认 `rrf_k=60`、`candidate_k=10`。它只使用排名，不需要把 BM25 和余弦分数强行归一化。

```powershell
./.venv/Scripts/python.exe eval/evaluate_hybrid.py --local-files-only
```

结果写入 `eval/results/hybrid_rrf.json`。当前小评测集上单独 Embedding 已把 q03 排到第一，三种方法 Hit@3 都达到 1.0，因此 RRF 没有带来额外指标提升；保留三种可选模式的意义是可按任务与后续更大语料做对比，而不是宣称混合一定更好。

## 评测与验收目标

后续每增加一层能力，都留下可复现的证据：

- 有可运行的接口和测试；
- 用固定问题集记录检索命中率和回答质量；
- 记录失败案例、响应延迟和已知限制；
- 只使用公开文档、脱敏样例或自己编写的数据，不提交公司代码、客户资料和 API Key。
