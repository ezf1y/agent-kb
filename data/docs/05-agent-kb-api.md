# agent-kb API 使用说明

## 服务概览

agent-kb 是一个代码优先的知识库 RAG / Agent 实验项目，使用 FastAPI 提供 HTTP 接口。项目同时实现了纯 Python 的 BM25 关键词检索、基于 BAAI/bge-small-zh-v1.5 的本地 Embedding 检索，以及使用 Reciprocal Rank Fusion 的混合检索；固定评测集上 BM25 的 Hit@1 为 0.8667、Embedding 的 Hit@1 为 0.9333，混合检索的 Hit@1 也为 0.9333。API 的 /ingest 支持通过 retriever 参数选择 bm25、embedding 或 hybrid，默认 bm25；/search、/ask 和 Agent 的 search_kb 会使用当前选中的索引。当前数据只保存在进程内存中，没有持久化向量数据库；/ask 和 /agent/run 已通过 OpenAI 兼容接口接入大语言模型。服务启动后可以访问 /docs 查看接口文档，访问 /health 检查状态。

## POST /ingest

POST /ingest 用于导入文档片段并建立检索索引。请求体包含 documents、chunk_size、overlap 和可选的 retriever；每个 document 都有 source 和 text 字段。服务会按 chunk_size 和 overlap 调用文档入库管线，生成带 source、chunk_index、text 的片段列表，并根据 retriever 选择 BM25、Embedding 或混合索引，默认仍为 bm25。每次调用 /ingest 都会替换当前进程中的旧索引；索引只存在内存里，服务重启后需要重新导入。如果 overlap 大于等于 chunk_size 或 chunk_size 不大于 0，请求会返回错误。

## POST /search

POST /search 接收 query 和 top_k，返回 query、retriever 与 results。results 中的每条记录包含 source、chunk_index、text 和 score。source 表示来源文档，chunk_index 是该片段在来源文档中的序号，text 是片段原文；score 在 bm25 模式下是 BM25 分数，在 embedding 模式下是余弦相似度，在 hybrid 模式下是 RRF 融合分数。结果按对应分数从高到低排列；top_k 为 0 或负数时，请求会被校验拒绝。

## POST /ask

POST /ask 接收 question 和 top_k，先检索当前已选索引的 Top-k 片段，再把片段作为上下文交给大语言模型生成回答。系统提示词要求模型只依据检索上下文回答，并用 [source#chunk_index] 标注引用；返回字段包含 answer、citations、contexts。非拒答回答必须包含至少一个与检索结果完全匹配的有效引用；没有引用、引用被编造或检索没有命中时，接口返回“当前知识库没有足够依据回答这个问题。”。未导入文档返回 409，未配置 LLM_API_KEY 返回 503，模型服务失败返回 502。

## POST /agent/run

POST /agent/run 接收 task 和 max_steps，运行有界工具调用循环。可用工具为 search_kb(query, top_k) 和 list_sources()：前者检索当前已选索引并返回片段与分数，后者列出知识库来源文档及片段数。模型可以多步调用工具，返回结果包含 answer、citations、contexts、trace 和 steps。默认 max_steps 为 5，允许 1 到 10；达到最大步数仍没有有效回答时返回步数上限提示。

## 当前限制

当前 API 默认仍使用 BM25 关键词检索；Embedding 和混合检索需要先准备本地模型并调用 /ingest 时显式选择。服务还没有用户登录、权限控制、持久化存储、多轮对话记忆、重排、向量数据库或并发写入保护，因此适合本地实验和学习，不应直接当作生产系统使用。
