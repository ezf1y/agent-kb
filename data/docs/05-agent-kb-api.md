# agent-kb API 使用说明

## 服务概览

agent-kb 是一个代码优先的知识库 RAG 实验项目，目前使用 FastAPI 提供 HTTP 接口，使用纯 Python 的 BM25 作为第一版检索 baseline。当前数据只保存在进程内存中，还没有接入 Embedding 模型、向量数据库或大语言模型生成回答。服务启动后可以访问 /docs 查看交互式接口文档，访问 /health 检查服务状态。

## POST /ingest

POST /ingest 用于导入文档片段并建立检索索引。请求体包含 documents、chunk_size 和 overlap；每个 document 都有 source 和 text 字段。服务会按 chunk_size 和 overlap 调用文档入库管线，生成带 source、chunk_index、text 的片段列表，并用它重新创建 BM25 索引。每次调用 /ingest 都会替换当前进程中的旧索引；索引只存在内存里，服务重启后需要重新导入。如果 overlap 大于等于 chunk_size 或 chunk_size 不大于 0，请求会返回错误。

## POST /search

POST /search 接收 query 和 top_k，返回 query 与 results。results 中的每条记录包含 source、chunk_index、text 和 score。source 表示来源文档，chunk_index 是该片段在来源文档中的序号，text 是片段原文，score 是 BM25 分数。只有分数大于 0 的片段会被返回，结果按分数从高到低排列。top_k 为 0 或负数时，请求会被校验拒绝。

## 当前限制

目前的检索是关键词检索，不理解同义表达；服务也没有用户登录、权限控制、持久化存储或并发写入保护，因此适合本地实验和学习，不应直接当作生产系统使用。
