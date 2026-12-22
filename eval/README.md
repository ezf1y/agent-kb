# 检索与回答评测集

`questions.json` 包含 17 个问题：13 个事实题、2 个换一种说法的语义题、2 个知识库无法回答的干扰题。文档位于 `../data/docs/`。

每条问题包含：

- `id`：问题编号；
- `question`：交给检索系统或问答系统的问题；
- `category`：事实题、语义改写题或不可回答题；
- `answerable`：当前知识库是否包含答案；
- `expected_sources`：可接受的相关文档名列表，命中任意一个即可视为检索命中；
- `must_include`：参考答案中应出现的关键信息，供后续人工或 LLM 评判参考；
- `reference_answer`：基于给定文档编写的参考答案。

当前 BM25 baseline 可以先统计：

- **Source Hit@1 / Hit@3**：前 1 或前 3 个结果中是否出现任一可接受来源；
- **MRR@3**：第一个命中来源排名的倒数取平均；
- 不可回答题是否返回空结果或低相关片段；
- 语义改写题（q14、q15）的失败案例。

接入 LLM 生成后，再评估回答正确性、是否只依据检索上下文、引用是否支持结论。修改 chunking、分词、Embedding 或提示词后，请使用同一套问题重新记录结果。

运行当前 BM25 评测：

```powershell
..venvScriptspython.exe evalevaluate_retrieval.py
```

结果写入 `eval/results/bm25_baseline.json`，包含汇总指标和每个问题的 Top-k 来源、分数。可用 `--chunk-size`、`--overlap`、`--top-k` 或 `--output` 覆盖默认参数。
