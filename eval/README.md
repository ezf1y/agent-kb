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
./.venv/Scripts/python.exe eval/evaluate_retrieval.py
```

结果写入 `eval/results/bm25_baseline.json`，包含汇总指标和每个问题的 Top-k 来源、分数。可用 `--chunk-size`、`--overlap`、`--top-k` 或 `--output` 覆盖默认参数。

运行本地 Embedding 检索评测：

```powershell
./.venv/Scripts/python.exe eval/evaluate_embedding.py --local-files-only
```

结果写入 `eval/results/embedding_bge_small_zh.json`。更新项目说明文档后的 17 题基线：BM25 Hit@1=0.8667、MRR@3=0.9222；Embedding Hit@1=0.9333、MRR@3=0.9556；两者 Hit@3 均为 1.0，且都不能可靠拒答 q16/q17。

运行混合检索评测：

```powershell
./.venv/Scripts/python.exe eval/evaluate_hybrid.py --local-files-only
```

结果写入 `eval/results/hybrid_rrf.json`。当前小评测集上 RRF 与单独 Embedding 指标相同（Hit@1=0.9333、Hit@3=1.0、MRR@3=0.9556），没有额外提升；保留结果用于后续更大语料和重排实验的对照。

## 如何解读结果

- `rank = 1`：Top-1 命中，既算 Hit@1 也计入 MRR。
- `rank = 3`：Top-1 未命中，但在 `top_k=3` 下仍然算 Hit@3，只是排名质量较差，不能称为检索失败。当前 q03、q15 属于这种情况：返回片段包含答案，但前面有分数更高的相关 API 文档片段。
- 不可回答题（q16、q17）在 `returned_chunks` 中仍有片段，属于检索阶段的假阳性：BM25 只根据关键词重合返回结果，无法判断片段是否足以支持答案。
- 因此 Hit@1 衡量“第一个结果是否靠谱”，Hit@3 衡量“前三个里有没有可用材料”，MRR 衡量正确材料排得靠不靠前。三者需要结合使用。
