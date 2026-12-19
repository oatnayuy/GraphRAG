# GraphRAG

同一篇故事里，“陆向晚是谁？”和“星海科技为什么衰败？”需要不同的证据。这个 Python 学习项目用 [一篇虚构故事](data/sample_docs/starsea.md) 演示如何把 Markdown 转成知识图谱，再分别从实体、社区和两者的组合中找答案。

| 查询方式 | 适合的问题 | 证据来源 |
| --- | --- | --- |
| `local` | 某个人、组织或产品与谁有关？ | Chroma 定位种子实体，Neo4j 展开邻居和关系并回查原文 |
| `global` | 哪些事件推动了整个故事？ | 逐份读取社区报告，筛选相关回答再汇总 |
| `drift` | 如何把全局原因定位到具体的人和事？ | 先做全局检索，再围绕关键实体展开一轮局部检索 |

[运行示例](#运行示例) · [评测检索质量](#评测检索质量) · [建图与检索流程](#建图与检索流程) · [常用配置](#常用配置)

## 运行示例

使用 Python 3.12 或更高版本和 uv。先运行离线单元测试，检查切分、配置、实体抽取和检索逻辑。单元测试不需要 Neo4j 或模型密钥。

```bash
uv sync --frozen
uv run --frozen python -m unittest discover -s tests
```

### 配置数据库和模型

首次运行时将 [.env.example](.env.example) 复制为 `.env`，已有配置时保留原文件。填写 `SILICONFLOW_API_KEY`、`SILICONFLOW_CHAT_MODEL`、`SILICONFLOW_EMBEDDING_MODEL` 和 `NEO4J_PASSWORD`。请把注释放在单独一行，配置读取器会保留值末尾的文字。

可以使用已有的 Neo4j 5 实验实例。若使用 Docker，在终端中将 `NEO4J_PASSWORD` 设为与 `.env` 一致的密码，然后执行以下命令。

```bash
docker run -d --name graphrag-neo4j \
  -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
  -e "NEO4J_AUTH=neo4j/${NEO4J_PASSWORD:?请先设置数据库密码}" neo4j:5
```

默认通过 `bolt://localhost:7687` 连接 Neo4j，向量保存在 `data/chroma/`。入库、问答和评测都会调用配置的外部模型服务，首次运行建议使用自带样本。

### 入库和提问

```bash
uv run --frozen python main.py ingest
uv run --frozen python main.py query "陆向晚是谁？他和林夏有什么关系？" --mode local
uv run --frozen python main.py query "这个故事的核心冲突是什么？" --mode global
uv run --frozen python main.py query "星海科技为什么会衰败？" --mode drift
```

在 [Neo4j Browser](http://localhost:7474) 运行以下查询，可以检查实体归属和社区报告。

```cypher
MATCH (e:Entity) RETURN e.name, e.community_id ORDER BY e.community_id;
MATCH (c:Community) RETURN c.id, c.title, c.summary;
```

切换文档时，调整 `DOCS_DIR` 和 `DOC_FILES`。需要从头建图时，建议使用独立的空 Neo4j 实例并更换 `CHROMA_DIR`，避免旧索引影响结果或误删其他数据。

## 评测检索质量

入库后可以运行 [RAGAS 评测](evaluation.py)。[示例集](data/sample_docs/starsea_evalset.jsonl) 包含 12 道题，每条记录需要 `question` 和 `ground_truth`，可选的 `mode` 默认为 `local`。

```bash
uv sync --frozen --extra eval
uv run --frozen --extra eval python main.py evaluate
```

默认按每道题的模式运行。要在同一题集上比较三种模式，可执行以下命令。评测会额外调用裁判模型，建议先用 `--dataset` 指定一个小样本文件。

```bash
for mode in local global drift
do
  uv run --frozen --extra eval python main.py evaluate --mode "$mode"
done
```

| 指标 | 检查内容 |
| --- | --- |
| `faithfulness` | 回答中的断言有多少能从检索证据中得到支持 |
| `answer_relevancy` | 回答与问题的相关性 |
| `context_precision` | 与参考答案相关的证据是否排在前面 |
| `context_recall` | 参考答案中的信息有多少能由检索证据覆盖 |

[检索代码](search.py) 在 `return_contexts=True` 时同时返回回答和证据。证据可以来自原文、图谱三元组或社区摘要。没有召回内容时，评测器会放入一条空结果提示，分析分数时应单独检查这些样本。

## 代码导读

从 [命令入口](main.py) 进入 [入库流程](pipeline.py)，依次查看 [文档切分](chunking.py)、[实体与关系抽取](extract_graph.py)、[图存储](graph_store.py)、[社区划分](community.py) 和 [向量存储](vector_store.py)。检索时可以对照下面的流程图阅读 [三种搜索实现](search.py)。

## 建图与检索流程

### 索引阶段

```
原始 Markdown
     ↓ 切分
   chunks
     ↓ embedding → Chroma (chunks collection)
     ↓ 写入 Neo4j Chunk 节点
     ↓ LLM 抽取实体 + 关系 → Neo4j Entity + RELATED_TO
     ↓ 导出实体图到 networkx → Louvain 社区检测 → 写回 community_id
     ↓ 遍历社区 → LLM 生成 title/summary/key_findings → Neo4j Community
     ↓ 实体名 + 类型 → embedding → Chroma (entities collection)
   完成
```

实体和关系由模型抽取。更换模型、切分方式或社区参数后，图结构与回答可能变化。

### 查询阶段

#### Local Search（本地搜索）

适合**实体相关的具体问题**：

```
问题
  ↓ embedding → 实体向量库检索 top-K 种子实体
  ↓ 对每个种子拉 1~2 跳邻居 + 相关三元组
  ↓ 查所属社区摘要作为背景
  ↓ 反查关系涉及的原文 chunk
  ↓ 组装"实体卡 + 关系 + 社区摘要 + 原文"四区上下文
  ↓ LLM 生成答案
```

详细流程（标注了对应代码位置）：

```mermaid
flowchart TD
    Q([问题<br/>main.py --mode local])
    Q --> Embed[问题向量化<br/>llm_client.embed_text]
    Embed --> SearchE[查实体向量库<br/>entity_vector_store.search<br/>top_k 种子实体]
    SearchE --> Seeds[seeds: EntityRecord 列表<br/>例: 陆向晚, 林夏, 周屿]
    Seeds --> LoopS{对每个种子}
    LoopS --> GetN[拉邻居 + 关系 + chunk_ids<br/>graph_store.get_entity_neighborhood<br/>1~2 跳]
GetN --> LoopS

LoopS -- 全部完成 --> Nbhds[neighborhoods 集合]

Nbhds --> ExtractCid[收集所属 community_id]
ExtractCid --> GetReport[拉社区报告<br/>graph_store.get_community_report]
GetReport --> Reports[community_reports]

Nbhds --> ExtractCh[收集所有 chunk_ids]
ExtractCh --> GetChunks[反查原文<br/>graph_store.get_chunks_by_ids]
GetChunks --> Chunks[chunks]

Nbhds --> Build[组装四区上下文<br/>search.py: _build_local_context]
Reports --> Build
Chunks --> Build

Build --> Ctx[context:<br/>种子实体与邻居<br/>+ 实体间关系<br/>+ 相关社区背景<br/>+ 原文证据]

Ctx --> LLM[LLM 生成答案<br/>llm_client.chat]
LLM --> Ans([最终答案])

style Q fill: #e1f5ff
style Ans fill:#d4edda
style Embed fill: #fff3cd
style LLM fill: #fff3cd
```

#### Global Search（全局搜索）

适合**全局聚合、主题性问题**——Map-Reduce 范式：

```
问题
  ↓ 取所有社区报告
  ↓ Map：让 LLM 对每份报告评分 + 写部分答案
  ↓ 过滤低于 GLOBAL_MIN_SCORE 的答案
  ↓ Reduce：把高分部分答案拼起来让 LLM 综合
```

查询只读取 Neo4j 里预先生成的社区报告，无需实时计算问题向量。

详细流程：

```mermaid
flowchart TD
    Q([问题<br/>main.py --mode global])
    Q --> List[拉所有社区报告<br/>graph_store.list_community_reports]
    List --> Reports[community_reports]
    Reports --> LoopMap{Map: 对每份报告}
    LoopMap --> MapCall[LLM 评分 + 写部分答案<br/>search.py: _map_one_report<br/>返回 score 0-100, partial_answer]
    MapCall --> LoopMap
    LoopMap -- 全部完成 --> Partials[partial_answers 集合]
    Partials --> Filter[保留达到评分阈值的答案]
    Filter --> Sort[按 score 降序]
    Sort --> TopN[取前 max_reports_in_reduce 个]
    TopN --> Concat[拼成 reduce 输入文本]
    Concat --> Reduce[Reduce: LLM 综合<br/>llm_client.chat]
    Reduce --> Ans([最终答案])
    Filter -. 没有任何报告达标 .-> NoMatch([输出: 无相关社区])
    style Q fill: #e1f5ff
    style Ans fill: #d4edda
    style MapCall fill: #fff3cd
    style Reduce fill: #fff3cd
    style NoMatch fill: #f8d7da
```

#### DRIFT Search（漂移搜索，简化版）

介于 Local 和 Global 之间，**先粗后细**：

```
问题
  ↓ Global Search → 全局视角的初步答案
  ↓ LLM 从初步答案中抽出关键实体
  ↓ 对每个关键实体做 Local Search → 细节
  ↓ LLM 综合"全局答案 + 局部细节" → 最终答案
```

完整版 DRIFT 是迭代式的，这里只做一轮。

详细流程（注意它内部完整跑了一次 Global Search）：

```mermaid
flowchart TD
    Q([问题<br/>main.py --mode drift])
    Q --> Stage1[阶段 1: Global Search]
    Stage1 --> GS[复用 global_search<br/>所有社区 Map-Reduce]
    GS --> GAns[global_answer<br/>全局视角初步答案]
    GAns --> Stage2[阶段 2: 抽关键实体]
    Q --> Stage2
    Stage2 --> ExtractKey[LLM 从 global_answer 抽实体<br/>search.py: _extract_key_entities<br/>2~4 个最值得深挖的实体]
ExtractKey --> KeyNames[key_entity_names<br/>例: 陆向晚, NebulaCore]

KeyNames --> EmbedQ[问题 + 关键实体名向量化]
EmbedQ --> SearchE[查实体向量库<br/>entity_vector_store.search]
SearchE --> Candidates[candidate_seeds]

Candidates --> Match{对每个 key_name}
KeyNames --> Match
Match --> Fuzzy[模糊匹配到 candidate<br/>search.py: _match_entity_by_name]
Fuzzy --> GetN[拉邻居<br/>graph_store.get_entity_neighborhood]
GetN --> Brief[格式化为简短描述<br/>_format_neighborhood_brief]
Brief --> Match

Match -- 全部完成 --> Details[local_findings<br/>关键实体的局部细节]

Stage3[阶段 3: 综合]
GAns --> Stage3
Details --> Stage3
Q --> Stage3
Stage3 --> Final[LLM 综合全局答案+局部细节<br/>llm_client.chat]
Final --> Ans([最终答案])

style Q fill: #e1f5ff
style Ans fill: #d4edda
style ExtractKey fill: #fff3cd
style EmbedQ fill: #fff3cd
style Final fill: #fff3cd
style GS fill: #cfe2ff
```

## 常用配置

| 变量                     | 默认                  | 说明                           |
|------------------------|---------------------|------------------------------|
| `CHUNK_SIZE`           | 1200                | 切分长度。过短可能切断关系，过长可能遗漏实体      |
| `CHUNK_OVERLAP`        | 150                 | 切分重叠                         |
| `TOP_K`                | 5                   | Local Search 取几个种子实体         |
| `GRAPH_HOPS`           | 1                   | Local/DRIFT 扩展邻居跳数（1~2）      |
| `COMMUNITY_MIN_SIZE`   | 2                   | 小于此规模的社区跳过摘要生成               |
| `GLOBAL_MIN_SCORE`     | 30                  | Global Map 阶段最低相关度评分（0~100）  |
| `EMBEDDING_BATCH_SIZE` | 32                  | embedding 接口的批次大小            |
| `CHROMA_COLLECTION`    | `graphrag_chunks`   | chunk 向量 collection 名        |
| `ENTITY_COLLECTION`    | `graphrag_entities` | 实体向量 collection 名（Local 入口用） |
| `EVAL_DATASET_PATH`    | `data/sample_docs/starsea_evalset.jsonl` | RAGAS 评估集路径 |
| `EVAL_CHAT_MODEL`      | 复用 chat 模型       | RAGAS 裁判模型，建议用较强模型        |
| `EVAL_MAX_WORKERS`     | 2                   | RAGAS 并发数，限流时调小            |

---

## 设计取舍

| 决策    | 选择                     | 为什么                                  |
|-------|------------------------|--------------------------------------|
| 关系类型  | 统一用 `RELATED_TO`，语义放属性 | 避免 LLM 输出任意字符串污染 Neo4j schema        |
| 实体消歧  | 只做 lowercase + 空白归一    | 简单可控，学习目的足够；生产可加向量相似度合并              |
| 社区算法  | Louvain（networkx 内置）   | 直接使用 NetworkX 内置算法 |
| 社区层次  | 单层                     | 一篇文档体现不出层次化价值                        |
| 实体向量库 | 单独 collection          | 跟 chunk 向量库隔离，避免互相干扰                 |
| 实体描述  | 不抽取                    | 简化抽取 prompt；实体向量只用 name+type         |
| DRIFT | 简化为一轮                  | 完整迭代版工作量大，一轮已能展示核心思路                 |
