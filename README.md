# GraphRAG 学习项目

一个**用于学习 GraphRAG 概念**的最小可运行实现

---

## 一、核心流程

### 索引阶段（`python main.py ingest`）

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

7 步全部跑完，一篇几千字的文档大约 30~90 秒（取决于 LLM 速度），花费几分钱。

### 查询阶段（`python main.py query "..." --mode ...`）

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
  ↓ 过滤低分（< GLOBAL_MIN_SCORE）
  ↓ Reduce：把高分部分答案拼起来让 LLM 综合
```

不查图、不查向量，只用预生成的社区报告。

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
    Partials --> Filter[过滤 score >= GLOBAL_MIN_SCORE]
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

> 三种模式 LLM 调用次数对比：
> - Local：2 次（1 embedding + 1 chat）
> - Global：N+1 次（N 个社区 Map + 1 Reduce）
> - DRIFT：N+3 次（Global 全过程 + 抽实体 + embedding + 综合）
>
> Local 是默认推荐，Global/DRIFT 只在真正需要全局视角时用。

---

## 二、目录结构

```
.
├── data/
│   ├── chroma/             # 向量库本地持久化（自动创建）
│   └── sample_docs/
│       └── starsea.md      # 用于演示的虚构故事文档
├── tests/                  # 单元测试
│
├── chunking.py             # Markdown 切分
├── community.py            # 社区检测 + LLM 摘要生成
├── config.py               # 配置加载（读 .env）
├── documents.py            # Markdown 读取
├── extract_graph.py        # chunk → 实体关系抽取 prompt
├── graph_store.py          # Neo4j 读写：实体/关系/社区/邻居
├── llm_client.py           # 硅基流动 API 封装
├── main.py                 # CLI 入口
├── models.py               # 数据类：Chunk / Entity / Relation 等
├── pipeline.py             # ingest 编排
├── search.py               # Local / Global / DRIFT 查询
└── vector_store.py         # Chroma 封装（chunks + entities 两套 collection）
```

---

## 三、环境准备

### 依赖

- Python ≥ 3.12
- Neo4j（本地或远程，5.x 即可）
- 硅基流动 API Key（或任何 OpenAI 兼容的服务，改 `llm_client.py` 即可）

### 安装

```bash
uv sync
# 或 pip install -e .
```

### 配置 `.env`

参考 `.env.example` 复制一份：

```bash
cp .env.example .env
```

最少需要改动的几项：

```env
SILICONFLOW_API_KEY=你的_api_key
SILICONFLOW_CHAT_MODEL=你的聊天模型           # 推荐 Qwen2.5-72B 或同等水平
SILICONFLOW_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
NEO4J_PASSWORD=你的_neo4j_密码

DOCS_DIR=data/sample_docs                      # 用项目内置样本
DOC_FILES=starsea.md
```

### 启动 Neo4j

最快的方式：

```bash
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/你的密码 \
  neo4j:5
```

浏览器访问 `http://localhost:7474` 验证。

---

## 四、使用方式

### 1. 入库

```bash
python main.py ingest
```

成功后会看到类似：

```
入库完成: documents=1, chunks=8, extracted_chunks=8, failed_extractions=0,
         communities=4, community_reports=4, entities_vectorized=42
```

可以在 Neo4j Browser 里查看：

```cypher
// 看图结构
MATCH (n) RETURN n LIMIT 200

// 按社区上色（在 Browser UI 里给 Entity 按 community_id 上色）
MATCH (e:Entity) RETURN e.name, e.community_id ORDER BY e.community_id

// 看社区报告
MATCH (c:Community) RETURN c.id, c.title, c.summary
```

### 2. 三种查询模式

```bash
# Local：实体定位
python main.py query "陆向晚是谁？他和林夏什么关系？" --mode local

# Global：全局聚合
python main.py query "这个故事的核心冲突是什么？" --mode global

# DRIFT：全局 + 细节
python main.py query "星海科技为什么会衰败？" --mode drift
```

### 3. 重新入库

如果改了文档内容或抽取 prompt，需要清空旧数据：

```cypher
// 在 Neo4j Browser 执行
MATCH (n) DETACH DELETE n
```

```bash
# 清 Chroma
rm -rf data/chroma

# 重跑 ingest
python main.py ingest
```

---

## 五、配置项详解

| 变量                     | 默认                  | 说明                           |
|------------------------|---------------------|------------------------------|
| `CHUNK_SIZE`           | 1200                | 切分长度。太小关系被切断，太大 LLM 抽取漏      |
| `CHUNK_OVERLAP`        | 150                 | 切分重叠                         |
| `TOP_K`                | 5                   | Local Search 取几个种子实体         |
| `GRAPH_HOPS`           | 1                   | Local/DRIFT 扩展邻居跳数（1~2）      |
| `COMMUNITY_MIN_SIZE`   | 2                   | 小于此规模的社区跳过摘要生成               |
| `GLOBAL_MIN_SCORE`     | 30                  | Global Map 阶段最低相关度评分（0~100）  |
| `EMBEDDING_BATCH_SIZE` | 32                  | embedding 接口的批次大小            |
| `CHROMA_COLLECTION`    | `graphrag_chunks`   | chunk 向量 collection 名        |
| `ENTITY_COLLECTION`    | `graphrag_entities` | 实体向量 collection 名（Local 入口用） |

---

## 六、学习路径建议

如果你是为了学习 GraphRAG 概念，建议按以下顺序读代码：

1. **`models.py`**（10 分钟）—— 看清楚数据有哪些类型，建立心智模型
2. **`extract_graph.py`**（15 分钟）—— 看 LLM 如何把文本抽成实体+关系
3. **`graph_store.py`**（30 分钟）—— 看 Neo4j 里图是怎么组织的（Entity、RELATED_TO、Community 三类节点/关系）
4. **`community.py`**（20 分钟）—— Louvain 怎么用、社区摘要 prompt 怎么写
5. **`search.py`**（45 分钟，最重要）—— Local / Global / DRIFT 三种模式的实现差别
6. **`pipeline.py`**（15 分钟）—— 看 ingest 的步骤编排

跑通三种查询模式后，观察这几个细节会很有收获：

- Local 和 Global 的**上下文构造**完全不同（Local 有结构化卡片 + 原文，Global 只有部分答案）
- DRIFT 实际上是 **Global + Local 的串联**，没有引入新的检索机制，只是流程编排
- 社区报告**只在 index 时生成一次**，查询时直接读 → Global Search 才能秒级响应

---

## 七、设计上的取舍

| 决策    | 选择                     | 为什么                                  |
|-------|------------------------|--------------------------------------|
| 关系类型  | 统一用 `RELATED_TO`，语义放属性 | 避免 LLM 输出任意字符串污染 Neo4j schema        |
| 实体消歧  | 只做 lowercase + 空白归一    | 简单可控，学习目的足够；生产可加向量相似度合并              |
| 社区算法  | Louvain（networkx 内置）   | 零额外依赖；微软用的 Leiden 需要 igraph，价值在层次化社区 |
| 社区层次  | 单层                     | 一篇文档体现不出层次化价值                        |
| 实体向量库 | 单独 collection          | 跟 chunk 向量库隔离，避免互相干扰                 |
| 实体描述  | 不抽取                    | 简化抽取 prompt；实体向量只用 name+type         |
| DRIFT | 简化为一轮                  | 完整迭代版工作量大，一轮已能展示核心思路                 |

---

## 八、常见问题

**Q: ingest 卡住或失败？**

- 看日志里在哪一步卡住。LLM 调用慢是正常的，单 chunk 抽取一般 5~15 秒
- 实体关系抽取阶段单 chunk 失败会自动跳过，看 `failed_extractions` 数

**Q: Local Search 找不到种子实体？**

- 确认 ingest 最后一步 `实体向量化完成: 实体数=X` 数量大于 0
- 在 Neo4j 里 `MATCH (e:Entity) RETURN count(e)` 验证

**Q: Global Search 输出"没有任何社区报告相关"？**

- 检查 `MATCH (c:Community) RETURN c` 是否有结果
- 调低 `GLOBAL_MIN_SCORE`（如 20），让更多社区参与 Reduce

**Q: 社区检测只识别出 1~2 个社区？**

- 文档太短或实体关联过于密集，全图就一个连通分量
- 试试更复杂的文档，或者调整抽取 prompt 提取更细粒度的实体

---

## License

MIT

