# GraphRAG

GraphRAG is a Python reference implementation of graph-based retrieval-augmented generation. It builds a knowledge graph from Markdown documents, stores entities and relationships in Neo4j, and indexes text and entity embeddings in Chroma.

The [sample story](data/sample_docs/starsea.md) follows a fictional technology company from its founding to its acquisition. The three retrieval modes use different evidence to answer questions about the same events.

| Mode | Example question | Evidence |
| --- | --- | --- |
| `local` | Who designed NebulaCore? | Entity neighborhoods, relationships, community summaries, and source passages |
| `global` | What was the central conflict in the story? | Partial answers from the most relevant community reports |
| `drift` | How did the founders’ decisions contribute to the company’s decline? | A global answer supplemented by one round of graph exploration around key entities |

[Quick start](#quick-start) · [Evaluation](#evaluation) · [Indexing and retrieval](#indexing-and-retrieval) · [Configuration](#configuration) · [Design trade-offs](#design-trade-offs)

## Quick start

Use Python 3.12 or later and `uv`. Run the following commands from the repository root to install the locked dependencies and test document splitting, configuration, graph extraction, and retrieval. The unit tests run offline without a Neo4j instance or model credentials.

```bash
uv sync --frozen
uv run --frozen python -m unittest discover -s tests
```

### Configure the database and models

If `.env` does not exist, copy [.env.example](.env.example) to `.env`. Set `SILICONFLOW_API_KEY`, `SILICONFLOW_CHAT_MODEL`, `SILICONFLOW_EMBEDDING_MODEL`, and `NEO4J_PASSWORD`. Place comments on separate lines because the [configuration parser](config.py) treats inline comments as part of the value. Environment variables take precedence over the file.

Use a dedicated Neo4j 5 instance for the sample. To start one with Docker, export `NEO4J_PASSWORD` in your shell with the same value as in `.env`, then run the following command.

```bash
docker run -d --name graphrag-neo4j \
  -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
  -e "NEO4J_AUTH=neo4j/${NEO4J_PASSWORD:?Set NEO4J_PASSWORD first}" neo4j:5
```

The default Neo4j endpoint is `bolt://localhost:7687`. Chroma persists its collections in `data/chroma/`.

> [!NOTE]
> Ingestion, queries, and evaluation send content to the configured external model service and may incur charges. Start with the supplied sample. The story, prompts, and evaluation data are in Chinese. For the English queries below, choose chat and embedding models that support both languages.

### Index the sample and run queries

```bash
uv run --frozen python main.py ingest
uv run --frozen python main.py query "Who designed NebulaCore?" --mode local
uv run --frozen python main.py query "What was the central conflict in the story?" --mode global
uv run --frozen python main.py query "How did the founders' decisions contribute to the company's decline?" --mode drift
```

Check `failed_extractions` in the ingestion summary. The pipeline continues after individual extraction failures, so a completed run can leave gaps in the graph. Inspect entity assignments and reports in [Neo4j Browser](http://localhost:7474) with these Cypher queries.

```cypher
MATCH (e:Entity) RETURN e.name, e.community_id ORDER BY e.community_id;
MATCH (c:Community) RETURN c.id, c.title, c.summary;
```

To index another corpus, set `DOCS_DIR` and provide a comma-separated list of file names in `DOC_FILES`. Set `DOC_FILES=` to include every top-level Markdown file in that directory. For a clean rebuild, use an empty, dedicated Neo4j instance and a new `CHROMA_DIR`. This keeps previous indexes separate and protects unrelated data.

## Evaluation

After indexing the story, install the optional evaluation dependencies and run the [RAGAS evaluator](evaluation.py). The [sample dataset](data/sample_docs/starsea_evalset.jsonl) contains 12 questions. Each record requires `question` and `ground_truth`. The optional `mode` field defaults to `local`.

```bash
uv sync --frozen --extra eval
uv run --frozen --extra eval python main.py evaluate
```

By default, the evaluator uses each record’s assigned mode. The sample assigns eight questions to local search and four to global search. To compare all three modes on the same questions, override the assignment with `--mode`. Evaluation makes additional calls to a judge model. Use `--dataset` with a small subset to check the configuration before a full comparison.

```bash
for mode in local global drift
do
  uv run --frozen --extra eval python main.py evaluate --mode "$mode"
done
```

| Metric | What it measures |
| --- | --- |
| `faithfulness` | The proportion of claims in the answer supported by the retrieved evidence |
| `answer_relevancy` | How closely the answer addresses the question |
| `context_precision` | How highly the retrieval process ranks evidence relevant to the reference answer |
| `context_recall` | How much of the reference answer the retrieved evidence supports |

With `return_contexts=True`, the [search functions](search.py) return the answer and the evidence used for evaluation. Local search returns source passages, graph triples, and community summaries. Global search returns selected partial answers. DRIFT adds summaries of entity neighborhoods to those partial answers.

If retrieval returns no evidence, the evaluator inserts a placeholder so the batch can finish. Inspect those cases separately when interpreting scores. The choice of judge model can also affect the results.

## Indexing and retrieval

### Indexing

The [command-line interface](main.py) invokes the [ingestion pipeline](pipeline.py) in seven stages.

1. [Load the Markdown files](documents.py) and [split them by heading](chunking.py) at levels two through four. Split oversized sections into overlapping chunks.
2. Embed the chunks in batches and write their vectors to the Chroma chunk collection.
3. Store each source passage in a Neo4j `Chunk` node through the [graph store](graph_store.py).
4. [Extract entities and relationships](extract_graph.py) from each chunk with the chat model. Write `Entity` nodes and `RELATED_TO` relationships to Neo4j.
5. Export the entity graph to NetworkX, [detect communities](community.py) with the Louvain algorithm, and write each entity’s `community_id` back to Neo4j.
6. Generate a title, summary, and key findings for each qualifying community. Store the report in a `Community` node.
7. Embed each entity’s name and type and write the vectors to a separate [Chroma collection](vector_store.py).

Changing the extraction model, chunk boundaries, or community settings can change both the graph and the resulting answers.

### Local search

Local search embeds the question and retrieves the nearest seed entities from Chroma. For each seed, it traverses one or two hops in Neo4j. The model receives four groups of evidence covering entities and their neighbors, relationships, community background, and the original passages.

```mermaid
flowchart TD
    Q([Question]) --> Embed["Embed the question<br/>llm_client.embed_text"]
    Embed --> Seeds["Retrieve the top K seed entities<br/>entity_vector_store.search"]
    Seeds --> Graph["Expand each seed in Neo4j<br/>graph_store.get_entity_neighborhood"]
    Graph --> Reports["Look up reports by community ID<br/>graph_store.get_community_report"]
    Graph --> Chunks["Retrieve source passages by chunk ID<br/>graph_store.get_chunks_by_ids"]
    Graph --> Context["Assemble the four evidence groups<br/>_build_local_context"]
    Reports --> Context
    Chunks --> Context
    Context --> LLM["Generate the answer<br/>llm_client.chat"]
    LLM --> Answer([Answer])
```

### Global search

Global search uses the community reports stored in Neo4j. It requires no query embedding. During the map phase, the model scores each report and drafts a partial answer. The reduce phase combines up to ten of the highest-scoring responses by default.

```mermaid
flowchart TD
    Q([Question]) --> Reports["Read all community reports<br/>graph_store.list_community_reports"]
    Reports --> Map["Score each report and draft a partial answer<br/>_map_one_report"]
    Map --> Filter{"Any nonempty answers at or above<br/>GLOBAL_MIN_SCORE?"}
    Filter -->|No| None([No relevant community report])
    Filter -->|Yes| Rank["Rank by descending score<br/>Keep up to max_reports_in_reduce"]
    Rank --> Reduce["Synthesize the selected answers<br/>llm_client.chat"]
    Reduce --> Answer([Answer])
```

### Single-pass DRIFT search

This implementation performs one round of local exploration after a complete global search. The model selects two to four entity names from the preliminary answer. The search combines those names with the original question, retrieves candidate entities, and matches names by normalized equality or substring. The final model call combines the preliminary answer with details from the matched neighborhoods.

```mermaid
flowchart TD
    Q([Question]) --> Global["Run global search<br/>global_search"]
    Global --> Initial["Preliminary answer"]
    Initial --> Names["Identify key entities<br/>_extract_key_entities"]
    Q --> Names
    Names --> Embed["Embed the names and question"]
    Embed --> Seeds["Retrieve candidate entities<br/>entity_vector_store.search"]
    Seeds --> Match["Match each name to a candidate<br/>_match_entity_by_name"]
    Match --> Graph["Expand matching entities<br/>graph_store.get_entity_neighborhood"]
    Graph --> Details["Summarize each neighborhood<br/>_format_neighborhood_brief"]
    Details --> Final["Combine the global answer and local evidence<br/>llm_client.chat"]
    Initial --> Final
    Q --> Final
    Final --> Answer([Answer])
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `CHUNK_SIZE` | `1200` | Maximum chunk length in characters. Short chunks can separate related facts. Long chunks can make entities harder to extract. |
| `CHUNK_OVERLAP` | `150` | Number of characters shared by adjacent chunks when splitting oversized sections. Must be smaller than `CHUNK_SIZE`. |
| `TOP_K` | `5` | Number of seed entities for local search and upper limit on the number of neighborhoods retained by DRIFT. |
| `GRAPH_HOPS` | `1` | Neighborhood depth for local and DRIFT search, limited to one or two hops. |
| `COMMUNITY_MIN_SIZE` | `2` | Minimum number of entities required to generate a community report. |
| `GLOBAL_MIN_SCORE` | `30` | Minimum relevance score on a scale of 0 to 100 for retaining a partial answer. |
| `EMBEDDING_BATCH_SIZE` | `32` | Number of texts per embedding request during ingestion. |
| `CHROMA_COLLECTION` | `graphrag_chunks` | Chroma collection for source chunk embeddings. |
| `ENTITY_COLLECTION` | `graphrag_entities` | Chroma collection for entity embeddings. |
| `EVAL_DATASET_PATH` | `data/sample_docs/starsea_evalset.jsonl` | Path to the evaluation dataset. |
| `EVAL_CHAT_MODEL` | `SILICONFLOW_CHAT_MODEL` | Model that judges answers and evidence. Leave empty to reuse the configured chat model. |
| `EVAL_MAX_WORKERS` | `2` | Concurrent RAGAS workers. Reduce this value if the service rate-limits requests. |

## Design trade-offs

| Decision | Rationale and limitations |
| --- | --- |
| Relationship schema | A single `RELATED_TO` type stores the relationship semantics in properties. This keeps model-generated labels out of the Neo4j schema. |
| Entity resolution | Normalization lowercases names and collapses whitespace. Aliases and spelling variants may remain separate entities. |
| Community detection | NetworkX provides the Louvain implementation. A single partition keeps the sample graph easy to inspect and omits hierarchical summaries. |
| Entity indexing | Separate collections keep entity and passage retrieval independent. Entity embeddings use only the name and type, so they carry no descriptive context. |
| DRIFT search | A single round makes it possible to trace how the global answer guides local retrieval. The implementation has no iterative follow-up or evidence sufficiency check. |
