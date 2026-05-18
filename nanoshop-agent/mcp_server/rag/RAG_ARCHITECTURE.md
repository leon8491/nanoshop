# RAG 系统架构说明书

本文档描述 `mcp_server/rag/` 模块的完整架构、数据流和各组件职责。

---

## 目录

1. [整体数据流](#1-整体数据流)
2. [模块清单](#2-模块清单)
3. [各模块详解](#3-各模块详解)
   - [config.py — 配置管理](#configpy--配置管理)
   - [schemas.py — 数据模型](#schemaspy--数据模型)
   - [loaders.py — 数据加载](#loaderspy--数据加载)
   - [normalizer.py — 文本规范化](#normalizerpy--文本规范化)
   - [chunking.py — 文档切分](#chunkingpy--文档切分)
   - [embeddings.py — 向量编码](#embeddingspy--向量编码)
   - [vector_store.py — 稠密向量存储](#vector_storepy--稠密向量存储)
   - [sparse_store.py — 稀疏 BM25 存储](#sparse_storepy--稀疏-bm25-存储)
   - [retriever.py — 检索器](#retrieverpy--检索器)
   - [fusion.py — RRF 融合](#fusionpy--rrf-融合)
   - [reranker.py — 重排序](#rerankerpy--重排序)
   - [evidence.py — 证据提取](#evidencepy--证据提取)
   - [service.py — 主服务入口](#servicepy--主服务入口)
   - [indexer.py — 索引构建](#indexerpy--索引构建)
4. [索引文件结构](#4-索引文件结构)
5. [配置与环境变量](#5-配置与环境变量)
6. [依赖清单](#6-依赖清单)

---

## 1. 整体数据流

```
Kindred Dataset (CSV / JSONL)
        │
        ▼
   loaders.py
   load_dataset()
        │  RAGDocument list
        ▼
   chunking.py
   chunk_documents()
        │  RAGChunk list
        ▼
   embeddings.py
   SentenceTransformerEmbeddingProvider
        │  np.ndarray (N, 384)
        ▼
┌───────────────────────────────┐
│  vector_store.py              │  → index.json + embeddings.npy
│  LocalVectorStore             │
└───────────────────────────────┘
┌───────────────────────────────┐
│  sparse_store.py              │  → bm25_chunks.pkl
│  BM25Store                    │
└───────────────────────────────┘
        │
        │  RAGService.search(RAGSearchRequest)
        ▼
┌───────────────────────────────────────────────────┐
│  retriever.py — HybridRetriever                   │
│  ├─ DenseRetriever   (余弦相似度)                  │
│  ├─ SparseRetriever  (BM25 关键词)                │
│  ├─ FieldRetriever   (元数据精确匹配)              │
│  └─ fusion.py — RRF 融合                          │
└───────────────────────────────────────────────────┘
        │  候选结果 (top_k × 2)
        ▼
   reranker.py
   RuleBasedReranker
        │  最终结果 (top_k)
        ▼
   evidence.py
   build_evidence()
        │
        ▼
   RAGSearchResponse
```

---

## 2. 模块清单

| 文件 | 职责 |
|---|---|
| `config.py` | 全局配置，环境变量读取 |
| `schemas.py` | Pydantic 数据模型定义 |
| `loaders.py` | 从 CSV/JSONL 加载 brands 和 offers |
| `normalizer.py` | 文本规范化，raw dict → RAGDocument 转换 |
| `chunking.py` | RAGDocument → RAGChunk 切分 |
| `embeddings.py` | 文本向量编码（sentence-transformers） |
| `vector_store.py` | 稠密向量存储，余弦相似度检索 |
| `sparse_store.py` | BM25 稀疏检索存储 |
| `retriever.py` | Dense / Sparse / Field / Hybrid 检索器 |
| `fusion.py` | Reciprocal Rank Fusion 多路结果融合 |
| `reranker.py` | 基于规则的重排序 |
| `evidence.py` | 从检索结果提取结构化证据 |
| `service.py` | 主服务入口，串联完整 pipeline |
| `indexer.py` | 索引构建与重建 |
| `eval.py` | 离线评测工具（hit@k, precision, recall） |

---

## 3. 各模块详解

### config.py — 配置管理

**核心类：** `RAGConfig`（dataclass）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dataset_path` | `Path` | env `KINDRED_DATASET_PATH` | Kindred 数据集根目录 |
| `index_dir` | `Path` | env `RAG_INDEX_DIR` | 索引持久化目录 |
| `embedding_model` | `str` | `all-MiniLM-L6-v2` | sentence-transformers 模型名 |
| `top_k` | `int` | `10` | 默认检索数量 |
| `chunk_size` | `int` | `512` | 非结构化文档最大 chunk 字符数 |
| `overlap` | `int` | `0` | chunk 重叠字符数（保留字段） |
| `store_type` | `Literal` | `"bm25"` | 向量存储后端（当前仅 numpy 实现） |
| `max_docs` | `int\|None` | `None` | 加载文档数量上限 |

**便捷路径属性：** `brands_jsonl`, `offers_csv`, `bm25_index_path`, `faiss_index_path`, `faiss_chunks_path`

---

### schemas.py — 数据模型

所有模型均为 Pydantic v2。

**RAGDocument** — 原始文档单元

```
doc_id: str          # 唯一 ID，格式：brand_{id} 或 offer_{id}
doc_type: "brand" | "offer"
title: str           # 展示标题
text: str            # 拼接后的可搜索文本
metadata: dict       # 原始字段（brand_name, country_code, redeem_url 等）
```

**RAGChunk** — 切分后的检索单元

```
chunk_id: str        # 格式：{doc_id}::chunk_{index}
doc_id: str          # 父文档 ID
doc_type: "brand" | "offer"
text: str            # chunk 文本
chunk_index: int     # 在文档中的位置
metadata: dict       # 继承自父文档
```

**RAGSearchRequest** — 查询请求

```
query: str
top_k: int = 10
doc_type: "brand" | "offer" | "all" = "all"
filters: dict = {}
```

**RAGSearchResponse** — 查询响应

```
query: str
results: list[RAGSearchResult]
total: int
store_type: str
evidence: list[RAGEvidence]
```

**RAGSearchResult** — 单条结果

```
chunk: RAGChunk
score: float
source_doc: RAGDocument | None
```

**RAGEvidence** — 结构化证据

```
text: str
source: str    # 格式：{doc_type}.{doc_id}.{field}
field: str | None
score: float
```

---

### loaders.py — 数据加载

**主入口：**

```python
load_dataset(
    dataset_path: Path | str,
    limit_brands: int | None = None,
    limit_offers: int | None = None,
) -> list[RAGDocument]
```

优先加载 JSONL 格式（`data/jsonl/brands.jsonl`），回退到 CSV（`data/csv/brands.csv`）。offers 只有 CSV 格式（`data/csv/offers.csv`）。

**数据规模：** ~84,000 brands，~4,000,000 offers。

---

### normalizer.py — 文本规范化

**normalize(text: str) → str**
- Unicode NFKC 规范化
- 转小写
- 合并空白字符

**brand_to_doc(raw: dict) → RAGDocument**
- 文本拼接：`{name} {domains_joined}`
- metadata：`brand_id`, `name`, `logo`, `domains`

**offer_to_doc(row: dict) → RAGDocument**
- 文本拼接：`{brand_name} {summary} {sample_q} {country_code}`
- metadata：`id`, `brand_id`, `brand_name`, `summary`, `redeem_url`, `sample_q`, `country_code`

---

### chunking.py — 文档切分

**chunk_document(doc, max_chars=512, overlap=0) → list[RAGChunk]**

两条路径：

| doc_type | 行为 |
|---|---|
| `offer`, `brand`, `merchant` | 永远产生 1 个 chunk，不截断，完整保留所有字段 |
| 其他类型 | 滑动窗口切分，step = max_chars - overlap |

结构化类型不切分的原因：避免 `brand_name`、`country_code`、`redeem_url` 等字段被截断，也避免不同商户的数据混入同一 chunk。

---

### embeddings.py — 向量编码

**SentenceTransformerEmbeddingProvider**
- 模型：`all-MiniLM-L6-v2`（384 维，L2 归一化）
- 懒加载：首次调用时才加载模型
- `embed_texts(texts) → np.ndarray (N, 384)`
- `embed_query(query) → np.ndarray (384,)`

**SimpleHashEmbeddingProvider**
- 确定性哈希向量，无需下载模型
- 仅用于单元测试

---

### vector_store.py — 稠密向量存储

**LocalVectorStore**（生产使用）

内部存储：
- `_chunks: list[RAGChunk]` — 所有 chunk
- `_embeddings: np.ndarray (N, 384)` — L2 归一化的 float32 向量

核心方法：

```python
add_chunks(chunks, embeddings)          # 追加 chunks 和对应向量
similarity_search(
    query_embedding,                    # 1-D float32，L2 归一化
    top_k=5,
    filters=None,                       # 支持 doc_type / brand / merchant / category
) -> list[tuple[RAGChunk, float]]
save(index_dir)                         # 写 index.json + embeddings.npy
load(index_dir) -> LocalVectorStore     # classmethod，从磁盘恢复
```

相似度计算：`scores = embeddings @ query_vec`（向量已归一化，点积 = 余弦相似度）

过滤：先计算全量相似度，再用 numpy mask 将不匹配的 chunk 分数设为 `-inf`，最后 `argpartition` 取 top-k。

**InMemoryVectorStore**（测试用）
- 词元重叠打分：`|query_tokens ∩ chunk_tokens| / |query_tokens|`
- 无外部依赖

---

### sparse_store.py — 稀疏 BM25 存储

**BM25Store**

使用 `rank_bm25.BM25Plus` 算法。

```python
build(chunks)                           # 全量重建索引
search(query, top_k, filters=None)      # 返回归一化分数 [0, 1]
save(index_dir)                         # 序列化 chunks 到 bm25_chunks.pkl
load(index_dir) -> BM25Store            # classmethod，加载后重建索引
```

注意：BM25 索引本身不序列化，每次 `load()` 从 chunks 重建（速度快，无需存储大文件）。

分词：小写 + 去标点 + 空格分割。

---

### retriever.py — 检索器

**DenseRetriever**
- 调用 `provider.embed_query(query)` 编码查询
- 调用 `store.similarity_search(q_vec, top_k, filters)`

**SparseRetriever**
- 调用 `store.search(query, top_k, filters)`

**FieldRetriever**
- 扫描所有 chunk 的 metadata 字段（`brand_name`, `name`, `merchant`, `category`, `country_code`）
- 打分规则：
  - 精确子串匹配：+1.0
  - 反向子串匹配：+0.8
  - 词元重叠：+0.4 × (重叠数 / 最大词元数)

**HybridRetriever**
- 每个子检索器各取 `top_k × 3` 个候选
- 通过 RRF 融合三路结果
- 多路命中的 chunk 排名更高

---

### fusion.py — RRF 融合

**reciprocal_rank_fusion(result_lists, top_k=10, k=60)**

公式：`score(d) = Σ 1 / (k + rank(d))`

- `k=60` 是标准 RRF 参数，用于平滑高排名的影响
- 同一 chunk 在多个列表中出现时分数累加
- 最终按融合分数降序返回 top_k 结果

---

### reranker.py — 重排序

**RuleBasedReranker**

在 HybridRetriever 结果基础上叠加规则分数：

| 条件 | 加分 |
|---|---|
| 查询含 offer 信号词（deal/discount/coupon 等）且 doc_type=offer | +0.15 |
| 查询含 brand 信号词（brand/company/store 等）且 doc_type=brand | +0.15 |
| chunk metadata 中某字段值在查询中精确出现 | +0.25（每 chunk 最多一次） |

最终按 `原始分数 + 规则加分` 重新排序，取 top_k。

---

### evidence.py — 证据提取

**build_evidence(results) → list[RAGEvidence]**

对每条检索结果提取：
1. chunk.text 作为主要文本证据
2. 关键 metadata 字段作为结构化证据：
   - brand：`domains`, `name`
   - offer：`summary`, `redeem_url`, `brand_name`

证据 source 格式：`{doc_type}.{doc_id}` 或 `{doc_type}.{doc_id}.{field}`

---

### service.py — 主服务入口

**RAGService** — 串联完整 pipeline

**构建方式：**

```python
# 从数据构建（build_rag_index.py 使用）
svc = RAGService.build(chunks, embeddings, config)

# 从磁盘加载（生产推理使用）
svc = RAGService.load(index_dir, config)
```

**查询：**

```python
resp = svc.search(RAGSearchRequest(query="ASOS discount UK", top_k=5))
```

**内部 pipeline：**
1. 解析 `doc_type` 过滤条件
2. `HybridRetriever.search(query, top_k=top_k*2)` — 取双倍候选
3. `RuleBasedReranker.rerank(query, candidates, top_k)` — 精简到 top_k
4. `build_evidence(results)` — 提取证据

---

### indexer.py — 索引构建

**Indexer** 类封装了完整的构建流程：加载数据 → 切分 → 编码 → 存入 store。

生产环境推荐直接使用 `scripts/build_rag_index.py`，它提供更完整的日志和参数控制。

---

## 4. 索引文件结构

构建完成后，`index_dir/` 包含以下文件：

```
index_dir/
├── index.json          # LocalVectorStore：所有 RAGChunk 的 JSON 序列化
├── embeddings.npy      # LocalVectorStore：float32 向量矩阵，shape (N, 384)
└── bm25_chunks.pkl     # BM25Store：chunks 的 pickle 序列化（用于重建 BM25 索引）
```

| 文件 | 大小估算（4M docs） | 说明 |
|---|---|---|
| `index.json` | ~3-5 GB | 每条 chunk 含完整 metadata |
| `embeddings.npy` | ~6 GB | 4M × 384 × 4 bytes |
| `bm25_chunks.pkl` | ~1-2 GB | pickle 序列化的 chunk 列表 |

---

## 5. 配置与环境变量

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `KINDRED_DATASET_PATH` | `/Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset` | 数据集根目录 |
| `RAG_INDEX_DIR` | `~/.nanoshop/rag_index` | 索引目录 |
| `RAG_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | 向量模型 |
| `RAG_TOP_K` | `10` | 默认检索数量 |

---

## 6. 依赖清单

| 包 | 用途 | 必须 |
|---|---|---|
| `pydantic` | 数据模型验证 | 是 |
| `numpy` | 向量计算 | 是 |
| `sentence-transformers` | 文本向量编码 | 是（推理时） |
| `rank-bm25` | BM25 稀疏检索 | 是 |
| `pymilvus` | Milvus 向量数据库 | 否（stub，未实现） |
| `faiss-cpu` | FAISS 向量索引 | 否（预留接口，未实现） |
