# nanoshop-agent

购物搜索与推荐 MCP server，基于 FastMCP 暴露工具供 nanobot 调用。

包含两个独立功能：
1. **本地商品检索**（`data/products.jsonl`）— 中文购物意图解析 + 规则过滤 + 评分排序
2. **RAG v2 电商检索**（Kindred 数据集）— dense + sparse + field hybrid retrieval，接入 MCP `rag_search` 工具

---

## 目录结构

```
nanoshop-agent/
├── data/
│   └── products.jsonl              # 本地商品数据（显示器、耳机、键盘等）
├── eval/
│   └── rag_queries.jsonl           # RAG 评估查询集（12 条带标注）
├── mcp_server/
│   ├── schemas.py                  # 购物意图 Pydantic 模型
│   ├── server.py                   # FastMCP server（7 个工具）
│   ├── tools/
│   │   ├── intent.py               # 中文购物查询解析
│   │   ├── retrieval.py            # 本地商品检索 + rag_search_impl
│   │   ├── product.py              # 批量商品详情查询
│   │   ├── ranking.py              # 多维度评分排序（evidence-grounded）
│   │   └── verifier.py             # 推荐验证（7 项结构化检查）
│   └── rag/                        # RAG v2 模块
│       ├── config.py               # 数据集路径 / 索引目录配置
│       ├── schemas.py              # RAGDocument / RAGChunk / RAGSearchResult / RAGEvidence
│       ├── normalizer.py           # 文本规范化 + brand_to_doc / offer_to_doc
│       ├── loaders.py              # 加载 brands.jsonl 和 offers.csv
│       ├── chunking.py             # 文档分块（chunk_id 格式：{doc_id}::chunk_{i}）
│       ├── embeddings.py           # BaseEmbeddingProvider / SentenceTransformerEmbeddingProvider
│       ├── vector_store.py         # LocalVectorStore（cosine sim）+ MilvusVectorStore stub
│       ├── sparse_store.py         # BM25Store（BM25Plus）
│       ├── retriever.py            # DenseRetriever / SparseRetriever / FieldRetriever / HybridRetriever
│       ├── fusion.py               # Reciprocal Rank Fusion (RRF)
│       ├── reranker.py             # RuleBasedReranker / CrossEncoderReranker stub
│       ├── evidence.py             # build_evidence — 结构化证据输出
│       ├── service.py              # RAGService（build / load / save / search）
│       └── eval.py                 # 离线评估工具（EvalQuery / EvalReport）
├── scripts/
│   ├── build_rag_index.py          # 构建并持久化 RAG 索引
│   ├── test_rag_search.py          # 单条查询交互测试
│   └── eval_rag.py                 # 批量评估脚本
├── prompts/
│   └── shopping_system.md          # Agent 系统提示词
└── tests/                          # pytest 测试（130 个）
```

---

## 依赖安装

在 `nanobot311` conda 环境中安装额外依赖：

```bash
pip install rank-bm25==0.2.2
pip install sentence-transformers==5.5.0
pip install faiss-cpu==1.13.2   # 可选，FAISS 接口预留
pip install "numpy<2"           # 需要 numpy<2 以兼容 PyTorch 2.2
```

---

## RAG v2 快速上手

### 1. 设置数据集路径

```bash
export KINDRED_DATASET_PATH=/path/to/kindred-ecommerce-merchant-deals-dataset
```

数据集目录结构：
```
kindred-ecommerce-merchant-deals-dataset/
├── data/
│   ├── jsonl/brands.jsonl      # 84,637 品牌（brand_id, name, domains[]）
│   └── csv/offers.csv          # 4,021,723 优惠（id, brand_id, summary, redeem_url, ...）
```

### 2. 构建索引

```bash
cd nanoshop-agent

# 完整数据集
python scripts/build_rag_index.py

# 快速 smoke test（各取 100 条）
python scripts/build_rag_index.py --max-docs 100 --index-dir /tmp/rag_test

# 自定义参数
python scripts/build_rag_index.py \
    --dataset-path $KINDRED_DATASET_PATH \
    --index-dir .rag_index \
    --embedding-model all-MiniLM-L6-v2 \
    --max-chars 512
```

构建完成后 `index-dir` 中会生成：
```
.rag_index/
├── index.json          # LocalVectorStore chunk 列表
├── embeddings.npy      # dense 向量（float32, shape: N×384）
└── bm25_chunks.pkl     # BM25Store chunk 列表
```

### 3. 测试检索

```bash
python scripts/test_rag_search.py --query "nike discount offers"
python scripts/test_rag_search.py --query "ASOS fashion UK" --doc-type offer --top-k 3
python scripts/test_rag_search.py --query "brand merchant domains" --doc-type brand

# 使用自定义索引目录
RAG_INDEX_DIR=/tmp/rag_test python scripts/test_rag_search.py --query "discount codes"
```

### 4. 批量评估

```bash
python scripts/eval_rag.py --index-dir /tmp/rag_test --top-k 5
python scripts/eval_rag.py --verbose   # 显示每条 query 的 top-3 结果
```

---

## MCP 工具

| 工具 | 说明 |
|------|------|
| `parse_shopping_intent` | 解析中文购物查询为结构化意图 |
| `search_products` | 从本地商品库检索候选商品 |
| `get_product_detail` | 批量获取商品详情 |
| `rank_products` | 多维度评分排序，每条理由绑定数据来源 |
| `verify_recommendation` | 7 项结构化验证（预算、规格、排除项等） |
| `explain_recommendation` | 合并 rank + verify 输出 evidence report |
| `rag_search` | **RAG v2**：hybrid 检索 Kindred 电商数据集 |

### rag_search 参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `query` | str | 必填 | 自然语言查询 |
| `top_k` | int | 5 | 返回结果数 |
| `doc_type` | str | "all" | "brand" / "offer" / "all" |
| `filters` | dict | None | 元数据过滤，如 `{"brand": "ASOS"}` |

### rag_search 返回格式

```json
{
  "query": "nike discount offers",
  "total": 5,
  "results": [
    {
      "chunk_id": "abc123::chunk_0",
      "doc_id": "abc123",
      "doc_type": "offer",
      "text": "Merchant: Nike Offer: 20% off running shoes",
      "score": 0.8542,
      "metadata": {
        "brand_name": "Nike",
        "summary": "20% off running shoes",
        "redeem_url": "https://nike.com/deal",
        "country_code": "US"
      }
    }
  ],
  "evidence": [
    {
      "text": "Merchant: Nike Offer: 20% off running shoes",
      "source": "offer.abc123",
      "field": "text",
      "score": 0.8542
    },
    {
      "text": "20% off running shoes",
      "source": "offer.abc123.summary",
      "field": "summary",
      "score": 0.8542
    }
  ]
}
```

索引不存在时返回：
```json
{"error": "RAG index not found. Run scripts/build_rag_index.py first."}
```

---

## 启动 MCP Server

```bash
conda run -n nanobot311 python mcp_server/server.py
```

nanobot `~/.nanobot/config.json` 中已注册为 stdio MCP server（名称：`nanoshop`）。

RAG 索引目录通过环境变量指定（默认 `nanoshop-agent/.rag_index`）：

```bash
RAG_INDEX_DIR=/path/to/rag_index conda run -n nanobot311 python mcp_server/server.py
```

---

## RAG v2 架构说明

### 检索流程

```
query
  ├── DenseRetriever   → LocalVectorStore (cosine similarity, all-MiniLM-L6-v2)
  ├── SparseRetriever  → BM25Store (BM25Plus keyword matching)
  └── FieldRetriever   → metadata exact/prefix match (brand_name, category, ...)
          ↓
    RRF fusion (Reciprocal Rank Fusion, k=60)
          ↓
    RuleBasedReranker  (offer/brand signal boost + field match boost)
          ↓
    build_evidence     → RAGEvidence list (text + source + field)
```

### 当前实现状态

| 组件 | 状态 |
|------|------|
| LocalVectorStore | 默认 dense store，numpy cosine sim，save/load |
| BM25Store | BM25Plus，save/load |
| HybridRetriever | dense + sparse + field + RRF |
| RuleBasedReranker | 轻量规则重排 |
| SentenceTransformerEmbeddingProvider | all-MiniLM-L6-v2，lazy load |
| MilvusVectorStore | stub only，后续扩展 |
| CrossEncoderReranker | stub only，后续扩展 |
| FaissStore | 接口预留，未实现 |

### 设计约束

- **不修改 `nanobot/` 源码** — 所有开发在 `nanoshop-agent/` 内
- **不引入 LangGraph** — RAG 模块为纯 Python，无 agent 框架依赖
- **不引入 FastAPI / app/** — 通过 MCP server 暴露，无独立 HTTP 服务
- **不使用 LLM 生成事实** — 所有推荐理由绑定原始数据 evidence

---

## 运行测试

```bash
cd nanoshop-agent
conda run -n nanobot311 python -m pytest tests/ -v
```

当前测试覆盖：130 个测试，覆盖 loaders、normalizer、chunking、vector_store、sparse_store、retriever、fusion、reranker、evidence、service、rag_search tool。
