# RAG Evaluation — 操作手册

本文档记录 nanoshop-agent RAG 评测系统的完整使用流程，供日常参考。

---

## 目录

1. [项目结构](#1-项目结构)
2. [数据路径](#2-数据路径)
3. [快速开始（一键脚本）](#3-快速开始一键脚本)
4. [分步操作](#4-分步操作)
   - [Step 0：构建 RAG 索引](#step-0构建-rag-索引)
   - [Step 1：生成评测集](#step-1生成评测集)
   - [Step 2：跑 RAG 预测](#step-2跑-rag-预测)
   - [Step 3：打分 + 生成报告](#step-3打分--生成报告)
5. [多实验对比](#5-多实验对比)
6. [输出文件说明](#6-输出文件说明)
7. [指标说明](#7-指标说明)
8. [常见问题](#8-常见问题)
9. [参数速查表](#9-参数速查表)

---

## 1. 项目结构

```
nanoshop-agent/
├── scripts/
│   ├── build_rag_index.py          # 构建 RAG 索引
│   └── run_eval_pipeline.sh        # 一键评测脚本
├── mcp_server/rag_eval/
│   ├── cli.py                      # 命令行入口
│   ├── dataset_builder.py          # 生成 EvalCase
│   ├── adapter.py                  # RAG 适配器
│   ├── runner.py                   # 执行预测
│   ├── metrics.py                  # 计算指标
│   ├── report.py                   # 生成报告和图表
│   ├── experiments.py              # 多实验对比
│   ├── datasets/                   # 评测集存放目录
│   └── outputs/                    # 输出目录
```

---

## 2. 数据路径

| 文件 | 路径 |
|---|---|
| brands JSONL | `/Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset/data/jsonl/brands.jsonl` |
| offers JSONL | `/Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset/data/jsonl/offers.jsonl` |
| brands CSV | `/Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset/data/csv/brands.csv` |
| offers CSV | `/Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset/data/csv/offers.csv` |

数据规模：~84,000 brands，~4,000,000 offers。

---

## 3. 快速开始（一键脚本）

```bash
cd /Users/zhangyiyan/githubproject/nanobot/nanoshop-agent

# 默认参数：采样 500 offers，评测 200 cases，top_k=10
bash scripts/run_eval_pipeline.sh
```

**自定义参数：**

```bash
# 更大规模评测
MAX_OFFERS=2000 MAX_CASES=1000 TOP_K=10 bash scripts/run_eval_pipeline.sh

# 已有索引，跳过 index build
SKIP_BUILD_INDEX=1 MAX_CASES=500 bash scripts/run_eval_pipeline.sh

# 指定实验名称
EXPERIMENT_NAME=my_experiment bash scripts/run_eval_pipeline.sh
```

脚本完成后，报告在：
```
mcp_server/rag_eval/outputs/current_score/
```

---

## 4. 分步操作

所有命令在 `nanoshop-agent/` 目录下执行。

### Step 0：构建 RAG 索引

**首次使用或数据更新后需要执行。**

```bash
python scripts/build_rag_index.py \
  --brands-path /Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset/data/jsonl/brands.jsonl \
  --offers-path /Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset/data/jsonl/offers.jsonl \
  --output-dir  .rag_index
```

索引构建时间较长（取决于数据量），完成后 `.rag_index/` 目录会持久化，后续评测直接复用。

---

### Step 1：生成评测集

从 brands + offers 数据自动生成 5 种任务类型的 `EvalCase`：

```bash
python -m mcp_server.rag_eval.cli build-dataset \
  --brands-path /Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset/data/jsonl/brands.jsonl \
  --offers-path /Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset/data/jsonl/offers.jsonl \
  --output-path mcp_server/rag_eval/datasets/eval_offers.jsonl \
  --max-offers  500 \
  --seed        42
```

**参数说明：**

| 参数 | 说明 | 默认 |
|---|---|---|
| `--max-offers` | 采样的 offer 数量上限 | 全量（~400万，建议限制） |
| `--max-brands` | 采样的 brand 数量上限 | 全量 |
| `--seed` | 随机种子，保证可复现 | 42 |

**输出示例：**
```
Building dataset from brands.jsonl + offers.jsonl …
  1240 cases written to mcp_server/rag_eval/datasets/eval_offers.jsonl
    brand_lookup: 180
    domain_to_brand: 320
    offer_brand_lookup: 180
    offer_domain_lookup: 320
    offer_exact_lookup: 240
```

**5 种任务类型：**

| task_type | 描述 |
|---|---|
| `offer_exact_lookup` | 按品牌 + 国家查找特定 offer |
| `offer_brand_lookup` | 查找某品牌的所有 offer |
| `offer_domain_lookup` | 通过域名查找 offer |
| `brand_lookup` | 按名称查找品牌 |
| `domain_to_brand` | 通过域名识别品牌 |

---

### Step 2：跑 RAG 预测

```bash
python -m mcp_server.rag_eval.cli run \
  --dataset-path    mcp_server/rag_eval/datasets/eval_offers.jsonl \
  --output-path     mcp_server/rag_eval/outputs/predictions_current.jsonl \
  --index-dir       .rag_index \
  --experiment-name current_hybrid_rrf_rule \
  --top-k           10 \
  --max-cases       200
```

**参数说明：**

| 参数 | 说明 | 默认 |
|---|---|---|
| `--top-k` | 每条 query 检索的结果数 | 10 |
| `--max-cases` | 评测的 case 数量上限 | 全量 |
| `--doc-type` | 强制指定 doc_type（`offer`/`brand`/`all`） | 自动 |
| `--experiment-name` | 实验标签，写入每条预测记录 | 必填 |

**断点续跑：** 预测是增量写入的。中断后重新执行同一命令，已完成的 `eval_id` 会自动跳过。

**输出示例：**
```
Loaded 1240 cases from eval_offers.jsonl
  Skipping 150 already-evaluated cases (resume).
Running evaluation (top_k=10, experiment=current_hybrid_rrf_rule) …
  50 predictions written to predictions_current.jsonl
  2 errors recorded (see 'error' field in predictions JSONL)
```

---

### Step 3：打分 + 生成报告

```bash
python -m mcp_server.rag_eval.cli score \
  --dataset-path     mcp_server/rag_eval/datasets/eval_offers.jsonl \
  --predictions-path mcp_server/rag_eval/outputs/predictions_current.jsonl \
  --output-dir       mcp_server/rag_eval/outputs/current_score
```

**终端输出示例：**
```
========================================================
  Overall
    cases       : 200  (errors: 2)
    hit@1       : 0.7200   ndcg@1 : 0.7200   mrr@1 : 0.7200
    hit@5       : 0.8900   ndcg@5 : 0.8123   mrr@5 : 0.7841
    hit@10      : 0.9200   ndcg@10: 0.8341   mrr@10: 0.7923
    evidence_hit: 0.8650
    latency     : mean 42.3 ms  p95 98.1 ms

  By task type (hit@10)
    brand_lookup                   0.9500  (n=40)
    domain_to_brand                0.9100  (n=60)
    offer_brand_lookup             0.9300  (n=40)
    offer_domain_lookup            0.8800  (n=60)
    offer_exact_lookup             0.9400  (n=40)
========================================================
```

---

## 5. 多实验对比

对比不同配置（top_k、doc_type 等）时使用。

**第一步：写配置文件**

```bash
cat > mcp_server/rag_eval/outputs/experiments/config.json << 'EOF'
{
  "dataset_path": "mcp_server/rag_eval/datasets/eval_offers.jsonl",
  "output_dir":   "mcp_server/rag_eval/outputs/experiments",
  "index_dir":    ".rag_index",
  "max_cases":    200,
  "experiments": [
    {
      "name":     "top5",
      "top_k":    5,
      "doc_type": null,
      "filters":  {}
    },
    {
      "name":     "top10",
      "top_k":    10,
      "doc_type": null,
      "filters":  {}
    },
    {
      "name":     "offer_only_top10",
      "top_k":    10,
      "doc_type": "offer",
      "filters":  {}
    }
  ]
}
EOF
```

**第二步：运行对比**

```bash
python -m mcp_server.rag_eval.cli compare \
  --config mcp_server/rag_eval/outputs/experiments/config.json
```

**输出目录结构：**
```
mcp_server/rag_eval/outputs/experiments/
├── top5/
│   ├── predictions.jsonl
│   └── report/
│       ├── summary.json
│       ├── summary.md
│       └── *.png
├── top10/
│   ├── predictions.jsonl
│   └── report/
├── offer_only_top10/
│   ├── predictions.jsonl
│   └── report/
├── comparison.csv          ← 所有实验横向对比表
├── comparison.md
├── comparison_metrics.png  ← 检索指标对比柱状图
└── comparison_latency.png  ← 延迟对比柱状图
```

`compare` 命令支持断点续跑：已完成的实验预测文件不会重新生成。

---

## 6. 输出文件说明

### 单次评测输出（`score` 命令）

| 文件 | 内容 |
|---|---|
| `summary.json` | 全量指标 + 按 task_type 分组，JSON 格式 |
| `summary.csv` | 同上，CSV 格式（overall 行 + 各 task_type 行） |
| `summary.md` | 可读的 Markdown 报告，含两张表格 |
| `per_case_metrics.jsonl` | 每条 case 的详细指标，含 hit@k、ndcg@k 等 |
| `metrics_bar.png` | hit@1/3/5/10、recall@10、mrr@10、ndcg@10 柱状图 |
| `task_type_breakdown.png` | 各 task_type 的 hit@10 |
| `evidence_metrics_bar.png` | evidence 字段匹配率（brand_name、country_code 等） |
| `latency_hist.png` | 成功 case 的延迟分布直方图 |

### 多实验对比输出（`compare` 命令）

| 文件 | 内容 |
|---|---|
| `comparison.csv` | 每个实验一行，12 个对比指标列 |
| `comparison.md` | 同上，Markdown 表格 |
| `comparison_metrics.png` | 检索 + evidence 指标分组柱状图 |
| `comparison_latency.png` | mean/p95 延迟分组柱状图 |

---

## 7. 指标说明

### 检索指标（k = 1, 3, 5, 10）

| 指标 | 含义 |
|---|---|
| `hit@k` | top-k 中有任意一条命中 gold ID，则为 1，否则为 0 |
| `recall@k` | top-k 中找到的 gold ID 占全部 gold ID 的比例 |
| `precision@k` | top-k 中相关结果的比例 |
| `mrr@k` | 第一条相关结果的排名倒数（Mean Reciprocal Rank） |
| `ndcg@k` | 归一化折损累积增益，考虑排名位置 |
| `doc_type_accuracy@k` | top-k 中 doc_type 与预期一致的比例 |

### Evidence 指标

| 指标 | 含义 |
|---|---|
| `evidence_hit` | 任意 evidence 条目命中 gold ID |
| `evidence_offer_id_match` | evidence 包含正确的 offer_id |
| `evidence_brand_id_match` | evidence 包含正确的 brand_id |
| `evidence_brand_name_match` | evidence 的 brand_name 与预期一致 |
| `evidence_country_code_match` | evidence 的 country_code 与预期一致 |
| `evidence_domain_match` | evidence 的 domains 包含预期域名 |
| `evidence_has_summary` | 任意 evidence 有非空 summary |
| `evidence_has_redeem_url` | 任意 evidence 有非空 redeem_url |

### 运行时指标

| 指标 | 含义 |
|---|---|
| `mean_latency_ms` | 平均延迟（毫秒） |
| `p50_latency_ms` | 中位延迟 |
| `p95_latency_ms` | 95 分位延迟 |
| `error_rate` | 出错 case 的比例 |

---

## 8. 常见问题

**Q: 索引已存在，不想重新构建怎么办？**

```bash
SKIP_BUILD_INDEX=1 bash scripts/run_eval_pipeline.sh
```

或直接跳过 Step 0，从 Step 1 开始执行。

---

**Q: 预测跑到一半中断了怎么办？**

直接重新执行 `run` 命令，已完成的 `eval_id` 会自动跳过，从断点继续。

---

**Q: 4M offers 全量评测太慢，怎么快速验证？**

先用小规模验证流程：

```bash
# 只采样 100 offers，评测 50 cases
python -m mcp_server.rag_eval.cli build-dataset \
  --brands-path .../brands.jsonl \
  --offers-path .../offers.jsonl \
  --output-path mcp_server/rag_eval/datasets/eval_small.jsonl \
  --max-offers 100

python -m mcp_server.rag_eval.cli run \
  --dataset-path mcp_server/rag_eval/datasets/eval_small.jsonl \
  --output-path  mcp_server/rag_eval/outputs/predictions_small.jsonl \
  --index-dir    .rag_index \
  --experiment-name smoke_test \
  --top-k 10 \
  --max-cases 50
```

---

**Q: 图表没有生成怎么办？**

确认 matplotlib 已安装：

```bash
conda run -n nanobot311 pip install matplotlib
```

图表生成失败不会中断报告生成，其他文件（JSON/CSV/MD）仍会正常输出。

---

**Q: 如何查看某条 case 的详细指标？**

```bash
# 查看 per_case_metrics.jsonl 中某条记录
python -c "
from mcp_server.rag_eval.schemas import load_jsonl
records = load_jsonl('mcp_server/rag_eval/outputs/current_score/per_case_metrics.jsonl')
# 找 hit@1=0 的失败 case
failed = [r for r in records if r.get('hit@1', 1) == 0.0 and not r.get('error')]
for r in failed[:5]:
    print(r['eval_id'], r['task_type'], r['query'])
"
```

---

**Q: 如何对比两次实验的指标差异？**

使用 `compare` 命令（见第 5 节），或直接对比两个 `summary.json`：

```bash
python -c "
import json
a = json.load(open('outputs/exp_a/report/summary.json'))['overall']
b = json.load(open('outputs/exp_b/report/summary.json'))['overall']
for k in ['hit@1','hit@10','mrr@10','ndcg@10','evidence_hit']:
    diff = b.get(k,0) - a.get(k,0)
    print(f'{k:25s}  a={a.get(k,0):.4f}  b={b.get(k,0):.4f}  diff={diff:+.4f}')
"
```

---

## 9. 参数速查表

### `build-dataset`

| 参数 | 类型 | 说明 |
|---|---|---|
| `--brands-path` | path | brands JSONL 或 CSV 路径 |
| `--offers-path` | path | offers JSONL 或 CSV 路径 |
| `--output-path` | path | 输出 EvalCase JSONL 路径 |
| `--max-offers` | int | 采样 offer 数量上限 |
| `--max-brands` | int | 采样 brand 数量上限 |
| `--seed` | int | 随机种子（默认 42） |

### `run`

| 参数 | 类型 | 说明 |
|---|---|---|
| `--dataset-path` | path | EvalCase JSONL 路径 |
| `--output-path` | path | 输出 EvalPrediction JSONL 路径 |
| `--index-dir` | path | RAG 索引目录 |
| `--experiment-name` | str | 实验标签 |
| `--top-k` | int | 检索结果数（默认 10） |
| `--doc-type` | str | 强制 doc_type：`offer`/`brand`/`all` |
| `--max-cases` | int | 评测 case 数量上限 |

### `score`

| 参数 | 类型 | 说明 |
|---|---|---|
| `--dataset-path` | path | EvalCase JSONL 路径 |
| `--predictions-path` | path | EvalPrediction JSONL 路径 |
| `--output-dir` | path | 报告输出目录 |

### `compare`

| 参数 | 类型 | 说明 |
|---|---|---|
| `--config` | path | 实验配置 JSON 文件路径 |

### 脚本环境变量（`run_eval_pipeline.sh`）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `MAX_OFFERS` | 500 | 采样 offer 数量 |
| `MAX_BRANDS` | （无限制） | 采样 brand 数量 |
| `SEED` | 42 | 随机种子 |
| `TOP_K` | 10 | 检索结果数 |
| `MAX_CASES` | 200 | 评测 case 数量 |
| `EXPERIMENT_NAME` | `current_hybrid_rrf_rule` | 实验标签 |
| `SKIP_BUILD_INDEX` | 0 | 设为 1 跳过索引构建 |
