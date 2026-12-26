# NanoShop 团队开发指南

日常开发用 `nanoshop-dev.zip`。负责大规模检索和评测的同学再取 `nanoshop-full.zip`。两个包分别解压，放在 Git 仓库外。无需同时下载。若收到的是总包，先解压总包，再按需选择其中的 ZIP。

| 去向 | 内容 | 使用方式 |
|---|---|---|
| GitHub | nanobot 框架、`nanoshop-agent/` 源码、MCP、提示词、脚本、测试、依赖、文档、校验清单 | 从 `master` 创建功能分支，提交 PR |
| GitHub 小样例 | `data/products.jsonl` 30 条商品、`eval/rag_queries.jsonl` 12 条查询 | 随代码维护，和 Kindred 语料分开 |
| 开发包 | 100 个品牌，每个 5 条优惠，CSV 与 JSONL 对应 | 本地联调、改代码、跑通评测 |
| 全量包 | 84,637 条品牌、4,021,673 条优惠记录，另有 317,888 条自动生成的评测用例 | 共享盘按版本保存，解压约 4.16 GB，索引另计 |
| 各机器本地 | 索引、模型缓存、日志、预测、逐条指标、个人配置、密钥 | 不提交，不随数据包分发 |

## 从零跑通开发样本

从团队仓库克隆代码。以下示例适用于 macOS 或 Linux，代码仓库和收到的压缩包放在同一父目录。若已有仓库，直接在仓库根目录开始环境安装。

```bash
git clone --branch master https://github.com/leon8491/nanoshop.git
cd nanoshop
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[rag,dev]'
```

在仓库根目录执行。校验成功应显示 `nanoshop-dev.zip: OK`。Linux 可用 `sha256sum -c` 替换 `shasum -a 256 -c`。

```bash
grep '  nanoshop-dev.zip$' nanoshop-agent/data/SHA256SUMS | (cd .. && shasum -a 256 -c -)
unzip ../nanoshop-dev.zip -d ..
export KINDRED_DATASET_PATH="$(cd ../nanoshop-dev && pwd)"
export RAG_INDEX_DIR="$PWD/nanoshop-agent/.rag_index/nanoshop-dev"
cd nanoshop-agent
python -m pytest -q tests mcp_server/rag_eval/tests
MAX_CASES=20 bash scripts/run_eval_pipeline.sh
python scripts/test_rag_search.py --query "discount codes" --top-k 3
```

首次建索引需下载 `all-MiniLM-L6-v2` 或使用已有模型缓存。无须配置聊天模型密钥。脚本会加载 600 条文档，在 `mcp_server/rag_eval/outputs/run.*/score/summary.md` 中检查 `n cases` 为 20、`n errors` 为 0。再次运行可加 `SKIP_BUILD_INDEX=1`。新终端需重新激活环境和设置路径。

这 20 条只验证流程，来自生成文件的开头，不能代表全量质量。每次评测使用独立输出目录，按同一份 `cases.jsonl` 预测和计分。比较算法时固定语料、模型、用例、top-k 和随机种子，在 PR 中附代码版本、数据校验值、用例数量、错误数、命中率和延迟。

## 接入 nanobot

仅开发 RAG 可跳过这一步。要调用购物工具，将下面的 `nanoshop` 条目合并到本机 `~/.nanobot/config.json` 的 `tools.mcpServers` 下，三个路径都换成本机绝对路径。保留已有配置，各自配置模型凭据。从仓库根目录运行 `bash start_agent.sh`。

```json
{
  "nanoshop": {
    "command": "/path/to/nanoshop/.venv/bin/python",
    "args": ["/path/to/nanoshop/nanoshop-agent/mcp_server/server.py"],
    "env": {"RAG_INDEX_DIR": "/path/to/nanoshop/nanoshop-agent/.rag_index/nanoshop-dev"}
  }
}
```

## 单独更新语料或评测集

全量包包含原始语料和评测集。如果只更新其中一项，可使用拆分版 `nanoshop-raw.zip` 或 `nanoshop-eval.zip`。两者分别解压到仓库外，按包内 SHA256SUMS 校验。使用拆分版时，将下方的 `KINDRED_DATASET_PATH` 指向 `nanoshop-raw`，`EVAL_DATASET_PATH` 指向 `nanoshop-eval/eval/eval_offers.jsonl`。已有对应索引时可直接运行评测。

## 全量检索与评测

在内存和磁盘充足的机器上执行。建库会在内存中处理数百万文档、向量和 BM25 数据。普通开发机优先使用开发包。更换数据或模型时使用新的空索引目录，避免不同后端或版本的文件混用。

```bash
# 从仓库根目录开始，先激活环境
grep '  nanoshop-full.zip$' nanoshop-agent/data/SHA256SUMS | (cd .. && shasum -a 256 -c -)
unzip ../nanoshop-full.zip -d ..
export KINDRED_DATASET_PATH="$(cd ../nanoshop-full && pwd)"
export RAG_INDEX_DIR="$PWD/nanoshop-agent/.rag_index/nanoshop-full"
export EVAL_DATASET_PATH="$KINDRED_DATASET_PATH/eval/eval_offers.jsonl"
cd nanoshop-agent
python scripts/build_rag_index.py --dense-backend faiss_ivf
SKIP_BUILD_INDEX=1 MAX_CASES=200 bash scripts/run_eval_pipeline.sh
```

全量包保留原始 CSV、JSONL、数据字典与许可。建索引读取 `brands.jsonl` 和 `offers.csv`，生成评测集读取两份 JSONL。优惠 ID 可能跨国家重复，抽样时同时核对国家和兑换链接。评测快照由项目生成，未做人工标注。使用开发包时请取消全量包专用的 `EVAL_DATASET_PATH`。

## 协作与更新

- 建议将 `master` 作为团队集成分支。成员基于最新版本执行 `git switch -c feat/功能名`，每次 PR 聚焦一个改动，由另一人检查测试和复现步骤。
- 数据维护者将压缩包和 `SHA256SUMS` 放在同一版本目录，仓库只同步 [校验清单](data/SHA256SUMS) 和变更说明。不要覆盖旧版本。
- 源数据为 [Kindred 快照 f8ef43d](https://github.com/kindred-app/kindred-ecommerce-merchant-deals-dataset/tree/f8ef43deec79d0a20a70036158a24d0d51fd01a1)。来自 Kindred Soul Ltd，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。样本按源顺序选取有足够优惠的品牌，重新序列化 CSV。保留包内的许可和署名，展示优惠时按 NOTICE.json 保留完整 redeem_url 及参数。
- 重新打包需准备已下载 Git LFS 实体文件的 Kindred 仓库和指定的评测快照。以下命令从代码仓库根目录运行，输出至新目录。重新打包会改变压缩包校验值。

```bash
python nanoshop-agent/scripts/package_team_data.py \
  --dataset-path ../kindred-ecommerce-merchant-deals-dataset \
  --snapshot nanoshop-agent/mcp_server/rag_eval/datasets/eval_offers.jsonl \
  --output ../nanoshop-share-next
```
