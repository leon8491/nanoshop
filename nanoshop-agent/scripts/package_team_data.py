"""Package Kindred data for NanoShop developers. Run with Python 3.11+."""
import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

AGENT = Path(__file__).resolve().parents[1]
SOURCE = "https://github.com/kindred-app/kindred-ecommerce-merchant-deals-dataset"
METADATA = (
    "LICENSE.md", "NOTICE.json", "CITATION.cff", "dataset_card.json",
    "data/schemas/brands.schema.json", "data/schemas/offers.schema.json",
    "data/schemas/data_dictionary.md",
)
TABLES = ("data/jsonl/brands.jsonl", "data/jsonl/offers.jsonl",
          "data/csv/brands.csv", "data/csv/offers.csv")


def sample(root: Path, dest: Path):
    """Select 100 brands with five distinct offers each, keeping the same IDs in both formats."""
    brands = {}
    with (root / TABLES[0]).open(encoding="utf-8") as f:
        for line in f:
            brand = json.loads(line)
            if brand.get("name"):
                brands[brand["brand_id"]] = line
    groups = defaultdict(dict)
    selected = {}
    with (root / TABLES[1]).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            bid = row["brand_id"]
            if bid not in brands or bid in selected or not row.get("redeem_url"):
                continue
            groups[bid].setdefault(row["id"], line)
            if len(groups[bid]) == 5:
                selected[bid] = groups[bid]
                if len(selected) == 100:
                    break
    offers = {k: v for group in selected.values() for k, v in group.items()}
    if len(offers) != 500:
        raise ValueError("Insufficient unique offers")
    for name, lines in [(TABLES[0], (brands[b] for b in selected)), (TABLES[1], offers.values())]:
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            f.writelines(lines)
    expected = {oid: json.loads(line) for oid, line in offers.items()}
    for name, key, wanted in [(TABLES[2], "brand_id", selected), (TABLES[3], "id", offers)]:
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        seen = set()
        with (root / name).open(encoding="utf-8", newline="") as src, path.open(
            "w", encoding="utf-8", newline=""
        ) as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row[key] in wanted:
                    # The same offer ID occurs in multiple countries. Match the entire row.
                    if key == "id":
                        target = expected[row[key]]
                        if row[key] in seen or any(
                            value != (target.get(field) or "") for field, value in row.items()
                        ):
                            continue
                    writer.writerow(row)
                    seen.add(row[key])
                    if key == "id" and len(seen) == len(wanted):
                        break
        if seen != set(wanted):
            raise ValueError(f"Missing sample IDs in {name}")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def package(root, output, snapshot, revision, small):
    name = "nanoshop-dev" if small else "nanoshop-full"
    note = ("开发样本，按源文件顺序选取前 100 个各有至少 5 条带兑换链接优惠的品牌，每个取 5 条。"
            "CSV 重新序列化。仅用于联调。") if small else (
            "完整 Kindred CSV 和 JSONL 原表。eval/eval_offers.jsonl 是 NanoShop 自动生成的评测快照，"
            "不含预测结果。")
    readme = f"""# {name}

{note}

解压到代码仓库外。激活 Python 3.11 环境并进入代码仓库根目录，安装依赖后运行以下命令。
把 /path/to 替换为实际解压位置。首次使用需要下载 all-MiniLM-L6-v2 或使用本地模型缓存。

```bash
python -m pip install -e '.[rag,dev]'
export KINDRED_DATASET_PATH="/path/to/{name}"
cd nanoshop-agent
export RAG_INDEX_DIR="$PWD/.rag_index/{name}"
python scripts/build_rag_index.py --dense-backend {"numpy" if small else "faiss_ivf"}
python scripts/test_rag_search.py --query "discount codes" --top-k 3
```

{"可用 SKIP_BUILD_INDEX=1 MAX_CASES=20 bash scripts/run_eval_pipeline.sh 测试评测流程。" if small else "全量构建需要大内存机器和充足磁盘空间。普通开发请使用 nanoshop-dev。"}
不同数据版本请分别使用空索引目录。详见仓库 nanoshop-agent/TEAM.md。

Source: Global Merchant Dataset by Kindred Soul Ltd - kindred.co, licensed under CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
{SOURCE}/tree/{revision}
来源及展示要求见 LICENSE.md 和 NOTICE.json。展示优惠时保留完整 redeem_url 和查询参数。
"""
    out = output / (name + ".zip")
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        if small:
            sample(root, work)
        files = {p: root / p for p in METADATA}
        files.update({p: (work if small else root) / p for p in TABLES})
        if not small:
            files["eval/eval_offers.jsonl"] = snapshot
        (work / "README.md").write_text(readme, encoding="utf-8")
        files["README.md"] = work / "README.md"
        hashes = []
        with ZipFile(work / out.name, "w", ZIP_DEFLATED, compresslevel=5) as z:
            for rel, path in files.items():
                if path.is_symlink() or not path.is_file():
                    raise ValueError(path)
                with path.open("rb") as f:
                    if f.read(64).startswith(b"version https://git-lfs.github.com/"):
                        raise ValueError(f"Download the Git LFS data first: {path}")
                hashes.append(f"{sha256(path)}  {rel}\n")
                z.write(path, f"{name}/{rel}")
            z.writestr(f"{name}/SHA256SUMS", "".join(hashes))
        (work / out.name).rename(out)
    print(out, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True, type=Path, help="Kindred Git checkout with LFS data")
    parser.add_argument("--output", required=True, type=Path, help="New directory outside the code repo")
    parser.add_argument("--snapshot", type=Path, default=AGENT / "mcp_server/rag_eval/datasets/eval_offers.jsonl")
    args = parser.parse_args()
    root = args.dataset_path.resolve()
    git = ["git", "-C", str(root)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*git, "status", "--porcelain", "--", *TABLES, *METADATA]):
        parser.error("Source data differs from the Kindred checkout")
    if args.output.resolve().is_relative_to(AGENT.parent):
        parser.error("Choose an output directory outside the code repository")
    if not args.snapshot.is_file():
        parser.error(f"Missing evaluation snapshot: {args.snapshot}")
    args.output.mkdir(parents=True, exist_ok=False)
    archives = [package(root, args.output, args.snapshot, revision, small) for small in (True, False)]
    (args.output / "SHA256SUMS").write_text(
        "".join(f"{sha256(p)}  {p.name}\n" for p in archives), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
