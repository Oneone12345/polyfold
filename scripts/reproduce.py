"""一键复现：下载数据 → 训练 → 基线 → 汇总。

用法：
    python -m scripts.reproduce              # 完整流程（含预训练，约 25 分钟 CPU）
    python -m scripts.reproduce --fast       # 跳过预训练与物理正则，约 8 分钟
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request

RAW = "data/raw"
GH = "https://ghfast.top/https://raw.githubusercontent.com"

FILES = {
    "polybench_Tg.csv": f"{GH}/rlearsch/PolymerBenchmark2026/main/data/polybench_Tg.csv",
    "PI1M_v2.csv": f"{GH}/RUIMINMA1996/PI1M/master/PI1M_v2.csv",
}


def ensure_data(need_pi1m: bool) -> None:
    os.makedirs(RAW, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(RAW, name)
        if os.path.exists(path) and os.path.getsize(path) > 1024:
            print(f"  跳过已存在：{name}")
            continue
        if name == "PI1M_v2.csv" and not need_pi1m:
            print("  跳过 PI1M（--fast 模式）")
            continue
        print(f"  下载 {name} …")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            print(f"  失败：{e}\n  请手动下载后放到 {path}")
            if name == "polybench_Tg.csv":
                raise SystemExit("缺少主数据集，无法继续")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="跳过预训练与物理正则")
    args = ap.parse_args()

    print("[1/4] 数据")
    ensure_data(need_pi1m=not args.fast)

    if not args.fast:
        print("[2/4] 自监督预训练")
        os.system(
            f'"{__import__("sys").executable}" -m polyfold.pretrain --rows 15000 --epochs 4 --out checkpoints/pretrained.pt'
        )
        print("[3/4] 下游训练（预训练 + 物理正则）")
        os.system(
            f'"{__import__("sys").executable}" -m polyfold.train_real --epochs 60 '
            f"--init checkpoints/pretrained.pt --physics 0.3 --out checkpoints/model.pt "
            f"--report reports/real_metrics.json"
        )
    else:
        print("[2/4] 跳过预训练")
        print("[3/4] 下游训练（从头，无物理正则）")
        os.system(
            f'"{__import__("sys").executable}" -m polyfold.train_real --epochs 60 '
            f"--out checkpoints/model.pt --report reports/real_metrics.json"
        )

    print("[4/4] 经典基线")
    os.system(f'"{__import__("sys").executable}" -m polyfold.baseline')

    print("\n=== 汇总 ===")
    gnn = json.load(open("reports/real_metrics.json", encoding="utf-8"))["test"]["mae"]
    base = json.load(open("reports/baseline_classic.json", encoding="utf-8"))
    print(f"PolyFold GNN : {gnn:.2f} K")
    for k, v in base["models"].items():
        print(f"{k:22s}: {v['mae']:.2f} K")
    print(f"训练集中位数基线: {base['baseline_median_mae']:.2f} K")


if __name__ == "__main__":
    main()
