"""
Read nuPlan closed-loop simulation metrics and append them to TrajTokenizer results.

This mirrors DiffusionPlanner/read_eval_results.py, but writes to:
    TrajTokenizer/eval_results/all_results.csv

Usage:
    python part_b/task5_sim/eval.py --tag seq_head_ddp
    python part_b/task5_sim/eval.py --exp_dir <sim_exp_dir> --tag seq_head_ddp
    python part_b/task5_sim/eval.py --base_dir <nuplan_exp_exp_dir> --tag seq_head_ddp
"""

import argparse
import glob
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


TT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_CSV = TT_ROOT / "experiments" / "closed_loop_results.csv"
DEFAULT_NUPLAN_EXP_ROOT = os.environ.get(
    "NUPLAN_EXP_ROOT", str(TT_ROOT / "nuplan_exp"))
DEFAULT_BASE_DIR = os.path.join(DEFAULT_NUPLAN_EXP_ROOT, "exp")

# Same metrics and CSV schema as DiffusionPlanner/read_eval_results.py.
METRICS = [
    ("Score", None),
    ("Collisions", "no_ego_at_fault_collisions"),
    ("TTC", "time_to_collision_within_bound"),
    ("Drivable", "drivable_area_compliance"),
    ("Comfort", "ego_is_comfortable"),
    ("Progress", "ego_progress_along_expert_route"),
    ("Direction", "driving_direction_compliance"),
    ("Making", "ego_is_making_progress"),
    ("SpeedLimit", "speed_limit_compliance"),
]

CSV_COLUMNS = [
    "tag",
    "timestamp",
    "Score",
    "Collisions",
    "TTC",
    "Drivable",
    "Comfort",
    "Progress",
    "Direction",
    "Making",
    "SpeedLimit",
]


def find_latest_exp_dir(base_dir: str) -> str:
    dirs = glob.glob(os.path.join(base_dir, "**", "aggregator_metric"), recursive=True)
    if not dirs:
        raise FileNotFoundError(f"在 {base_dir} 下找不到 aggregator_metric 目录")
    dirs.sort(key=os.path.getmtime, reverse=True)
    return os.path.dirname(dirs[0])


def read_aggregator(exp_dir: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(exp_dir, "aggregator_metric", "*.parquet"))
    if not files:
        raise FileNotFoundError(f"找不到 aggregator parquet：{exp_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def extract_metrics(agg_df: pd.DataFrame) -> dict:
    result = {label: float("nan") for label, _ in METRICS}

    final = agg_df[agg_df["scenario"].astype(str).str.strip() == "final_score"]
    if final.empty:
        return result

    row = final.iloc[0]

    if "score" in final.columns and pd.notna(row["score"]):
        result["Score"] = round(float(row["score"]) * 100, 2)

    for label, col in METRICS[1:]:
        if col in final.columns and pd.notna(row[col]):
            result[label] = round(float(row[col]) * 100, 2)

    return result


def append_results(csv_path: Path, tag: str, timestamp: str, metrics: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    new_row = pd.DataFrame(
        [{
            "tag": tag,
            "timestamp": timestamp,
            **metrics,
        }],
        columns=CSV_COLUMNS,
    )

    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        for col in CSV_COLUMNS:
            if col not in existing.columns:
                existing[col] = float("nan")
        combined = pd.concat([existing[CSV_COLUMNS], new_row], ignore_index=True)
    else:
        combined = new_row

    combined.to_csv(csv_path, index=False)


def print_metrics(tag: str, timestamp: str, metrics: dict) -> None:
    print("\n" + "=" * 50)
    print(f"  实验: {tag}    时间: {timestamp}")
    print("=" * 50)
    print(f"  {'指标':<12} {'得分 (%)':>10}")
    print(f"  {'-' * 12} {'-' * 10}")
    for label, _ in METRICS:
        value = metrics[label]
        value_str = f"{value:10.2f}" if value == value else f"{'NaN':>10}"
        print(f"  {label:<12} {value_str}")
    print("=" * 50)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", type=str, default=None, help="直接指定评估结果目录")
    parser.add_argument(
        "--base_dir",
        type=str,
        default=DEFAULT_BASE_DIR,
        help="自动搜索最新结果的根目录",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=str(DEFAULT_OUTPUT_CSV),
        help="追加写入的 CSV 文件",
    )
    parser.add_argument("--tag", type=str, required=True, help="实验标签，如 seq_head_ddp")
    args = parser.parse_args()

    if args.exp_dir:
        exp_dir = args.exp_dir
    else:
        print(f"自动搜索最新结果（{args.base_dir}）...")
        exp_dir = find_latest_exp_dir(args.base_dir)
        print(f"找到：{exp_dir}")

    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    metrics = extract_metrics(read_aggregator(exp_dir))

    print_metrics(args.tag, timestamp, metrics)
    append_results(Path(args.output_csv), args.tag, timestamp, metrics)
    print(f"\n结果已追加到：{args.output_csv}")


if __name__ == "__main__":
    main()
