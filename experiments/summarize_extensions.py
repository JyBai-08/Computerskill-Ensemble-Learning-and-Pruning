"""Summarize the paired classification experiments and the fusion pilot."""

import argparse
import json
from pathlib import Path

import pandas as pd


def summarize_brier(root):
    path = root / "brier"
    scores = pd.read_csv(path / "scores.csv")
    joined = scores.merge(scores[scores.method == "brier"], on=["dataset", "seed", "k"], suffixes=("", "_brier"))
    joined = joined[joined.method != "brier"].copy()
    for metric in ("accuracy", "balanced_accuracy", "brier"):
        joined[f"delta_{metric}"] = joined[f"{metric}_brier"] - joined[metric]
    # The sign is evaluated after rounding numerical noise from equal vote shares.
    joined["brier_win"] = joined.delta_brier.round(12) < 0
    joined["brier_tie"] = joined.delta_brier.round(12) == 0
    paired = joined.groupby(["dataset", "k", "method"]).agg(
        n=("seed", "size"), mean_accuracy_delta=("delta_accuracy", "mean"),
        sd_accuracy_delta=("delta_accuracy", "std"),
        mean_balanced_accuracy_delta=("delta_balanced_accuracy", "mean"),
        mean_brier_delta=("delta_brier", "mean"), sd_brier_delta=("delta_brier", "std"),
        brier_wins=("brier_win", "sum"), brier_ties=("brier_tie", "sum"),
    )
    paired.to_csv(path / "paired_summary.csv")

    timing = path / "timings.csv"
    if timing.is_file():
        medians = pd.read_csv(timing).groupby(["dataset", "seed", "k", "method"]).seconds.median().unstack()
        medians["speedup"] = medians.direct_selection / medians.greedy_brier
        medians.to_csv(path / "timings_paired.csv")
        medians.groupby(["dataset", "k"]).median().to_csv(path / "timings_summary.csv")


def summarize_pools(root):
    path = root / "tree_pools"
    scores = pd.read_csv(path / "scores.csv")
    metrics = ["accuracy", "balanced_accuracy", "brier", "mean_member_accuracy", "joint_error", "joint_error_excess"]
    scores.groupby(["dataset", "depth", "pool", "method"])[metrics].agg(["mean", "std"]).to_csv(path / "summary.csv")
    keys = ["dataset", "seed", "depth", "method"]
    scores = scores.set_index([*keys, "pool"])[metrics].unstack("pool")
    delta = scores.xs("mixed", axis=1, level="pool") - scores.xs("cart", axis=1, level="pool")
    delta.to_csv(path / "paired_mixed_minus_cart.csv")
    delta.groupby(["dataset", "depth", "method"]).agg(["mean", "std"]).to_csv(path / "paired_summary.csv")


def summarize_fusion(root):
    path = root / "fusion"
    rows = pd.read_csv(path / "outputs.csv")
    rows["within_40_words"] = rows["within_40_words"].astype(int)
    grouped = rows.groupby("method")
    summary = grouped.agg(n=("id", "size"), median_words=("words", "median"),
                          within_40_words=("within_40_words", "sum"), median_process_seconds=("process_seconds", "median"))
    scores_path = path / "review_scores.csv"
    if scores_path.is_file():
        facts = json.loads(Path(__file__).with_name("fusion_facts.json").read_text(encoding="utf-8"))
        scores = pd.read_csv(scores_path, keep_default_na=False)
        scored = rows.merge(scores, on="blind_id", validate="one_to_one")
        if len(scored) != len(rows):
            raise ValueError("Review sheet does not cover all pilot outputs")
        scored["fact_total"] = scored.id.map(lambda uid: len(facts[uid]))
        scored["fact_count"] = scored.covered_fact_numbers.astype(str).str.split().map(len)
        scored["coverage"] = scored.fact_count / scored.fact_total
        scored.to_csv(path / "scored_outputs.csv", index=False)
        by_method = scored.groupby("method").agg(mean_coverage=("coverage", "mean"),
                                                  unsupported_claims=("unsupported_claims", "sum"))
        summary = summary.join(by_method)
        paired = scored.pivot(index="id", columns="method", values="fact_count")
        d = paired.fuse_3 - paired.select_3
        print(f"Fusion vs. selection: {(d > 0).sum()} more, {(d == 0).sum()} equal, {(d < 0).sum()} fewer source facts")
    summary.to_csv(path / "summary.csv", na_rep="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/extensions"))
    args = parser.parse_args()
    summarize_brier(args.root)
    summarize_pools(args.root)
    summarize_fusion(args.root)


if __name__ == "__main__":
    main()
