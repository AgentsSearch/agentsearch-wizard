#!/usr/bin/env python3
"""Entry point for the AgentSearch evaluation framework."""
from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from eval_framework.calibration import CalibrationEvaluator
from eval_framework.data_loader import load_dataset
from eval_framework.ground_truth import GroundTruthJudge
from eval_framework.ranking_metrics import RankingEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the AgentSearch evaluation pipeline.",
    )
    parser.add_argument(
        "data_file",
        type=Path,
        help="Path to the ranked-agent dataset JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval_output"),
        help="Directory for evaluation outputs (default: eval_output).",
    )
    parser.add_argument(
        "--judge-model",
        default="claude-opus-4-6",
        help="Judge model id (default: claude-opus-4-6, the model behind the March 2026 labels).",
    )
    parser.add_argument(
        "--judge-blind-to-probes",
        action="store_true",
        help="Hide probe outcomes from the judge and use _grade_cache_blind.json.",
    )
    parser.add_argument(
        "--judge-blind-prompt",
        choices=["neutral", "original"],
        default="neutral",
        help="With --judge-blind-to-probes: 'neutral' drops probe criteria from the rubric; "
             "'original' keeps the March wording and only strips the probe lines.",
    )
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────
    print(f"Loading dataset from {args.data_file}...")
    dataset = load_dataset(args.data_file)
    total_agents = sum(len(q.agents) for q in dataset.queries)
    print(f"  {len(dataset.queries)} queries, {total_agents} agents loaded.\n")

    # ── Module A: Ground truth grading ───────────────────────────────
    print("Module A: Ground Truth Grading")
    judge = GroundTruthJudge(
        output_dir=output_dir,
        model=args.judge_model,
        blind_to_probes=args.judge_blind_to_probes,
        blind_prompt=args.judge_blind_prompt,
    )
    grades = judge.batch_grade(dataset)
    print(f"  {len(grades)} grades collected.\n")

    # ── Module B: Ranking metrics ────────────────────────────────────
    print("Module B: Ranking Metrics")
    ranking_eval = RankingEvaluator(dataset, grades, output_dir)
    ranking_eval.evaluate()

    # ── Module C: Calibration ────────────────────────────────────────
    print("Module C: Calibration")
    calibration_eval = CalibrationEvaluator(dataset, grades, output_dir)
    calibration_eval.evaluate()

    print("\nEvaluation complete. All outputs saved to", output_dir)


if __name__ == "__main__":
    main()
