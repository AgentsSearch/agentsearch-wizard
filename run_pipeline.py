#!/usr/bin/env python3
"""Entry point for the full execution + evaluation pipeline."""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from eval_framework.calibration import CalibrationEvaluator
from eval_framework.config import load_config
from eval_framework.ground_truth import GroundTruthJudge
from eval_framework.pipeline import ExecutionPipeline
from eval_framework.ranking_metrics import RankingEvaluator
from eval_framework.task_loader import load_tasks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full AgentSearch execution + evaluation pipeline.",
    )
    parser.add_argument(
        "tasks_file",
        type=Path,
        help="Path to evaluation_tasks.json.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/default.yaml"),
        help="Path to pipeline config YAML (default: config/default.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval_output"),
        help="Directory for outputs (default: eval_output).",
    )
    parser.add_argument(
        "--save-dataset",
        action="store_true",
        help="Save the assembled dataset to dataset.json in output dir.",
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

    # Enable logging for probe/search clients
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # ── Load config and tasks ────────────────────────────────────────
    print(f"Loading config from {args.config}...")
    config = load_config(args.config)

    print(f"Loading tasks from {args.tasks_file}...")
    tasks = load_tasks(args.tasks_file)
    print(f"  {len(tasks)} evaluation tasks loaded.\n")

    # ── Execution Pipeline ───────────────────────────────────────────
    print("Execution Pipeline: Search + Probe + Rank")
    pipeline = ExecutionPipeline(config)
    try:
        dataset = pipeline.run(tasks)
    finally:
        pipeline.close()

    total_agents = sum(len(q.agents) for q in dataset.queries)
    print(f"  {len(dataset.queries)} queries, {total_agents} agents assembled.\n")

    if args.save_dataset:
        dataset_path = output_dir / "dataset.json"
        with open(dataset_path, "w") as f:
            json.dump(asdict(dataset), f, indent=2)
        print(f"  Dataset saved to {dataset_path}\n")

    if not dataset.queries:
        print("No queries assembled. Exiting.")
        return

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

    print("\nPipeline complete. All outputs saved to", output_dir)


if __name__ == "__main__":
    main()
