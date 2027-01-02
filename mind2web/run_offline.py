
"""Run reproducible offline AWM inference experiments."""

import argparse
import json
import math
import os
import random
import time

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from memory import eval_sample
from utils.model_loader import MODEL_ID, load_qwen_model


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"

WORKFLOW_DIR = ROOT / "workflow" / "offline_experiments"

METADATA_DIR = (
    DATA_DIR / "metadata" / "cross_generalization"
)

RESULTS_DIR = ROOT / "results" / "reproduced"

SEED = 42

EXPERIMENTS = {
    "pilot_imdb": ("test_task", 5, 17),
    "extended_cross_task": ("test_task", 44, 259),
    "cross_website": ("test_website", 177, 1373),
    "cross_domain": ("test_domain", 471, 3003),
}


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".json.tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    temporary_path.replace(path)


def reset_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_task_result(result_path, expected_actions):
    """Validate a previously saved task result."""

    result_path = Path(result_path)

    if not result_path.is_file():
        return False, "missing"

    try:
        result = read_json(result_path)
    except (OSError, ValueError):
        return False, "unreadable_or_corrupted"

    if not isinstance(result, list) or not result:
        return False, "invalid_result_structure"

    metrics = result[-1]

    if not isinstance(metrics, dict):
        return False, "missing_metrics"

    expected_lengths = {
        "element_acc": expected_actions,
        "action_f1": expected_actions,
        "step_success": expected_actions,
        "success": 1,
    }

    for metric, expected_length in expected_lengths.items():

        values = metrics.get(metric)

        if not isinstance(values, list):
            return False, f"invalid_{metric}"

        if len(values) != expected_length:
            return False, f"incorrect_{metric}_length"

        for value in values:

            if not isinstance(value, (int, float)):
                return False, f"non_numeric_{metric}"

            if not math.isfinite(value):
                return False, f"non_finite_{metric}"

            if not 0 <= value <= 1:
                return False, f"out_of_range_{metric}"

            if metric != "action_f1" and value not in (0, 1):
                return False, f"non_binary_{metric}"

    expected_success = int(
        all(value == 1 for value in metrics["step_success"])
    )

    if metrics["success"][0] != expected_success:
        return False, "inconsistent_task_success"

    return True, "complete"


def get_settings(experiment, configuration):
    """Recover the experimental inference settings."""

    settings = {
        "model": MODEL_ID,
        "benchmark": EXPERIMENTS[experiment][0],
        "temperature": 0.0,
        "top_k_elements": 5,
        "previous_top_k_elements": 3,
        "retrieve_top_k": 1,
        "mode": "memory",
        "seed": SEED,
    }

    if experiment in ("cross_website", "cross_domain"):

        config = read_json(
            CONFIG_DIR / f"{experiment}.json"
        )

        for key in settings:
            if key in config:
                settings[key] = config[key]

        reference_configuration = (
            "awm" if configuration == "awm_only"
            else configuration
        )

        settings["retrieve_top_k"] = (
            config["configurations"][reference_configuration]["retrieve_top_k"]
        )

    if configuration == "awm_only":
        settings["retrieve_top_k"] = 0

    if settings["model"] != MODEL_ID:
        raise ValueError("Configuration model does not match model loader.")

    return settings


def iter_tasks(experiment, configuration):
    """Yield prepared tasks and their assigned workflows."""

    if experiment in ("pilot_imdb", "extended_cross_task"):

        config = read_json(
            CONFIG_DIR / "extended_cross_task.json"
        )

        for row in config["websites"]:

            website = row["website"]

            if experiment == "pilot_imdb" and website != "imdb":
                continue

            task_path = (
                DATA_DIR
                / "prepared"
                / "extended_cross_task"
                / website
                / "test.json"
            )

            samples = read_json(task_path)

            assert len(samples) == row["test_tasks"]

            assert sum(
                len(sample["actions"]) for sample in samples
            ) == row["test_actions"]

            if experiment == "pilot_imdb":
                workflow_group = "pilot_imdb"

            elif configuration == "awm_flexible":
                workflow_group = "flexible_cross_task"

            else:
                workflow_group = "extended_cross_task"

            workflow_path = (
                WORKFLOW_DIR
                / workflow_group
                / f"{website}.txt"
            )

            for sample in samples:

                assert sample["domain"] == row["domain"]
                assert sample["subdomain"] == row["subdomain"]
                assert sample["website"] == website

                yield sample, workflow_path

    else:

        manifest = pd.read_csv(
            METADATA_DIR
            / f"{experiment}_evaluation_manifest.csv"
        )

        manifest = manifest.sort_values(
            ["domain", "website", "annotation_id"]
        )

        assert manifest["annotation_id"].is_unique

        for row in manifest.itertuples(index=False):

            sample = read_json(ROOT / row.task_path)

            assert sample["annotation_id"] == row.annotation_id
            assert sample["domain"] == row.domain
            assert sample["subdomain"] == row.subdomain
            assert sample["website"] == row.website
            assert len(sample["actions"]) == row.num_actions

            yield sample, ROOT / row.workflow_path


def get_result_path(log_dir, settings, sample, suffix):

    return (
        log_dir
        / settings["model"]
        / settings["benchmark"]
        / sample["website"]
        / suffix
        / f'{sample["annotation_id"]}.json'
    )


def run_experiment(experiment, configuration, cache_dir=None):

    settings = get_settings(experiment, configuration)

    log_dir = RESULTS_DIR / experiment
    log_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = log_dir / "baseline_empty_workflow.txt"

    if not baseline_path.exists():
        baseline_path.write_text("", encoding="utf-8")

    assert not baseline_path.read_text(
        encoding="utf-8"
    ).strip()

    suffix = configuration

    if experiment == "pilot_imdb" and configuration == "awm":
        suffix = "awm_offline"

    # Validate prepared data and workflow availability before
    # loading the expensive GPU model.

    _, expected_tasks, expected_actions = EXPERIMENTS[experiment]

    seen = set()
    action_count = 0

    for sample, workflow_path in iter_tasks(
        experiment, configuration
    ):

        task_id = sample["annotation_id"]

        assert task_id not in seen
        seen.add(task_id)

        assert len(sample["actions"]) == len(
            sample["action_reprs"]
        )

        action_count += len(sample["actions"])

        if configuration != "baseline":
            assert workflow_path.is_file(), workflow_path
            assert workflow_path.read_text(
                encoding="utf-8"
            ).strip(), workflow_path

    assert len(seen) == expected_tasks
    assert action_count == expected_actions

    print(
        f"Validated {expected_tasks} tasks "
        f"and {expected_actions} actions."
    )

    # Model and evaluator must run in the same Python process.
    # Load lazily so completed experiments can be aggregated
    # without initializing the GPU model again.

    model_loaded = False

    start_time = time.perf_counter()

    skipped = 0
    evaluated = 0
    evaluated_actions = 0

    metrics = {
        "element_acc": [],
        "action_f1": [],
        "step_success": [],
        "success": [],
    }

    for sample, workflow_path in iter_tasks(
        experiment, configuration
    ):

        task_id = sample["annotation_id"]
        num_actions = len(sample["actions"])

        result_path = get_result_path(
            log_dir, settings, sample, suffix
        )

        valid, reason = validate_task_result(
            result_path, num_actions
        )

        if valid:

            skipped += 1

        else:

            if result_path.exists():

                timestamp = datetime.now(
                    timezone.utc
                ).strftime("%Y%m%dT%H%M%S%fZ")

                result_path.replace(
                    result_path.with_suffix(
                        f".invalid_{timestamp}.bak"
                    )
                )

                print(f"Archived invalid result: {reason}")

            if not model_loaded:

                print("Loading Qwen model...")

                model, tokenizer = load_qwen_model(
                    cache_dir=cache_dir
                )

                model_loaded = True

            if configuration == "baseline":
                workflow_path = baseline_path

            args = SimpleNamespace(
                model=settings["model"],
                benchmark=settings["benchmark"],
                temperature=settings["temperature"],
                top_k_elements=settings["top_k_elements"],
                previous_top_k_elements=settings[
                    "previous_top_k_elements"
                ],
                retrieve_top_k=settings["retrieve_top_k"],
                memory_path=str(DATA_DIR / "memory"),
                log_dir=str(log_dir),
                mode=settings["mode"],
                domain=sample["domain"],
                subdomain=sample["subdomain"],
                website=sample["website"],
                workflow_path=str(workflow_path),
                suffix=suffix,
            )

            reset_seeds(settings["seed"])

            task_start = time.perf_counter()

            eval_sample(
                task_id=task_id,
                args=args,
                sample=sample,
            )

            valid, reason = validate_task_result(
                result_path, num_actions
            )

            if not valid:
                raise RuntimeError(
                    f"Evaluation failed for {task_id}: {reason}"
                )

            evaluated += 1
            evaluated_actions += num_actions

            elapsed = time.perf_counter() - task_start

            print(
                f"[{configuration.upper()}] "
                f"{skipped + evaluated}/{expected_tasks} | "
                f'{sample["website"]} | '
                f"{num_actions} actions | "
                f"{elapsed:.2f}s",
                flush=True,
            )

        result = read_json(result_path)

        for metric in metrics:
            metrics[metric].extend(result[-1][metric])

    assert len(metrics["element_acc"]) == expected_actions
    assert len(metrics["action_f1"]) == expected_actions
    assert len(metrics["step_success"]) == expected_actions
    assert len(metrics["success"]) == expected_tasks

    elapsed_seconds = time.perf_counter() - start_time

    summary = {
        "experiment": experiment,
        "configuration": configuration,
        "num_tasks": expected_tasks,
        "num_actions": expected_actions,
        "element_accuracy": float(
            np.mean(metrics["element_acc"]) * 100
        ),
        "action_f1": float(
            np.mean(metrics["action_f1"]) * 100
        ),
        "step_success_rate": float(
            np.mean(metrics["step_success"]) * 100
        ),
        "task_success_rate": float(
            np.mean(metrics["success"]) * 100
        ),
        "correct_elements": int(
            sum(metrics["element_acc"])
        ),
        "successful_steps": int(
            sum(metrics["step_success"])
        ),
        "successful_tasks": int(
            sum(metrics["success"])
        ),
        "skipped_tasks": skipped,
        "newly_evaluated_tasks": evaluated,
        "newly_evaluated_actions": evaluated_actions,
        "elapsed_seconds_this_run": elapsed_seconds,
    }

    save_json(
        summary,
        log_dir / f"{configuration}_summary.json"
    )

    pd.DataFrame([summary]).to_csv(
        log_dir / f"{configuration}_metrics.csv",
        index=False,
    )

    print("\n=== EXPERIMENT SUMMARY ===")
    print(json.dumps(summary, indent=2))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENTS),
        required=True,
    )

    parser.add_argument(
        "--configuration",
        choices=["baseline", "awm", "awm_flexible", "awm_only"],
        required=True,
    )

    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face model cache directory.",
    )

    args = parser.parse_args()

    if (
        args.configuration == "awm_flexible"
        and args.experiment != "extended_cross_task"
    ):
        parser.error(
            "Flexible AWM is only available for extended_cross_task."
        )

    os.chdir(ROOT)

    run_experiment(
        experiment=args.experiment,
        configuration=args.configuration,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
