
"""Prepare Mind2Web datasets for offline AWM evaluation."""

import argparse
import json
import pickle
import zipfile
from pathlib import Path

import ijson
import pandas as pd
from huggingface_hub import hf_hub_download

from utils.data import add_scores


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CONFIG_DIR = ROOT / "configs"
METADATA_DIR = DATA_DIR / "metadata" / "cross_generalization"
PREPARED_DIR = DATA_DIR / "prepared"

DATASET_REPO = "osunlp/Mind2Web"

EXPERIMENTS = {
    "extended_cross_task": ("test_task", 44, 259),
    "cross_website": ("test_website", 177, 1373),
    "cross_domain": ("test_domain", 471, 3003),
}


def download_data():
    """Download missing original dataset files."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename in ["test.zip", "scores_all_data.pkl"]:

        destination = DATA_DIR / filename

        if destination.is_file():
            print(f"Using existing file: {destination}")
            continue

        print(f"Downloading {filename}")

        hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=filename,
            local_dir=str(DATA_DIR),
        )

        if not destination.is_file():
            raise FileNotFoundError(destination)


def stream_test_tasks(split):
    """Stream tasks directly from the original test archive."""

    with zipfile.ZipFile(DATA_DIR / "test.zip") as archive:

        members = sorted(
            name for name in archive.namelist()
            if name.startswith(f"{split}/")
            and name.endswith(".json")
        )

        if not members:
            raise ValueError(f"No archive members for {split}")

        for member in members:

            print(f"Reading {member}")

            with archive.open(
                member, pwd=b"mind2web"
            ) as file:

                yield from ijson.items(
                    file, "item", use_float=True
                )


def website_key(task):
    return (
        task["domain"],
        task["subdomain"],
        task["website"],
    )


def save_json(data, path):
    """Save prepared data using an atomic replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".json.tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False)

    temporary_path.replace(path)


def prepare_cross_task(candidate_results):
    """Prepare all test tasks from the nine selected websites."""

    with (CONFIG_DIR / "extended_cross_task.json").open() as file:
        config = json.load(file)

    selected = {
        website_key(row): row
        for row in config["websites"]
    }

    grouped_tasks = {
        key: [] for key in selected
    }

    seen = set()

    for task in stream_test_tasks("test_task"):

        key = website_key(task)

        if key not in selected:
            continue

        task_id = task["annotation_id"]

        if task_id in seen:
            raise ValueError(f"Duplicate task: {task_id}")

        seen.add(task_id)

        add_scores([task], candidate_results)

        grouped_tasks[key].append(task)

    total_tasks = 0
    total_actions = 0

    for key, tasks in grouped_tasks.items():

        expected = selected[key]

        num_tasks = len(tasks)
        num_actions = sum(len(task["actions"]) for task in tasks)

        assert num_tasks == expected["test_tasks"], key
        assert num_actions == expected["test_actions"], key

        destination = (
            PREPARED_DIR
            / "extended_cross_task"
            / key[-1]
            / "test.json"
        )

        save_json(tasks, destination)

        total_tasks += num_tasks
        total_actions += num_actions

        print(f"{key[-1]}: {num_tasks} tasks, {num_actions} actions")

    return total_tasks, total_actions


def prepare_cross_generalization(experiment, candidate_results):
    """Prepare the exact tasks specified in a published manifest."""

    split, expected_tasks, expected_actions = EXPERIMENTS[experiment]

    manifest = pd.read_csv(
        METADATA_DIR / f"{experiment}_evaluation_manifest.csv"
    )

    assert len(manifest) == expected_tasks
    assert manifest["annotation_id"].is_unique
    assert manifest["num_actions"].sum() == expected_actions

    selected = manifest.set_index("annotation_id").to_dict("index")

    seen = set()
    total_actions = 0

    for task in stream_test_tasks(split):

        task_id = task["annotation_id"]

        if task_id not in selected:
            continue

        if task_id in seen:
            raise ValueError(f"Duplicate task: {task_id}")

        row = selected[task_id]

        assert website_key(task) == website_key(row)

        num_actions = len(task["actions"])

        assert num_actions == row["num_actions"]

        add_scores([task], candidate_results)

        destination = ROOT / row["task_path"]

        save_json(task, destination)

        seen.add(task_id)
        total_actions += num_actions

    missing = set(selected) - seen

    if missing:
        raise ValueError(f"Missing evaluation tasks: {len(missing)}")

    return len(seen), total_actions


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=["all", *EXPERIMENTS],
        default="all",
    )

    args = parser.parse_args()

    download_data()

    print("Loading original candidate scores and rankings...")

    with (DATA_DIR / "scores_all_data.pkl").open("rb") as file:
        candidate_results = pickle.load(file)

    experiments = (
        list(EXPERIMENTS)
        if args.experiment == "all"
        else [args.experiment]
    )

    for experiment in experiments:

        print(f"\nPreparing {experiment}")

        if experiment == "extended_cross_task":
            tasks, actions = prepare_cross_task(candidate_results)
        else:
            tasks, actions = prepare_cross_generalization(
                experiment, candidate_results
            )

        _, expected_tasks, expected_actions = EXPERIMENTS[experiment]

        assert tasks == expected_tasks
        assert actions == expected_actions

        print(
            f"Completed {experiment}: "
            f"{tasks} tasks, {actions} actions"
        )

    print("\nDataset preparation completed.")


if __name__ == "__main__":
    main()
