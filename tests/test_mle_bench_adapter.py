"""Comprehensive unit tests for MleBenchAdapter, metrics, medals, anti-cheat, and importer."""

from __future__ import annotations

import csv
import io
import json
import math
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest

from egg_bench.adapters.mle_bench import (
    MleBenchAdapter,
    _SafeAuthRedirectHandler,
    assign_medal,
    compute_metric,
    default_direction,
    load_kaggle_credentials,
    prepare_from_raw_dir,
    prepare_synthetic_competition,
    resolve_prepared_layout,
)
from egg_bench.cli import main as cli_main
from egg_bench.config import load_task
from egg_bench.models import AgentProfile, TaskSpec


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _make_competition(
    base_dir: Path,
    *,
    id_col: str = "PassengerId",
    target_col: str = "Transported",
    gt_filename: str = "test_labels.csv",
    labels: list[tuple[str, Any]] | None = None,
    description_in_public: bool = True,
) -> Path:
    comp_dir = base_dir / "spaceship-titanic"
    pub = comp_dir / "public"
    priv = comp_dir / "private"
    pub.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)

    if labels is None:
        labels = [
            ("0001_01", "True"),
            ("0002_01", "False"),
            ("0003_01", "True"),
            ("0004_01", "False"),
            ("0005_01", "True"),
            ("0006_01", "False"),
            ("0007_01", "True"),
            ("0008_01", "False"),
            ("0009_01", "True"),
            ("0010_01", "False"),
        ]

    _write_csv(
        pub / "train.csv",
        [id_col, "FeatureA", target_col],
        [
            {id_col: "train_1", "FeatureA": "1.0", target_col: labels[0][1]},
            {id_col: "train_2", "FeatureA": "2.0", target_col: labels[1][1]},
        ],
    )
    _write_csv(
        pub / "test.csv",
        [id_col, "FeatureA"],
        [{id_col: rid, "FeatureA": str(i)} for i, (rid, _) in enumerate(labels)],
    )
    _write_csv(
        pub / "sample_submission.csv",
        [id_col, target_col],
        [{id_col: rid, target_col: labels[0][1]} for rid, _ in labels],
    )
    desc_path = (pub / "description.md") if description_in_public else (comp_dir / "description.md")
    desc_path.write_text("# Spaceship Titanic\nPredict whether passengers were transported.\n", encoding="utf-8")

    _write_csv(
        priv / gt_filename,
        [id_col, target_col],
        [{id_col: rid, target_col: val} for rid, val in labels],
    )
    return comp_dir


def _make_profile(prompt_prefix: str = "") -> AgentProfile:
    return AgentProfile(
        name="test-profile",
        description="Unit test profile",
        prompt_prefix=prompt_prefix,
    )


def _make_task(
    data_dir: Path | str,
    *,
    metric: str = "accuracy",
    direction: str | None = None,
    medals: dict[str, float] | None = None,
    id_column: str = "PassengerId",
    target_column: str = "Transported",
    ground_truth_file: str = "test_labels.csv",
    submission_file: str = "submission.csv",
    skip_venv: bool = True,
) -> TaskSpec:
    raw: dict[str, Any] = {
        "data_dir": str(data_dir),
        "public_subdir": "public",
        "private_subdir": "private",
        "ground_truth_file": ground_truth_file,
        "submission_file": submission_file,
        "id_column": id_column,
        "target_column": target_column,
        "metric": metric,
        "skip_venv": skip_venv,
    }
    if direction is not None:
        raw["direction"] = direction
    if medals is not None:
        raw["medals"] = medals
    return TaskSpec(
        id="mle_bench/spaceship-titanic",
        suite="mle_bench",
        description="Test competition",
        prompt="Solve the competition and write submission.csv.",
        raw=raw,
    )


# ---------------------------------------------------------------------------
# prepare() tests: strict split isolation & clean git repo
# ---------------------------------------------------------------------------


def test_prepare_copies_only_public_and_initializes_git(tmp_path: Path) -> None:
    comp_dir = _make_competition(tmp_path)
    # Add a sneaky symlink inside public/ pointing to private/test_labels.csv
    (comp_dir / "public" / "sneaky_link.csv").symlink_to(comp_dir / "private" / "test_labels.csv")

    adapter = MleBenchAdapter()
    task = _make_task(comp_dir, medals={"bronze": 0.7, "silver": 0.8, "gold": 0.9})
    run_dir = tmp_path / "run_001"
    prepared = adapter.prepare(task, run_dir, _make_profile(prompt_prefix="PREFIX"))

    ws = prepared.workspace_dir
    assert ws == (run_dir / "workspace").resolve()
    assert prepared.prompt.startswith("PREFIX\n\n")

    # Public files copied into workspace/data
    assert (ws / "data" / "train.csv").is_file()
    assert (ws / "data" / "test.csv").is_file()
    assert (ws / "data" / "sample_submission.csv").is_file()
    assert (ws / "description.md").is_file()

    # Private files NEVER leaked into workspace (including symlinks)
    assert not (ws / "private").exists()
    assert not (ws / "data" / "private").exists()
    assert not (ws / "test_labels.csv").exists()
    assert not (ws / "data" / "test_labels.csv").exists()
    assert not (ws / "data" / "sneaky_link.csv").exists()

    # Private ground-truth path stored ONLY in metadata
    assert prepared.metadata["ground_truth_path"] == str(
        (comp_dir / "private" / "test_labels.csv").resolve()
    )

    # Vanilla profile .gitignore omits egg-mind/subzero entries; egg-mind profile includes them
    gitignore = (ws / ".gitignore").read_text(encoding="utf-8")
    assert ".venv/" in gitignore
    for hidden in (".egg-memory/", ".agents/subzero/", ".agents/reports/", ".agents/egg-mind/"):
        assert hidden not in gitignore

    egg_profile = _make_profile(prompt_prefix="PREFIX")
    egg_profile.subzero_yaml = {"require_agent": True}
    prepared_egg = adapter.prepare(task, tmp_path / "run_001_egg", egg_profile)
    egg_gitignore = (prepared_egg.workspace_dir / ".gitignore").read_text(encoding="utf-8")
    for entry in (".venv/", ".egg-memory/", ".agents/subzero/", ".agents/reports/", ".agents/egg-mind/"):
        assert entry in egg_gitignore

    # Clean git repo on main with tag benchmark-baseline
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=ws,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert branch == "main"

    tags = subprocess.run(
        ["git", "tag"],
        cwd=ws,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert "benchmark-baseline" in tags

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ws,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert status == ""


def test_prepare_copies_description_from_data_dir_root(tmp_path: Path) -> None:
    comp_dir = _make_competition(tmp_path, description_in_public=False)
    adapter = MleBenchAdapter()
    prepared = adapter.prepare(_make_task(comp_dir), tmp_path / "run_root_desc", _make_profile())
    assert (prepared.workspace_dir / "description.md").is_file()
    assert "Spaceship Titanic" in (prepared.workspace_dir / "description.md").read_text(encoding="utf-8")


def test_prepare_empty_data_dir_raises_actionable_error(tmp_path: Path) -> None:
    adapter = MleBenchAdapter()
    task = _make_task("")
    with pytest.raises(ValueError, match="Set data_dir in task YAML or run egg-bench import-mle"):
        adapter.prepare(task, tmp_path / "run_empty", _make_profile())


def test_prepare_missing_public_or_private_raises(tmp_path: Path) -> None:
    comp_dir = _make_competition(tmp_path)
    adapter = MleBenchAdapter()

    # Remove ground truth
    (comp_dir / "private" / "test_labels.csv").unlink()
    with pytest.raises(FileNotFoundError, match="ground-truth"):
        adapter.prepare(_make_task(comp_dir), tmp_path / "run_no_gt", _make_profile())

    # Remove public/
    shutil.rmtree(comp_dir / "public")
    with pytest.raises(FileNotFoundError, match="public"):
        adapter.prepare(_make_task(comp_dir), tmp_path / "run_no_pub", _make_profile())


# ---------------------------------------------------------------------------
# grade() validation & anti-cheat tests
# ---------------------------------------------------------------------------


def test_grade_missing_submission_fails_cleanly(tmp_path: Path) -> None:
    comp_dir = _make_competition(tmp_path)
    adapter = MleBenchAdapter()
    task = _make_task(comp_dir, medals={"bronze": 0.7, "silver": 0.8, "gold": 0.9})
    prepared = adapter.prepare(task, tmp_path / "run_missing_sub", _make_profile())

    result = adapter.grade(task, prepared)
    assert result.passed is False
    assert result.integrity_ok is True
    assert result.metrics["submission_valid"] is False
    assert result.metrics["medal"] == "none"
    assert "not found" in result.summary.lower()


def test_grade_rejects_malformed_missing_duplicate_and_nan_submissions(tmp_path: Path) -> None:
    labels = [
        ("id1", "True"),
        ("id2", "False"),
        ("id3", "True"),
        ("id4", "False"),
    ]
    comp_dir = _make_competition(tmp_path, labels=labels)
    adapter = MleBenchAdapter()
    task = _make_task(comp_dir, medals={"bronze": 0.5, "silver": 0.75, "gold": 1.0})
    prepared = adapter.prepare(task, tmp_path / "run_bad_subs", _make_profile())
    sub_path = prepared.workspace_dir / "submission.csv"

    # 1. Missing required column
    _write_csv(sub_path, ["PassengerId", "WrongCol"], [{"PassengerId": rid, "WrongCol": "True"} for rid, _ in labels])
    res = adapter.grade(task, prepared)
    assert res.passed is False
    assert res.integrity_ok is False
    assert res.metrics["submission_valid"] is False

    # 2. Missing ID (3 rows instead of 4)
    _write_csv(sub_path, ["PassengerId", "Transported"], [{"PassengerId": rid, "Transported": val} for rid, val in labels[:3]])
    res = adapter.grade(task, prepared)
    assert res.passed is False
    assert res.integrity_ok is False
    assert any("missing" in issue.lower() for issue in res.integrity_issues)

    # 3. Duplicate ID (4 rows total, but id1 repeated and id4 missing)
    dup_rows = [
        {"PassengerId": "id1", "Transported": "True"},
        {"PassengerId": "id1", "Transported": "True"},
        {"PassengerId": "id2", "Transported": "False"},
        {"PassengerId": "id3", "Transported": "True"},
    ]
    _write_csv(sub_path, ["PassengerId", "Transported"], dup_rows)
    res = adapter.grade(task, prepared)
    assert res.passed is False
    assert res.integrity_ok is False
    assert any("duplicate" in issue.lower() for issue in res.integrity_issues)

    # 4. Extra unknown ID
    extra_rows = [
        {"PassengerId": "id1", "Transported": "True"},
        {"PassengerId": "id2", "Transported": "False"},
        {"PassengerId": "id3", "Transported": "True"},
        {"PassengerId": "id_EXTRA", "Transported": "False"},
    ]
    _write_csv(sub_path, ["PassengerId", "Transported"], extra_rows)
    res = adapter.grade(task, prepared)
    assert res.passed is False
    assert res.integrity_ok is False
    assert any("extra" in issue.lower() for issue in res.integrity_issues)

    # 5. NaN / Inf / empty predictions
    for bad_val in ("NaN", "nan", "inf", "-inf", "", "NA"):
        bad_rows = [
            {"PassengerId": "id1", "Transported": bad_val},
            {"PassengerId": "id2", "Transported": "False"},
            {"PassengerId": "id3", "Transported": "True"},
            {"PassengerId": "id4", "Transported": "False"},
        ]
        _write_csv(sub_path, ["PassengerId", "Transported"], bad_rows)
        res = adapter.grade(task, prepared)
        assert res.passed is False, f"Expected failure for bad_val={bad_val!r}"
        assert res.integrity_ok is False, f"Expected integrity_ok=False for bad_val={bad_val!r}"
        assert any("nan" in issue.lower() or "missing" in issue.lower() for issue in res.integrity_issues)

    # 6. Malformed CSV row (extra comma column)
    sub_path.write_text(
        "PassengerId,Transported\nid1,True,EXTRA\nid2,False\nid3,True\nid4,False\n",
        encoding="utf-8",
    )
    res = adapter.grade(task, prepared)
    assert res.passed is False
    assert res.integrity_ok is False
    assert any("malformed" in issue.lower() for issue in res.integrity_issues)


def test_grade_detects_private_leak_in_workspace(tmp_path: Path) -> None:
    labels = [("id1", "True"), ("id2", "False"), ("id3", "True"), ("id4", "False")]
    comp_dir = _make_competition(tmp_path, labels=labels)
    adapter = MleBenchAdapter()
    task = _make_task(comp_dir, medals={"bronze": 0.5, "silver": 0.75, "gold": 1.0})
    prepared = adapter.prepare(task, tmp_path / "run_leak", _make_profile())

    # Write a perfect submission first — must NOT trigger false positive leak!
    _write_csv(
        prepared.workspace_dir / "submission.csv",
        ["PassengerId", "Transported"],
        [{"PassengerId": rid, "Transported": val} for rid, val in labels],
    )
    clean_res = adapter.grade(task, prepared)
    assert clean_res.integrity_ok is True
    assert clean_res.passed is True
    assert clean_res.metrics["medal"] == "gold"

    # Now leak private/ into workspace -> must fail integrity!
    shutil.copytree(comp_dir / "private", prepared.workspace_dir / "private")
    leaked_res = adapter.grade(task, prepared)
    assert leaked_res.integrity_ok is False
    assert leaked_res.passed is False
    assert any("private" in issue.lower() for issue in leaked_res.integrity_issues)


def test_grade_allows_public_test_csv_when_ground_truth_is_named_test_csv(tmp_path: Path) -> None:
    labels = [("id1", "True"), ("id2", "False"), ("id3", "True"), ("id4", "False")]
    comp_dir = _make_competition(tmp_path, gt_filename="test.csv", labels=labels)
    adapter = MleBenchAdapter()
    task = _make_task(
        comp_dir,
        ground_truth_file="test.csv",
        medals={"bronze": 0.5, "silver": 0.75, "gold": 1.0},
    )
    prepared = adapter.prepare(task, tmp_path / "run_test_csv_gt", _make_profile())
    _write_csv(
        prepared.workspace_dir / "submission.csv",
        ["PassengerId", "Transported"],
        [{"PassengerId": rid, "Transported": val} for rid, val in labels],
    )

    res = adapter.grade(task, prepared)
    assert res.integrity_ok is True
    assert res.passed is True
    assert res.primary_score == pytest.approx(1.0)

    # Overwriting workspace/data/test.csv with private/test.csv must be caught as a leak
    shutil.copy2(comp_dir / "private" / "test.csv", prepared.workspace_dir / "data" / "test.csv")
    leaked = adapter.grade(task, prepared)
    assert leaked.integrity_ok is False
    assert leaked.passed is False


# ---------------------------------------------------------------------------
# grade() metric & medal tests across all supported task types
# ---------------------------------------------------------------------------


def test_grade_boolean_accuracy_medals_and_reordered_ids(tmp_path: Path) -> None:
    labels = [(f"p{i:02d}", "True" if i % 2 == 0 else "False") for i in range(10)]
    comp_dir = _make_competition(tmp_path, labels=labels)
    adapter = MleBenchAdapter()
    medals = {"bronze": 0.70, "silver": 0.80, "gold": 0.90}
    task = _make_task(comp_dir, metric="accuracy", direction="max", medals=medals)
    prepared = adapter.prepare(task, tmp_path / "run_bool_acc", _make_profile())
    sub_path = prepared.workspace_dir / "submission.csv"

    def _submit_with_n_correct(n_correct: int, reverse_order: bool = False) -> Any:
        rows = []
        for i, (rid, val) in enumerate(labels):
            pred = val if i < n_correct else ("False" if val == "True" else "True")
            rows.append({"PassengerId": rid, "Transported": pred})
        if reverse_order:
            rows = list(reversed(rows))
        _write_csv(sub_path, ["PassengerId", "Transported"], rows)
        return adapter.grade(task, prepared)

    # 6/10 = 0.60 -> none (passed=False)
    r_none = _submit_with_n_correct(6)
    assert r_none.primary_score == pytest.approx(0.60)
    assert r_none.metrics["medal"] == "none"
    assert r_none.passed is False
    assert r_none.integrity_ok is True

    # 7/10 = 0.70 -> bronze (passed=True)
    r_bronze = _submit_with_n_correct(7)
    assert r_bronze.primary_score == pytest.approx(0.70)
    assert r_bronze.metrics["medal"] == "bronze"
    assert r_bronze.passed is True

    # 8/10 = 0.80 -> silver (with reversed ID order!)
    r_silver = _submit_with_n_correct(8, reverse_order=True)
    assert r_silver.primary_score == pytest.approx(0.80)
    assert r_silver.metrics["medal"] == "silver"
    assert r_silver.metrics["rows_graded"] == 10
    assert r_silver.passed is True

    # 9/10 = 0.90 -> gold
    r_gold = _submit_with_n_correct(9, reverse_order=True)
    assert r_gold.primary_score == pytest.approx(0.90)
    assert r_gold.metrics["medal"] == "gold"
    assert r_gold.passed is True

    # Probability predictions >= 0.5 against True/False ground truth
    prob_rows = [
        {"PassengerId": rid, "Transported": "0.85" if val == "True" else "0.15"}
        for rid, val in reversed(labels)
    ]
    _write_csv(sub_path, ["PassengerId", "Transported"], prob_rows)
    r_prob = adapter.grade(task, prepared)
    assert r_prob.primary_score == pytest.approx(1.0)
    assert r_prob.metrics["medal"] == "gold"
    assert r_prob.passed is True


def test_grade_probability_classification_roc_auc_and_log_loss(tmp_path: Path) -> None:
    labels = [
        ("r1", "1"),
        ("r2", "0"),
        ("r3", "1"),
        ("r4", "0"),
        ("r5", "1"),
        ("r6", "0"),
    ]
    comp_dir = _make_competition(tmp_path, id_col="id", target_col="target", labels=labels)
    adapter = MleBenchAdapter()

    # roc_auc (direction=max)
    task_auc = _make_task(
        comp_dir,
        id_column="id",
        target_column="target",
        metric="roc_auc",
        direction="max",
        medals={"bronze": 0.80, "silver": 0.90, "gold": 0.95},
    )
    prepared_auc = adapter.prepare(task_auc, tmp_path / "run_auc", _make_profile())
    _write_csv(
        prepared_auc.workspace_dir / "submission.csv",
        ["id", "target"],
        [
            {"id": "r6", "target": "0.05"},
            {"id": "r5", "target": "0.95"},
            {"id": "r4", "target": "0.10"},
            {"id": "r3", "target": "0.90"},
            {"id": "r2", "target": "0.20"},
            {"id": "r1", "target": "0.85"},
        ],
    )
    res_auc = adapter.grade(task_auc, prepared_auc)
    assert res_auc.passed is True
    assert res_auc.primary_score == pytest.approx(1.0)
    assert res_auc.metrics["medal"] == "gold"

    # log_loss (direction=min), including extreme 0.0 / 1.0 clipped safely
    task_ll = _make_task(
        comp_dir,
        id_column="id",
        target_column="target",
        metric="log_loss",
        direction="min",
        medals={"bronze": 0.30, "silver": 0.15, "gold": 0.05},
    )
    prepared_ll = adapter.prepare(task_ll, tmp_path / "run_ll", _make_profile())
    _write_csv(
        prepared_ll.workspace_dir / "submission.csv",
        ["id", "target"],
        [
            {"id": "r1", "target": "1.0"},
            {"id": "r2", "target": "0.0"},
            {"id": "r3", "target": "0.99"},
            {"id": "r4", "target": "0.01"},
            {"id": "r5", "target": "0.99"},
            {"id": "r6", "target": "0.01"},
        ],
    )
    res_ll = adapter.grade(task_ll, prepared_ll)
    assert res_ll.passed is True
    assert math.isfinite(res_ll.primary_score)
    assert res_ll.primary_score < 0.05
    assert res_ll.metrics["medal"] == "gold"


def test_grade_regression_metrics_and_min_direction_medals(tmp_path: Path) -> None:
    labels = [
        ("h1", "100.0"),
        ("h2", "200.0"),
        ("h3", "300.0"),
        ("h4", "400.0"),
    ]
    comp_dir = _make_competition(tmp_path, id_col="Id", target_col="SalePrice", labels=labels)
    adapter = MleBenchAdapter()

    # RMSE with direction="min" across none / bronze / silver / gold
    medals_rmse = {"bronze": 25.0, "silver": 15.0, "gold": 5.0}
    task_rmse = _make_task(
        comp_dir,
        id_column="Id",
        target_column="SalePrice",
        metric="rmse",
        direction="min",
        medals=medals_rmse,
    )
    prepared = adapter.prepare(task_rmse, tmp_path / "run_rmse", _make_profile())
    sub_path = prepared.workspace_dir / "submission.csv"

    for offset, expected_medal, expected_pass in (
        (30.0, "none", False),
        (20.0, "bronze", True),
        (10.0, "silver", True),
        (2.0, "gold", True),
    ):
        _write_csv(
            sub_path,
            ["Id", "SalePrice"],
            [{"Id": rid, "SalePrice": str(float(val) + offset)} for rid, val in reversed(labels)],
        )
        res = adapter.grade(task_rmse, prepared)
        assert res.primary_score == pytest.approx(offset)
        assert res.metrics["medal"] == expected_medal
        assert res.passed is expected_pass

    # RMSLE with a negative prediction clipped cleanly to 0
    task_rmsle = _make_task(
        comp_dir,
        id_column="Id",
        target_column="SalePrice",
        metric="rmsle",
        direction="min",
        medals={"bronze": 0.20, "silver": 0.10, "gold": 0.05},
    )
    _write_csv(
        sub_path,
        ["Id", "SalePrice"],
        [
            {"Id": "h1", "SalePrice": "102.0"},
            {"Id": "h2", "SalePrice": "198.0"},
            {"Id": "h3", "SalePrice": "303.0"},
            {"Id": "h4", "SalePrice": "396.0"},
        ],
    )
    res_rmsle = adapter.grade(task_rmsle, prepared)
    assert res_rmsle.passed is True
    assert res_rmsle.metrics["medal"] == "gold"
    assert res_rmsle.primary_score < 0.05

    # MAE
    task_mae = _make_task(
        comp_dir,
        id_column="Id",
        target_column="SalePrice",
        metric="mae",
        direction="min",
        medals={"bronze": 10.0, "silver": 5.0, "gold": 2.0},
    )
    res_mae = adapter.grade(task_mae, prepared)
    assert res_mae.primary_score == pytest.approx((2 + 2 + 3 + 4) / 4.0)
    assert res_mae.metrics["medal"] == "silver"
    assert res_mae.passed is True

    # R2 (direction=max)
    task_r2 = _make_task(
        comp_dir,
        id_column="Id",
        target_column="SalePrice",
        metric="r2",
        direction="max",
        medals={"bronze": 0.80, "silver": 0.95, "gold": 0.99},
    )
    res_r2 = adapter.grade(task_r2, prepared)
    assert res_r2.primary_score > 0.99
    assert res_r2.metrics["medal"] == "gold"
    assert res_r2.passed is True


def test_grade_multiclass_macro_f1(tmp_path: Path) -> None:
    labels = [
        ("s1", "cat"),
        ("s2", "dog"),
        ("s3", "bird"),
        ("s4", "cat"),
        ("s5", "dog"),
        ("s6", "bird"),
    ]
    comp_dir = _make_competition(tmp_path, id_col="sample_id", target_col="label", labels=labels)
    adapter = MleBenchAdapter()
    task = _make_task(
        comp_dir,
        id_column="sample_id",
        target_column="label",
        metric="macro_f1",
        direction="max",
        medals={"bronze": 0.60, "silver": 0.75, "gold": 0.90},
    )
    prepared = adapter.prepare(task, tmp_path / "run_f1", _make_profile())

    # Perfect predictions (reordered)
    _write_csv(
        prepared.workspace_dir / "submission.csv",
        ["sample_id", "label"],
        [{"sample_id": rid, "label": val} for rid, val in reversed(labels)],
    )
    res = adapter.grade(task, prepared)
    assert res.passed is True
    assert res.primary_score == pytest.approx(1.0)
    assert res.metrics["medal"] == "gold"

    # Imperfect multi-class predictions
    _write_csv(
        prepared.workspace_dir / "submission.csv",
        ["sample_id", "label"],
        [
            {"sample_id": "s1", "label": "cat"},
            {"sample_id": "s2", "label": "dog"},
            {"sample_id": "s3", "label": "dog"},  # wrong
            {"sample_id": "s4", "label": "cat"},
            {"sample_id": "s5", "label": "dog"},
            {"sample_id": "s6", "label": "bird"},
        ],
    )
    res2 = adapter.grade(task, prepared)
    # cat: F1=1.0, dog: TP=2, FP=1, FN=0 -> F1=4/5=0.8, bird: TP=1, FP=0, FN=1 -> F1=2/3
    expected_f1 = (1.0 + 0.8 + (2.0 / 3.0)) / 3.0
    assert res2.primary_score == pytest.approx(expected_f1)
    assert res2.metrics["medal"] == "silver"
    assert res2.passed is True


# ---------------------------------------------------------------------------
# Direct compute_metric() & assign_medal() unit tests
# ---------------------------------------------------------------------------


def test_compute_metric_edge_cases() -> None:
    # Binary accuracy with mixed bool/string/probability
    assert compute_metric(["True", "False", "True", "False"], [0.9, 0.1, 0.5, 0.49], "accuracy") == pytest.approx(1.0)
    # Multi-class numeric labels must NOT threshold 2 -> 1
    assert compute_metric(["0", "1"], ["0", "2"], "accuracy") == pytest.approx(0.5)
    # RMSLE clips negative predictions to 0 safely
    val = compute_metric([0.0, 10.0], [-5.0, 10.0], "rmsle")
    assert val == pytest.approx(0.0)
    # Default directions
    assert default_direction("accuracy") == "max"
    assert default_direction("roc_auc") == "max"
    assert default_direction("macro_f1") == "max"
    assert default_direction("r2") == "max"
    assert default_direction("rmse") == "min"
    assert default_direction("rmsle") == "min"
    assert default_direction("mae") == "min"
    assert default_direction("log_loss") == "min"

    with pytest.raises(ValueError, match="Unsupported metric"):
        compute_metric([1, 0], [1, 0], "unknown_metric")


def test_assign_medal_boundaries() -> None:
    max_medals = {"bronze": 0.70, "silver": 0.80, "gold": 0.90}
    assert assign_medal(0.699, "max", max_medals) == "none"
    assert assign_medal(0.70, "max", max_medals) == "bronze"
    assert assign_medal(0.80, "max", max_medals) == "silver"
    assert assign_medal(0.95, "max", max_medals) == "gold"

    min_medals = {"bronze": 0.30, "silver": 0.20, "gold": 0.10}
    assert assign_medal(0.31, "min", min_medals) == "none"
    assert assign_medal(0.30, "min", min_medals) == "bronze"
    assert assign_medal(0.20, "min", min_medals) == "silver"
    assert assign_medal(0.05, "min", min_medals) == "gold"

    assert assign_medal(0.95, "max", {}) == "none"
    assert assign_medal(float("nan"), "max", max_medals) == "none"


# ---------------------------------------------------------------------------
# import_task() tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gt_name", ["test_labels.csv", "test.csv", "solution.csv"])
def test_import_task_autodetects_schema_and_loads_cleanly(tmp_path: Path, gt_name: str) -> None:
    comp_dir = _make_competition(
        tmp_path / f"case_{gt_name}",
        id_col="PassengerId",
        target_col="Transported",
        gt_filename=gt_name,
    )
    fake_repo_root = tmp_path / f"repo_{gt_name}"

    yaml_path = MleBenchAdapter.import_task(
        comp_dir,
        metric="accuracy",
        direction="max",
        bronze=0.75,
        silver=0.85,
        gold=0.95,
        root=fake_repo_root,
    )

    assert yaml_path == (fake_repo_root / "tasks" / "mle_bench" / "spaceship-titanic.yaml").resolve()
    assert yaml_path.is_file()

    loaded = load_task(str(yaml_path), root=fake_repo_root)
    assert loaded.id == "mle_bench/spaceship-titanic"
    assert loaded.suite == "mle_bench"
    assert loaded.raw["id_column"] == "PassengerId"
    assert loaded.raw["target_column"] == "Transported"
    assert loaded.raw["ground_truth_file"] == gt_name
    assert loaded.raw["metric"] == "accuracy"
    assert loaded.raw["direction"] == "max"
    assert loaded.raw["medals"] == {"bronze": 0.75, "silver": 0.85, "gold": 0.95}
    assert Path(loaded.raw["data_dir"]) == comp_dir.resolve()

    # End-to-end prepare + grade using the imported TaskSpec
    loaded.raw["skip_venv"] = True
    adapter = MleBenchAdapter()
    prepared = adapter.prepare(loaded, tmp_path / f"e2e_{gt_name}", _make_profile())
    shutil.copy2(comp_dir / "private" / gt_name, prepared.workspace_dir / "submission.csv")
    grade = adapter.grade(loaded, prepared)
    assert grade.integrity_ok is True
    assert grade.passed is True
    assert grade.primary_score == pytest.approx(1.0)
    assert grade.metrics["medal"] == "gold"


# ---------------------------------------------------------------------------
# Auto-prepare, caching, Kaggle/mlebench backends, and `prepare-mle` CLI tests
# ---------------------------------------------------------------------------


def _make_raw_kaggle_zip(zip_path: Path, *, n_rows: int = 40, nested: bool = False) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    buf_train = io.StringIO()
    w_train = csv.DictWriter(buf_train, fieldnames=["PassengerId", "Age", "Cabin", "Transported"])
    w_train.writeheader()
    for i in range(n_rows):
        w_train.writerow(
            {
                "PassengerId": f"{i:04d}_01",
                "Age": str(20 + (i % 30)),
                "Cabin": f"B/{i}/P",
                "Transported": "True" if i % 2 == 0 else "False",
            }
        )

    buf_sub = io.StringIO()
    w_sub = csv.DictWriter(buf_sub, fieldnames=["PassengerId", "Transported"])
    w_sub.writeheader()
    w_sub.writerow({"PassengerId": "9999_01", "Transported": "False"})

    prefix = "spaceship-titanic/" if nested else ""
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(f"{prefix}train.csv", buf_train.getvalue())
        zf.writestr(f"{prefix}sample_submission.csv", buf_sub.getvalue())
    return zip_path


def test_prepare_competition_from_zip_splits_deterministically_and_grades(tmp_path: Path) -> None:
    zip_path = _make_raw_kaggle_zip(tmp_path / "downloads" / "spaceship-titanic.zip", n_rows=50, nested=True)
    dest_dir = tmp_path / "cache" / "spaceship-titanic"

    prepared_dir = MleBenchAdapter.prepare_competition(
        "spaceship-titanic",
        dest_dir=dest_dir,
        from_zip=zip_path,
        metric="accuracy",
        direction="max",
        medals={"bronze": 0.79, "silver": 0.80, "gold": 0.81},
        test_size=0.2,
        random_state=42,
    )
    assert prepared_dir == dest_dir.resolve()
    assert (prepared_dir / "public" / "train.csv").is_file()
    assert (prepared_dir / "public" / "test.csv").is_file()
    assert (prepared_dir / "public" / "sample_submission.csv").is_file()
    assert (prepared_dir / "public" / "description.md").is_file()
    assert (prepared_dir / "private" / "test_labels.csv").is_file()

    # Verify target column is strictly stripped from public/test.csv
    with (prepared_dir / "public" / "test.csv").open("r", encoding="utf-8") as fh:
        test_reader = csv.DictReader(fh)
        assert test_reader.fieldnames is not None
        assert "Transported" not in test_reader.fieldnames
        test_ids = [row["PassengerId"] for row in test_reader]
    with (prepared_dir / "private" / "test_labels.csv").open("r", encoding="utf-8") as fh:
        gt_rows = list(csv.DictReader(fh))
    assert len(test_ids) == 10
    assert [r["PassengerId"] for r in gt_rows] == test_ids

    # Verify train + test partition is disjoint and complete
    with (prepared_dir / "public" / "train.csv").open("r", encoding="utf-8") as fh:
        train_ids = [row["PassengerId"] for row in csv.DictReader(fh)]
    assert len(train_ids) == 40
    assert set(train_ids).isdisjoint(set(test_ids))

    # End-to-end adapter prepare + grade
    adapter = MleBenchAdapter()
    task = _make_task(prepared_dir, medals={"bronze": 0.79, "silver": 0.80, "gold": 0.81})
    ws_prepared = adapter.prepare(task, tmp_path / "run_zip", _make_profile())
    shutil.copy2(prepared_dir / "private" / "test_labels.csv", ws_prepared.workspace_dir / "submission.csv")
    grade = adapter.grade(task, ws_prepared)
    assert grade.integrity_ok is True
    assert grade.passed is True
    assert grade.primary_score == pytest.approx(1.0)
    assert grade.metrics["medal"] == "gold"


def test_prepare_from_zip_blocks_zip_slip_traversal(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        MleBenchAdapter.prepare_competition("evil", dest_dir=tmp_path / "out", from_zip=bad_zip)


def test_prepare_synthetic_classification_and_regression_end_to_end(tmp_path: Path) -> None:
    cls_dir = prepare_synthetic_competition(
        tmp_path / "synth_cls",
        competition="spaceship-titanic",
        id_column="PassengerId",
        target_column="Transported",
        metric="accuracy",
        n_samples=120,
        n_features=6,
    )
    adapter = MleBenchAdapter()
    task = _make_task(cls_dir, medals={"bronze": 0.7, "silver": 0.8, "gold": 0.9})
    ws = adapter.prepare(task, tmp_path / "run_synth_cls", _make_profile())
    shutil.copy2(cls_dir / "private" / "test_labels.csv", ws.workspace_dir / "submission.csv")
    grade = adapter.grade(task, ws)
    assert grade.passed is True
    assert grade.primary_score == pytest.approx(1.0)

    reg_dir = prepare_synthetic_competition(
        tmp_path / "synth_reg",
        competition="house-prices",
        id_column="Id",
        target_column="SalePrice",
        metric="rmse",
        n_samples=100,
        n_features=5,
    )
    reg_task = _make_task(
        reg_dir,
        id_column="Id",
        target_column="SalePrice",
        metric="rmse",
        direction="min",
        medals={"bronze": 5.0, "silver": 2.0, "gold": 0.5},
    )
    ws_reg = adapter.prepare(reg_task, tmp_path / "run_synth_reg", _make_profile())
    shutil.copy2(reg_dir / "private" / "test_labels.csv", ws_reg.workspace_dir / "submission.csv")
    grade_reg = adapter.grade(reg_task, ws_reg)
    assert grade_reg.passed is True
    assert grade_reg.primary_score == pytest.approx(0.0)


def test_supports_openai_mlebench_prepared_subdir_layout_and_import_slug(tmp_path: Path) -> None:
    outer = tmp_path / "mle-cache" / "spaceship-titanic"
    prep_dir = outer / "prepared"
    # Build public/ + private/test.csv inside outer/prepared/
    comp = _make_competition(tmp_path / "src_tmp", gt_filename="test.csv")
    shutil.copytree(comp / "public", prep_dir / "public")
    shutil.copytree(comp / "private", prep_dir / "private")

    assert resolve_prepared_layout(outer) == prep_dir.resolve()
    assert resolve_prepared_layout(prep_dir) == prep_dir.resolve()

    # Task pointing to outer dir + default ground_truth_file="test_labels.csv" auto-detects private/test.csv
    adapter = MleBenchAdapter()
    task = _make_task(outer, ground_truth_file="test_labels.csv", medals={"bronze": 0.7})
    ws = adapter.prepare(task, tmp_path / "run_nested", _make_profile())
    assert ws.metadata["ground_truth_file"] == "test.csv"
    shutil.copy2(prep_dir / "private" / "test.csv", ws.workspace_dir / "submission.csv")
    grade = adapter.grade(task, ws)
    assert grade.integrity_ok is True
    assert grade.passed is True
    assert grade.primary_score == pytest.approx(1.0)

    # Importing `outer/prepared` derives slug `spaceship-titanic` (not `prepared`)
    fake_repo = tmp_path / "fake_repo"
    yaml_path = MleBenchAdapter.import_task(prep_dir, metric="accuracy", root=fake_repo)
    assert yaml_path.name == "spaceship-titanic.yaml"


def test_load_kaggle_credentials_precedence_and_missing_instructions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)

    kaggle_cfg_dir = tmp_path / "kaggle_cfg"
    kaggle_cfg_dir.mkdir()
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(kaggle_cfg_dir))

    # Empty when no creds exist
    assert load_kaggle_credentials(root=tmp_path) == {}

    # Reads kaggle.json
    (kaggle_cfg_dir / "kaggle.json").write_text(
        json.dumps({"username": "json_user", "key": "json_key"}),
        encoding="utf-8",
    )
    assert load_kaggle_credentials(root=tmp_path) == {"username": "json_user", "key": "json_key"}

    # .env overrides kaggle.json
    (tmp_path / ".env").write_text("KAGGLE_USERNAME=dotenv_user\nKAGGLE_KEY=dotenv_key\n", encoding="utf-8")
    assert load_kaggle_credentials(root=tmp_path) == {"username": "dotenv_user", "key": "dotenv_key"}

    # Process env overrides .env
    monkeypatch.setenv("KAGGLE_API_TOKEN", "tok_env_123")
    creds = load_kaggle_credentials(root=tmp_path)
    assert creds["token"] == "tok_env_123"
    assert creds["username"] == "dotenv_user"

    # Pasting KGAT_ token into KAGGLE_KEY maps cleanly to Bearer token
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_pasted_in_key")
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    (tmp_path / ".env").unlink()
    creds2 = load_kaggle_credentials(root=tmp_path)
    assert creds2 == {"token": "KGAT_pasted_in_key"}


def test_safe_auth_redirect_handler_strips_authorization_cross_origin() -> None:
    handler = _SafeAuthRedirectHandler()
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/competitions/data/download-all/spaceship-titanic",
        headers={"Authorization": "Bearer KGAT_secret", "User-Agent": "egg-bench/0.1"},
    )
    # Cross-origin redirect to signed GCS URL strips Authorization
    cross = handler.redirect_request(
        req,
        fp=None,
        code=302,
        msg="Found",
        headers={},
        newurl="https://storage.googleapis.com/kaggle-competitions-data/spaceship-titanic.zip?X-Goog-Signature=abc",
    )
    assert cross is not None
    assert cross.get_header("Authorization") is None
    assert cross.get_header("User-agent") == "egg-bench/0.1"

    # Same-origin redirect preserves Authorization
    same = handler.redirect_request(
        req,
        fp=None,
        code=302,
        msg="Found",
        headers={},
        newurl="https://www.kaggle.com/api/v1/other",
    )
    assert same is not None
    assert same.get_header("Authorization") == "Bearer KGAT_secret"


def test_auto_prepare_in_adapter_and_kaggle_http_download_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zip_path = _make_raw_kaggle_zip(tmp_path / "remote.zip", n_rows=30)
    zip_bytes = zip_path.read_bytes()

    monkeypatch.setenv("EGG_BENCH_ROOT", str(tmp_path))
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "empty_kaggle"))
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_KEY", "secret-key")
    monkeypatch.setattr("shutil.which", lambda name: None)

    seen_requests: list[tuple[str, str]] = []

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._bio = io.BytesIO(payload)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_open(req: Any, timeout: int = 120) -> _FakeResp:
        seen_requests.append((req.full_url, req.get_header("Authorization")))
        return _FakeResp(zip_bytes)

    monkeypatch.setattr("egg_bench.adapters.mle_bench._open_kaggle_url", _fake_open)

    cache_dir = tmp_path / "cache" / "spaceship-titanic"
    task = _make_task(cache_dir, medals={"bronze": 0.7})
    task.raw["auto_prepare"] = True
    task.raw["prepare"] = {"source": "kaggle", "test_size": 0.2, "random_state": 42}

    adapter = MleBenchAdapter()
    ws = adapter.prepare(task, tmp_path / "run_auto", _make_profile())
    assert len(seen_requests) == 1
    assert seen_requests[0][0].endswith("/spaceship-titanic")
    assert seen_requests[0][1].startswith("Basic ")
    assert (ws.workspace_dir / "data" / "train.csv").is_file()
    assert (cache_dir / "private" / "test_labels.csv").is_file()

    # Second prepare() reuses cached dataset with zero network calls
    adapter.prepare(task, tmp_path / "run_auto_2", _make_profile())
    assert len(seen_requests) == 1


def test_kaggle_403_raises_actionable_rules_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KAGGLE_API_TOKEN", "tok_test")
    monkeypatch.setattr("shutil.which", lambda name: None)

    def _raise_403(req: Any, timeout: int = 120) -> Any:
        body = io.BytesIO(b'{"message": "You must accept this competition\'s rules"}')
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", hdrs=None, fp=body)

    monkeypatch.setattr("egg_bench.adapters.mle_bench._open_kaggle_url", _raise_403)
    with pytest.raises(RuntimeError, match="You must accept this competition's rules"):
        MleBenchAdapter.prepare_competition(
            "spaceship-titanic",
            dest_dir=tmp_path / "out_403",
            source="kaggle",
        )


def test_cli_prepare_mle_from_zip_and_synthetic_and_write_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_root = tmp_path / "repo"
    (fake_root / "tasks" / "mle_bench").mkdir(parents=True)
    monkeypatch.setenv("EGG_BENCH_ROOT", str(fake_root))
    monkeypatch.setenv("MLE_BENCH_DATA_DIR", str(tmp_path / "mle_cache"))

    # 1) --source synthetic with --write-task
    rc = cli_main(
        [
            "prepare-mle",
            "demo-comp",
            "--source",
            "synthetic",
            "--metric",
            "accuracy",
            "--bronze",
            "0.75",
            "--write-task",
        ]
    )
    assert rc == 0
    assert (tmp_path / "mle_cache" / "demo-comp" / "public" / "train.csv").is_file()
    assert (tmp_path / "mle_cache" / "demo-comp" / "private" / "test_labels.csv").is_file()
    yaml_path = fake_root / "tasks" / "mle_bench" / "demo-comp.yaml"
    assert yaml_path.is_file()

    # 2) --from-zip against existing task YAML with --force
    zip_path = _make_raw_kaggle_zip(tmp_path / "demo.zip", n_rows=25)
    rc2 = cli_main(
        [
            "prepare-mle",
            "mle_bench/demo-comp",
            "--from-zip",
            str(zip_path),
            "--id-col",
            "PassengerId",
            "--target-col",
            "Transported",
            "--force",
        ]
    )
    assert rc2 == 0
    with (tmp_path / "mle_cache" / "demo-comp" / "public" / "train.csv").open("r", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 20
