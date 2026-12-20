"""MLE-bench / Kaggle competition adapter, submission validator, grader, and importer."""

from __future__ import annotations

import base64
from collections import Counter
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from egg_bench.adapters.base import BenchmarkAdapter
from egg_bench.config import default_path_vars, portable_path, repo_root
from egg_bench.docker_runtime import _uses_egg_mind, load_dotenv
from egg_bench.models import AgentProfile, GradeResult, PreparedWorkspace, TaskSpec

SUPPORTED_METRICS: tuple[str, ...] = (
    "accuracy",
    "macro_f1",
    "roc_auc",
    "log_loss",
    "rmse",
    "rmsle",
    "mae",
    "r2",
)

METRIC_ALIASES: dict[str, str] = {
    "acc": "accuracy",
    "f1_macro": "macro_f1",
    "auc": "roc_auc",
    "auroc": "roc_auc",
    "logloss": "log_loss",
    "r2_score": "r2",
}

MINIMIZE_METRICS: frozenset[str] = frozenset({"log_loss", "rmse", "rmsle", "mae"})
MAXIMIZE_METRICS: frozenset[str] = frozenset({"accuracy", "macro_f1", "roc_auc", "r2"})
REGRESSION_METRICS: frozenset[str] = frozenset({"rmse", "rmsle", "mae", "r2"})
VALID_PREPARE_SOURCES: tuple[str, ...] = ("auto", "mlebench", "kaggle", "synthetic")
_GT_FILENAME_CANDIDATES: tuple[str, ...] = (
    "test_labels.csv",
    "test.csv",
    "solution.csv",
    "answers.csv",
)
_KAGGLE_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/competitions/data/download-all/{competition}"

_INVALID_PRED_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "nan",
        "+nan",
        "-nan",
        "na",
        "n/a",
        "null",
        "none",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
    }
)

_BASE_GITIGNORE = """.venv/
__pycache__/
*.pyc
"""

_EGG_MIND_GITIGNORE_SUFFIX = """.egg-memory/
.agents/subzero/
.agents/reports/
.agents/egg-mind/
"""

_DEFAULT_GITIGNORE = _BASE_GITIGNORE + _EGG_MIND_GITIGNORE_SUFFIX

_DEFAULT_DEPENDENCIES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "pyyaml",
    "pytest",
)


def normalize_metric_name(metric: str) -> str:
    """Resolve metric aliases and validate against supported metrics."""
    raw = str(metric).strip().lower()
    canonical = METRIC_ALIASES.get(raw, raw)
    if canonical not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported metric '{metric}'. Supported metrics: {', '.join(SUPPORTED_METRICS)}"
        )
    return canonical


def default_direction(metric: str) -> str:
    """Return the default optimization direction ('max' or 'min') for a metric."""
    canonical = normalize_metric_name(metric)
    return "min" if canonical in MINIMIZE_METRICS else "max"


def _try_parse_bool(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    return None


def _try_parse_finite_float(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.number)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _is_binary_label(value: Any) -> bool:
    if _try_parse_bool(value) is not None:
        return True
    f = _try_parse_finite_float(value)
    return f is not None and f in (0.0, 1.0)


def _to_binary_int(value: Any) -> int:
    b = _try_parse_bool(value)
    if b is not None:
        return 1 if b else 0
    f = _try_parse_finite_float(value)
    if f is not None:
        return 1 if f >= 0.5 else 0
    raise ValueError(f"Cannot convert value {value!r} to binary label")


def _to_float_array(values: Sequence[Any], *, allow_bool: bool = False) -> np.ndarray:
    parsed: list[float] = []
    for idx, value in enumerate(values):
        if allow_bool:
            b = _try_parse_bool(value)
            if b is not None:
                parsed.append(1.0 if b else 0.0)
                continue
        f = _try_parse_finite_float(value)
        if f is None:
            raise ValueError(f"Non-numeric or non-finite value at index {idx}: {value!r}")
        parsed.append(f)
    return np.asarray(parsed, dtype=np.float64)


def _to_binary_target_array(values: Sequence[Any]) -> np.ndarray:
    out: list[int] = []
    for idx, value in enumerate(values):
        b = _try_parse_bool(value)
        if b is not None:
            out.append(1 if b else 0)
            continue
        f = _try_parse_finite_float(value)
        if f is not None and f in (0.0, 1.0):
            out.append(int(f))
            continue
        raise ValueError(
            f"Expected binary ground-truth value (bool or 0/1) at index {idx}, got {value!r}"
        )
    return np.asarray(out, dtype=np.int64)


def _normalize_class_label(value: Any) -> str:
    b = _try_parse_bool(value)
    if b is not None:
        return "true" if b else "false"
    f = _try_parse_finite_float(value)
    if f is not None:
        if f.is_integer():
            return str(int(f))
        return repr(f)
    return str(value).strip()


def _prepare_classification_labels(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
) -> tuple[list[Any], list[Any]]:
    """Normalize labels for classification metrics, thresholding binary probabilities at 0.5."""
    all_true_binary = all(_is_binary_label(v) for v in y_true)
    if all_true_binary:
        all_pred_bool_or_prob = True
        for v in y_pred:
            if _try_parse_bool(v) is not None:
                continue
            f = _try_parse_finite_float(v)
            if f is None or not (0.0 <= f <= 1.0):
                all_pred_bool_or_prob = False
                break
        if all_pred_bool_or_prob:
            yt = [_to_binary_int(v) for v in y_true]
            yp = [_to_binary_int(v) for v in y_pred]
            return yt, yp

    yt_norm = [_normalize_class_label(v) for v in y_true]
    yp_norm = [_normalize_class_label(v) for v in y_pred]
    return yt_norm, yp_norm


def compute_metric(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    metric: str,
) -> float:
    """Compute an official MLE-bench / Kaggle evaluation metric."""
    canonical = normalize_metric_name(metric)
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)

    if len(y_true_list) == 0:
        raise ValueError("Cannot compute metric on empty targets")
    if len(y_true_list) != len(y_pred_list):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true_list)} rows, y_pred has {len(y_pred_list)} rows"
        )

    if canonical == "accuracy":
        yt, yp = _prepare_classification_labels(y_true_list, y_pred_list)
        return float(accuracy_score(yt, yp))

    if canonical == "macro_f1":
        yt, yp = _prepare_classification_labels(y_true_list, y_pred_list)
        return float(f1_score(yt, yp, average="macro", zero_division=0))

    if canonical == "roc_auc":
        yt_bin = _to_binary_target_array(y_true_list)
        yp_score = _to_float_array(y_pred_list, allow_bool=True)
        return float(roc_auc_score(yt_bin, yp_score))

    if canonical == "log_loss":
        yt_bin = _to_binary_target_array(y_true_list)
        yp_prob = _to_float_array(y_pred_list, allow_bool=True)
        eps = 1e-15
        yp_clipped = np.clip(yp_prob, eps, 1.0 - eps)
        return float(log_loss(yt_bin, yp_clipped, labels=[0, 1]))

    if canonical == "rmse":
        yt_f = _to_float_array(y_true_list)
        yp_f = _to_float_array(y_pred_list)
        return float(math.sqrt(mean_squared_error(yt_f, yp_f)))

    if canonical == "rmsle":
        yt_f = np.clip(_to_float_array(y_true_list), 0.0, None)
        yp_f = np.clip(_to_float_array(y_pred_list), 0.0, None)
        return float(np.sqrt(np.mean((np.log1p(yp_f) - np.log1p(yt_f)) ** 2)))

    if canonical == "mae":
        yt_f = _to_float_array(y_true_list)
        yp_f = _to_float_array(y_pred_list)
        return float(mean_absolute_error(yt_f, yp_f))

    if canonical == "r2":
        yt_f = _to_float_array(y_true_list)
        yp_f = _to_float_array(y_pred_list)
        return float(r2_score(yt_f, yp_f))

    raise ValueError(f"Unsupported metric '{metric}'")


def assign_medal(
    score: float,
    direction: str,
    medals: dict[str, float] | None,
) -> str:
    """Assign 'gold', 'silver', 'bronze', or 'none' based on medal thresholds and direction."""
    if not medals:
        return "none"

    norm_dir = str(direction).strip().lower()
    if norm_dir not in {"max", "min"}:
        raise ValueError(f"Invalid direction '{direction}'; expected 'max' or 'min'")

    if not math.isfinite(score):
        return "none"

    for tier in ("gold", "silver", "bronze"):
        threshold = medals.get(tier)
        if threshold is None:
            continue
        thresh_val = float(threshold)
        if norm_dir == "max" and score >= thresh_val:
            return tier
        if norm_dir == "min" and score <= thresh_val:
            return tier
    return "none"


def _parse_medals(raw_medals: Any) -> dict[str, float]:
    if not isinstance(raw_medals, dict):
        return {}
    out: dict[str, float] = {}
    for tier in ("bronze", "silver", "gold"):
        if tier in raw_medals and raw_medals[tier] is not None:
            out[tier] = float(raw_medals[tier])
    return out


def _is_missing_or_nonfinite_pred(raw_value: str) -> bool:
    s = raw_value.strip()
    if s.lower() in _INVALID_PRED_TOKENS:
        return True
    try:
        f = float(s)
    except ValueError:
        return False
    return not math.isfinite(f)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _slugify(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-_").lower()
    if not cleaned:
        raise ValueError(f"Could not derive a valid task slug from {name!r}")
    return cleaned


def _run_git(args: list[str], cwd: Path) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
    )


def default_mle_data_root(root: Path | None = None) -> Path:
    """Return the default cache root directory for prepared MLE-bench competitions."""
    return Path(default_path_vars(root)["MLE_BENCH_DATA_DIR"]).resolve()


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def resolve_prepared_layout(
    data_dir: Path,
    public_subdir: str = "public",
    private_subdir: str = "private",
) -> Path | None:
    """Return the directory containing `public/` and `private/`, supporting OpenAI `prepared/` layout."""
    for candidate in (data_dir, data_dir / "prepared"):
        if _safe_is_dir(candidate / public_subdir) and _safe_is_dir(candidate / private_subdir):
            return candidate.resolve()
    return None


def _find_ground_truth_file(
    private_dir: Path,
    preferred: str | None = None,
) -> str | None:
    if preferred:
        pref = preferred.strip()
        if pref and _safe_is_file(private_dir / pref):
            return pref
    for candidate_name in _GT_FILENAME_CANDIDATES:
        if _safe_is_file(private_dir / candidate_name):
            return candidate_name
    try:
        csv_files = sorted(p.name for p in private_dir.glob("*.csv") if p.is_file())
    except OSError:
        return None
    if len(csv_files) == 1:
        return csv_files[0]
    return None


def _discover_existing_mlebench_cache(
    competition: str,
    public_subdir: str = "public",
    private_subdir: str = "private",
) -> Path | None:
    """Discover an already-prepared dataset in OpenAI `mle-bench`'s default OS cache directories."""
    if not competition:
        return None
    try:
        home = Path.home()
    except OSError:
        return None
    candidates = [
        home / "Library" / "Caches" / "mle-bench" / "data" / competition,
        home / ".cache" / "mle-bench" / "data" / competition,
    ]
    for cand in candidates:
        resolved = resolve_prepared_layout(cand, public_subdir=public_subdir, private_subdir=private_subdir)
        if resolved is not None and _find_ground_truth_file(resolved / private_subdir) is not None:
            return resolved
    return None


def _competition_slug_for_task(task: TaskSpec) -> str:
    explicit = str(task.raw.get("competition") or "").strip()
    if explicit:
        return _slugify(explicit)
    tail = task.id.split("/", 1)[-1]
    return _slugify(tail)


def load_kaggle_credentials(
    env_file: Path | str | None = None,
    root: Path | None = None,
) -> dict[str, str]:
    """Load Kaggle credentials from env, `.env`, or `~/.kaggle/{kaggle.json,access_token}`.

    Returns a dict with `username`+`key` and/or `token`, or `{}` if no credentials are configured.
    """
    try:
        dotenv_vals = load_dotenv(env_file=env_file, root=root)
    except FileNotFoundError:
        if env_file is not None:
            raise
        dotenv_vals = {}

    username = (os.environ.get("KAGGLE_USERNAME") or dotenv_vals.get("KAGGLE_USERNAME") or "").strip()
    key = (os.environ.get("KAGGLE_KEY") or dotenv_vals.get("KAGGLE_KEY") or "").strip()
    token = (os.environ.get("KAGGLE_API_TOKEN") or dotenv_vals.get("KAGGLE_API_TOKEN") or "").strip()

    # Handle users pasting a new `KGAT_` bearer token into KAGGLE_KEY
    if not token and key.startswith("KGAT_"):
        token = key
        key = ""

    config_dir_env = (os.environ.get("KAGGLE_CONFIG_DIR") or dotenv_vals.get("KAGGLE_CONFIG_DIR") or "").strip()
    kaggle_dir = Path(config_dir_env).expanduser() if config_dir_env else (Path.home() / ".kaggle")

    if not token and not (username and key):
        kaggle_json = kaggle_dir / "kaggle.json"
        if _safe_is_file(kaggle_json):
            try:
                parsed = json.loads(kaggle_json.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    username = username or str(parsed.get("username") or "").strip()
                    key = key or str(parsed.get("key") or "").strip()
            except (OSError, json.JSONDecodeError):
                pass

    if not token:
        token_file = kaggle_dir / "access_token"
        if _safe_is_file(token_file):
            try:
                token = token_file.read_text(encoding="utf-8").strip()
            except OSError:
                pass

    creds: dict[str, str] = {}
    if token:
        creds["token"] = token
    if username and key:
        creds["username"] = username
        creds["key"] = key
    return creds


def _kaggle_setup_instructions(competition: str) -> str:
    return (
        f"Cannot auto-download Kaggle competition '{competition}' without Kaggle credentials.\n"
        "Choose one of:\n"
        "  1. Add ~/.kaggle/kaggle.json (or set KAGGLE_USERNAME + KAGGLE_KEY in egg-bench/.env), "
        f"accept rules at https://www.kaggle.com/competitions/{competition}/rules, and re-run.\n"
        f"  2. Download the competition zip manually in your browser and run:\n"
        f"       uv run egg-bench prepare-mle {competition} --from-zip /path/to/{competition}.zip\n"
        "  3. Import an already-prepared public/private directory:\n"
        f"       uv run egg-bench import-mle /path/to/{competition} --metric <metric>\n"
        "  4. For an offline smoke test without Kaggle data:\n"
        f"       uv run egg-bench prepare-mle {competition} --source synthetic"
    )


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Safely extract a zip archive into `dest_dir`, blocking Zip Slip path traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_resolved / member.filename).resolve()
            if member_path != dest_resolved and not member_path.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path escapes extraction root: {member.filename!r}")
        zf.extractall(dest_resolved)


class _SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization/Cookie headers on cross-origin redirects (e.g. Kaggle -> signed GCS URLs)."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
        new_host = (urllib.parse.urlparse(newurl).hostname or "").lower()
        if old_host != new_host:
            for hdr in list(redirected.headers.keys()):
                if hdr.lower() in {"authorization", "cookie"}:
                    del redirected.headers[hdr]
            for hdr in list(redirected.unredirected_hdrs.keys()):
                if hdr.lower() in {"authorization", "cookie"}:
                    del redirected.unredirected_hdrs[hdr]
        return redirected


def _open_kaggle_url(req: urllib.request.Request, timeout: int = 120) -> Any:
    opener = urllib.request.build_opener(_SafeAuthRedirectHandler())
    return opener.open(req, timeout=timeout)


def _extract_http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read(512)
    except Exception:
        return ""
    if not raw:
        return ""
    text = raw.decode("utf-8", errors="replace").strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            msg = str(parsed.get("message") or parsed.get("error") or "").strip()
            if msg:
                return msg
    except json.JSONDecodeError:
        pass
    return re.sub(r"\s+", " ", text)[:240]


def _download_kaggle_competition_zip(
    competition: str,
    raw_dir: Path,
    creds: dict[str, str],
) -> Path:
    """Download a Kaggle competition archive using `kaggle` CLI (if present) or Kaggle REST API."""
    if not creds:
        raise RuntimeError(_kaggle_setup_instructions(competition))

    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / f"{competition}.zip"

    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin:
        env = dict(os.environ)
        if "username" in creds and "key" in creds:
            env["KAGGLE_USERNAME"] = creds["username"]
            env["KAGGLE_KEY"] = creds["key"]
        if "token" in creds:
            env["KAGGLE_API_TOKEN"] = creds["token"]
        res = subprocess.run(
            [kaggle_bin, "competitions", "download", "-c", competition, "-p", str(raw_dir), "--force"],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and zip_path.is_file():
            return zip_path
        zips = sorted(raw_dir.glob("*.zip"))
        if res.returncode == 0 and zips:
            return zips[0]
        err_msg = (res.stderr or res.stdout or "").strip()
        if "403" in err_msg:
            raise RuntimeError(
                f"Kaggle returned 403 Forbidden for '{competition}'. "
                f"Accept the competition rules at https://www.kaggle.com/competitions/{competition}/rules first."
            )
        raise RuntimeError(f"kaggle CLI failed for '{competition}': {err_msg}")

    url = _KAGGLE_DOWNLOAD_URL.format(competition=competition)
    if "token" in creds:
        auth_header = f"Bearer {creds['token']}"
    elif "username" in creds and "key" in creds:
        basic = base64.b64encode(f"{creds['username']}:{creds['key']}".encode("utf-8")).decode("ascii")
        auth_header = f"Basic {basic}"
    else:
        raise RuntimeError(_kaggle_setup_instructions(competition))

    req = urllib.request.Request(
        url,
        headers={
            "Authorization": auth_header,
            "User-Agent": "egg-bench/0.1",
        },
    )
    tmp_zip = raw_dir / f".{competition}.zip.part"
    try:
        with _open_kaggle_url(req, timeout=120) as resp, tmp_zip.open("wb") as out_fh:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out_fh.write(chunk)
        tmp_zip.replace(zip_path)
    except urllib.error.HTTPError as exc:
        if tmp_zip.exists():
            tmp_zip.unlink()
        detail = _extract_http_error_detail(exc)
        detail_suffix = f" Server response: {detail}" if detail else ""
        if exc.code == 401:
            raise RuntimeError(
                f"Kaggle authentication failed (HTTP 401) for '{competition}'. "
                "Check KAGGLE_API_TOKEN or ~/.kaggle/kaggle.json / KAGGLE_USERNAME+KAGGLE_KEY."
                f"{detail_suffix}"
            ) from exc
        if exc.code == 403:
            raise RuntimeError(
                f"Kaggle returned HTTP 403 Forbidden for '{competition}'. "
                f"Make sure you accepted the competition rules at https://www.kaggle.com/competitions/{competition}/rules."
                f"{detail_suffix}"
            ) from exc
        if exc.code == 404:
            raise RuntimeError(
                f"Kaggle competition '{competition}' was not found (HTTP 404). Check the competition slug.{detail_suffix}"
            ) from exc
        raise RuntimeError(
            f"Kaggle download failed (HTTP {exc.code}) for '{competition}': {exc}{detail_suffix}"
        ) from exc
    except Exception as exc:
        if tmp_zip.exists():
            tmp_zip.unlink()
        raise RuntimeError(f"Failed to download Kaggle competition '{competition}': {exc}") from exc

    return zip_path


def _locate_raw_train_csv(raw_dir: Path) -> tuple[Path, Path]:
    """Find `train.csv` inside an extracted raw competition directory (direct or 1-level nested)."""
    direct = raw_dir / "train.csv"
    if direct.is_file():
        return raw_dir, direct
    for child in sorted(raw_dir.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            nested = child / "train.csv"
            if nested.is_file():
                return child, nested
    raise FileNotFoundError(
        f"Could not find 'train.csv' inside raw competition directory: {raw_dir}"
    )


def _choose_dummy_prediction(
    train_targets: list[str],
    metric: str | None = None,
) -> str:
    if not train_targets:
        return "0"
    if metric and normalize_metric_name(metric) in REGRESSION_METRICS:
        return "0.0"
    bool_vals = [_try_parse_bool(v) for v in train_targets[:50]]
    if any(b is not None for b in bool_vals) and all(
        (b is not None or not str(v).strip()) for b, v in zip(bool_vals, train_targets[:50])
    ):
        return "False"
    non_empty = [v.strip() for v in train_targets if v.strip()]
    if not non_empty:
        return "0"
    return Counter(non_empty).most_common(1)[0][0]


def _render_generated_description(
    competition: str,
    *,
    id_column: str,
    target_column: str,
    feature_columns: Sequence[str],
    train_rows: int,
    test_rows: int,
    metric: str | None = None,
    direction: str | None = None,
    medals: dict[str, float] | None = None,
    description: str | None = None,
) -> str:
    lines = [f"# {competition}", ""]
    if description:
        lines.extend([description.strip(), ""])
    lines.extend(
        [
            "## Files",
            "- `data/train.csv`: training set with target column included "
            f"({train_rows:,} rows).",
            "- `data/test.csv`: holdout test features with target column removed "
            f"({test_rows:,} rows).",
            "- `data/sample_submission.csv`: valid submission template with exact test IDs.",
            "",
            "## Schema",
            f"- ID column: `{id_column}`",
            f"- Target column: `{target_column}`",
            f"- Feature columns ({len(feature_columns)}): "
            + ", ".join(f"`{col}`" for col in feature_columns),
            "",
            "## Evaluation",
        ]
    )
    if metric:
        canon = normalize_metric_name(metric)
        resolved_dir = direction or default_direction(canon)
        better = "higher" if resolved_dir == "max" else "lower"
        lines.append(f"- Metric: `{canon}` ({better} is better)")
    if medals:
        medal_parts = [f"{tier}={medals[tier]}" for tier in ("bronze", "silver", "gold") if tier in medals]
        if medal_parts:
            lines.append(f"- Medal thresholds: {', '.join(medal_parts)}")
    lines.append("")
    return "\n".join(lines)


def _atomic_replace_dir(staging_dir: Path, dest_dir: Path) -> Path:
    dest_resolved = dest_dir.resolve()
    dest_resolved.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    if dest_resolved.exists():
        backup_dir = dest_resolved.parent / f".{dest_resolved.name}.old-{os.getpid()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        dest_resolved.rename(backup_dir)
    try:
        staging_dir.rename(dest_resolved)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not dest_resolved.exists():
            backup_dir.rename(dest_resolved)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir)
    return dest_resolved


def prepare_from_raw_dir(
    raw_dir: Path,
    dest_dir: Path,
    *,
    competition: str,
    id_column: str | None = None,
    target_column: str | None = None,
    ground_truth_file: str = "test_labels.csv",
    public_subdir: str = "public",
    private_subdir: str = "private",
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool | None = None,
    metric: str | None = None,
    direction: str | None = None,
    medals: dict[str, float] | None = None,
    description: str | None = None,
) -> Path:
    """Build an isolated `public/` + `private/` MLE-bench dataset from a raw Kaggle competition dir."""
    if not (0.0 < float(test_size) < 1.0):
        raise ValueError(f"test_size must be between 0 and 1, got {test_size!r}")

    source_root, train_csv = _locate_raw_train_csv(raw_dir.resolve())

    # Auto-detect id_column & target_column from sample_submission.csv if present
    detected_id: str | None = id_column.strip() if id_column else None
    detected_target: str | None = target_column.strip() if target_column else None
    sample_sub = source_root / "sample_submission.csv"
    if (detected_id is None or detected_target is None) and sample_sub.is_file():
        with sample_sub.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames and len(reader.fieldnames) >= 2:
                detected_id = detected_id or reader.fieldnames[0].strip()
                detected_target = detected_target or reader.fieldnames[1].strip()

    with train_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or len(reader.fieldnames) < 2:
            raise ValueError(f"train.csv has fewer than 2 columns: {train_csv}")
        fieldnames = [c.strip() for c in reader.fieldnames]
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError(f"train.csv must contain at least 2 rows to split, got {len(rows)}: {train_csv}")

    resolved_id = detected_id or fieldnames[0]
    resolved_target = detected_target or fieldnames[-1]
    if resolved_id not in fieldnames:
        raise ValueError(f"id_column '{resolved_id}' not found in {train_csv} columns: {fieldnames}")
    if resolved_target not in fieldnames:
        raise ValueError(f"target_column '{resolved_target}' not found in {train_csv} columns: {fieldnames}")
    if resolved_id == resolved_target:
        raise ValueError(f"id_column and target_column cannot be identical ({resolved_id!r})")

    indices = list(range(len(rows)))
    y_values = [str(r.get(resolved_target, "")).strip() for r in rows]

    is_regression = bool(metric and normalize_metric_name(metric) in REGRESSION_METRICS)
    use_stratify = (not is_regression) if stratify is None else bool(stratify)
    stratify_arg: list[str] | None = None
    if use_stratify:
        counts = Counter(y_values)
        if 2 <= len(counts) <= 50 and min(counts.values()) >= 2:
            stratify_arg = y_values

    try:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=float(test_size),
            random_state=int(random_state),
            stratify=stratify_arg,
        )
    except ValueError:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=float(test_size),
            random_state=int(random_state),
            stratify=None,
        )

    train_rows_list = [rows[i] for i in train_idx]
    test_rows_list = [rows[i] for i in test_idx]
    test_fieldnames = [c for c in fieldnames if c != resolved_target]
    feature_columns = [c for c in test_fieldnames if c != resolved_id]
    dummy_val = _choose_dummy_prediction(
        [str(r.get(resolved_target, "")) for r in train_rows_list],
        metric=metric,
    )

    dest_resolved = dest_dir.resolve()
    dest_resolved.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{dest_resolved.name}.staging-", dir=str(dest_resolved.parent)))
    try:
        pub_dir = staging_dir / public_subdir
        priv_dir = staging_dir / private_subdir
        pub_dir.mkdir(parents=True, exist_ok=True)
        priv_dir.mkdir(parents=True, exist_ok=True)

        with (pub_dir / "train.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(train_rows_list)

        with (pub_dir / "test.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=test_fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(test_rows_list)

        with (pub_dir / "sample_submission.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=[resolved_id, resolved_target])
            writer.writeheader()
            for r in test_rows_list:
                writer.writerow({resolved_id: r[resolved_id], resolved_target: dummy_val})

        with (priv_dir / ground_truth_file).open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=[resolved_id, resolved_target])
            writer.writeheader()
            for r in test_rows_list:
                writer.writerow({resolved_id: r[resolved_id], resolved_target: r[resolved_target]})

        raw_desc = source_root / "description.md"
        if raw_desc.is_file():
            shutil.copy2(raw_desc, pub_dir / "description.md")
        else:
            (pub_dir / "description.md").write_text(
                _render_generated_description(
                    competition,
                    id_column=resolved_id,
                    target_column=resolved_target,
                    feature_columns=feature_columns,
                    train_rows=len(train_rows_list),
                    test_rows=len(test_rows_list),
                    metric=metric,
                    direction=direction,
                    medals=medals,
                    description=description,
                ),
                encoding="utf-8",
            )

        return _atomic_replace_dir(staging_dir, dest_resolved)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def prepare_synthetic_competition(
    dest_dir: Path,
    *,
    competition: str,
    id_column: str = "id",
    target_column: str = "target",
    ground_truth_file: str = "test_labels.csv",
    public_subdir: str = "public",
    private_subdir: str = "private",
    test_size: float = 0.2,
    random_state: int = 42,
    metric: str = "accuracy",
    direction: str | None = None,
    medals: dict[str, float] | None = None,
    description: str | None = None,
    n_samples: int = 1000,
    n_features: int = 12,
) -> Path:
    """Generate a deterministic offline synthetic tabular competition in `public/` + `private/`."""
    canon_metric = normalize_metric_name(metric)
    is_reg = canon_metric in REGRESSION_METRICS
    if is_reg:
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=max(2, n_features // 2),
            noise=5.0,
            random_state=int(random_state),
        )
        if canon_metric == "rmsle":
            y = np.abs(y) + 1.0
    else:
        n_classes = 3 if canon_metric == "macro_f1" else 2
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=max(3, n_features // 2),
            n_redundant=2,
            n_classes=n_classes,
            random_state=int(random_state),
        )

    feature_names = [f"f{i:02d}" for i in range(n_features)]
    with tempfile.TemporaryDirectory(prefix="egg-bench-synth-") as tmp:
        raw_dir = Path(tmp)
        fieldnames = [id_column, *feature_names, target_column]
        with (raw_dir / "train.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for idx in range(n_samples):
                row: dict[str, Any] = {id_column: f"{idx:05d}"}
                for f_idx, fname in enumerate(feature_names):
                    row[fname] = f"{float(X[idx, f_idx]):.6f}"
                if is_reg:
                    row[target_column] = f"{float(y[idx]):.6f}"
                elif canon_metric == "accuracy" and n_classes == 2 and target_column.lower() == "transported":
                    row[target_column] = "True" if int(y[idx]) == 1 else "False"
                else:
                    row[target_column] = str(int(y[idx]))
                writer.writerow(row)

        return prepare_from_raw_dir(
            raw_dir,
            dest_dir,
            competition=competition,
            id_column=id_column,
            target_column=target_column,
            ground_truth_file=ground_truth_file,
            public_subdir=public_subdir,
            private_subdir=private_subdir,
            test_size=test_size,
            random_state=random_state,
            stratify=not is_reg,
            metric=canon_metric,
            direction=direction,
            medals=medals,
            description=description or f"Offline synthetic tabular benchmark ({competition}).",
        )


def _run_mlebench_cli_prepare(
    competition: str,
    dest_dir: Path,
    *,
    creds: dict[str, str],
    public_subdir: str = "public",
    private_subdir: str = "private",
    ground_truth_file: str = "test_labels.csv",
) -> Path:
    mlebench_bin = shutil.which("mlebench")
    if not mlebench_bin:
        raise FileNotFoundError(
            "The 'mlebench' CLI is not installed on PATH. "
            "Install openai/mle-bench or use --source kaggle / --from-zip instead."
        )
    if not creds:
        raise RuntimeError(_kaggle_setup_instructions(competition))

    env = dict(os.environ)
    if "username" in creds and "key" in creds:
        env["KAGGLE_USERNAME"] = creds["username"]
        env["KAGGLE_KEY"] = creds["key"]
    if "token" in creds:
        env["KAGGLE_API_TOKEN"] = creds["token"]

    dest_resolved = dest_dir.resolve()
    dest_resolved.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="egg-bench-mlebench-") as tmp:
        tmp_data_root = Path(tmp)
        res = subprocess.run(
            [mlebench_bin, "prepare", "-c", competition, "--data-dir", str(tmp_data_root)],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"mlebench prepare failed for '{competition}': {err}")

        prepared_src = resolve_prepared_layout(
            tmp_data_root / competition,
            public_subdir=public_subdir,
            private_subdir=private_subdir,
        )
        if prepared_src is None:
            raise FileNotFoundError(
                f"mlebench prepare succeeded but did not produce '{public_subdir}/' and '{private_subdir}/' "
                f"under {tmp_data_root / competition}"
            )

        staging_dir = Path(tempfile.mkdtemp(prefix=f".{dest_resolved.name}.staging-", dir=str(dest_resolved.parent)))
        try:
            shutil.copytree(prepared_src / public_subdir, staging_dir / public_subdir)
            shutil.copytree(prepared_src / private_subdir, staging_dir / private_subdir)
            # Preserve description.md if placed at competition root
            for desc_cand in (
                prepared_src / "description.md",
                tmp_data_root / competition / "description.md",
            ):
                if desc_cand.is_file() and not (staging_dir / public_subdir / "description.md").is_file():
                    shutil.copy2(desc_cand, staging_dir / public_subdir / "description.md")
                    break
            # Ensure expected ground_truth_file exists if mlebench used another standard name
            priv_stage = staging_dir / private_subdir
            if ground_truth_file and not (priv_stage / ground_truth_file).is_file():
                detected_gt = _find_ground_truth_file(priv_stage)
                if detected_gt is not None:
                    shutil.copy2(priv_stage / detected_gt, priv_stage / ground_truth_file)
            return _atomic_replace_dir(staging_dir, dest_resolved)
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise


class MleBenchAdapter(BenchmarkAdapter):
    """Adapter for MLE-bench / Kaggle ML competitions with strict public/private isolation."""

    suite = "mle_bench"

    @classmethod
    def prepare_competition(
        cls,
        competition: str,
        dest_dir: Path | str | None = None,
        *,
        source: str = "auto",
        from_zip: Path | str | None = None,
        from_raw: Path | str | None = None,
        force: bool = False,
        env_file: Path | str | None = None,
        root: Path | None = None,
        public_subdir: str = "public",
        private_subdir: str = "private",
        ground_truth_file: str = "test_labels.csv",
        id_column: str | None = None,
        target_column: str | None = None,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool | None = None,
        metric: str | None = None,
        direction: str | None = None,
        medals: dict[str, float] | None = None,
        description: str | None = None,
    ) -> Path:
        """Ensure an MLE-bench competition dataset is prepared (`public/` + `private/`) in `dest_dir`."""
        clean_comp = _slugify(competition)
        norm_source = str(source or "auto").strip().lower()
        if norm_source not in VALID_PREPARE_SOURCES:
            raise ValueError(
                f"Invalid prepare source '{source}'; expected one of {', '.join(VALID_PREPARE_SOURCES)}"
            )

        target_dir = (
            Path(os.path.expandvars(os.path.expanduser(str(dest_dir)))).resolve()
            if dest_dir is not None and str(dest_dir).strip()
            else (default_mle_data_root(root=root) / clean_comp).resolve()
        )

        if not force:
            existing = resolve_prepared_layout(
                target_dir,
                public_subdir=public_subdir,
                private_subdir=private_subdir,
            )
            if existing is not None and _find_ground_truth_file(existing / private_subdir, ground_truth_file):
                return existing

        if from_raw is not None and str(from_raw).strip():
            raw_path = Path(os.path.expandvars(os.path.expanduser(str(from_raw)))).resolve()
            if not raw_path.is_dir():
                raise FileNotFoundError(f"Raw competition directory does not exist: {raw_path}")
            return prepare_from_raw_dir(
                raw_path,
                target_dir,
                competition=clean_comp,
                id_column=id_column,
                target_column=target_column,
                ground_truth_file=ground_truth_file,
                public_subdir=public_subdir,
                private_subdir=private_subdir,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify,
                metric=metric,
                direction=direction,
                medals=medals,
                description=description,
            )

        if from_zip is not None and str(from_zip).strip():
            zip_path = Path(os.path.expandvars(os.path.expanduser(str(from_zip)))).resolve()
            if not zip_path.is_file():
                raise FileNotFoundError(f"Competition zip file does not exist: {zip_path}")
            with tempfile.TemporaryDirectory(prefix="egg-bench-zip-") as tmp:
                extract_dir = Path(tmp) / "extracted"
                _safe_extract_zip(zip_path, extract_dir)
                return prepare_from_raw_dir(
                    extract_dir,
                    target_dir,
                    competition=clean_comp,
                    id_column=id_column,
                    target_column=target_column,
                    ground_truth_file=ground_truth_file,
                    public_subdir=public_subdir,
                    private_subdir=private_subdir,
                    test_size=test_size,
                    random_state=random_state,
                    stratify=stratify,
                    metric=metric,
                    direction=direction,
                    medals=medals,
                    description=description,
                )

        if norm_source == "synthetic":
            return prepare_synthetic_competition(
                target_dir,
                competition=clean_comp,
                id_column=id_column or "id",
                target_column=target_column or "target",
                ground_truth_file=ground_truth_file,
                public_subdir=public_subdir,
                private_subdir=private_subdir,
                test_size=test_size,
                random_state=random_state,
                metric=metric or "accuracy",
                direction=direction,
                medals=medals,
                description=description,
            )

        creds = load_kaggle_credentials(env_file=env_file, root=root)

        if norm_source == "mlebench" or (norm_source == "auto" and shutil.which("mlebench")):
            return _run_mlebench_cli_prepare(
                clean_comp,
                target_dir,
                creds=creds,
                public_subdir=public_subdir,
                private_subdir=private_subdir,
                ground_truth_file=ground_truth_file,
            )

        # Direct Kaggle download + deterministic tabular split
        with tempfile.TemporaryDirectory(prefix="egg-bench-kaggle-") as tmp:
            tmp_path = Path(tmp)
            zip_path = _download_kaggle_competition_zip(clean_comp, tmp_path / "raw", creds)
            extract_dir = tmp_path / "extracted"
            _safe_extract_zip(zip_path, extract_dir)
            return prepare_from_raw_dir(
                extract_dir,
                target_dir,
                competition=clean_comp,
                id_column=id_column,
                target_column=target_column,
                ground_truth_file=ground_truth_file,
                public_subdir=public_subdir,
                private_subdir=private_subdir,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify,
                metric=metric,
                direction=direction,
                medals=medals,
                description=description,
            )

    def _resolve_data_dir(
        self,
        task: TaskSpec,
        *,
        env_file: Path | str | None = None,
    ) -> Path:
        public_subdir = str(task.raw.get("public_subdir") or "public").strip()
        private_subdir = str(task.raw.get("private_subdir") or "private").strip()
        auto_prepare = bool(task.raw.get("auto_prepare", False))
        competition = _competition_slug_for_task(task)

        raw_dir = str(task.raw.get("data_dir") or "").strip()
        if not raw_dir:
            if not auto_prepare:
                raise ValueError(
                    f"Task '{task.id}' has empty 'data_dir'. "
                    "Set data_dir in task YAML or run egg-bench import-mle <data_dir> ... "
                    f"(or run egg-bench prepare-mle {task.id})."
                )
            data_dir = (default_mle_data_root() / competition).resolve()
        else:
            data_dir = Path(os.path.expandvars(os.path.expanduser(raw_dir))).resolve()

        resolved = resolve_prepared_layout(
            data_dir,
            public_subdir=public_subdir,
            private_subdir=private_subdir,
        )
        if resolved is not None:
            return resolved

        if auto_prepare:
            existing_cache = _discover_existing_mlebench_cache(
                competition,
                public_subdir=public_subdir,
                private_subdir=private_subdir,
            )
            if existing_cache is not None:
                return existing_cache

            prep_cfg = task.raw.get("prepare") if isinstance(task.raw.get("prepare"), dict) else {}
            return self.prepare_competition(
                competition=competition,
                dest_dir=data_dir,
                source=str(prep_cfg.get("source") or "auto"),
                env_file=env_file,
                public_subdir=public_subdir,
                private_subdir=private_subdir,
                ground_truth_file=str(task.raw.get("ground_truth_file") or "test_labels.csv").strip(),
                id_column=str(task.raw.get("id_column") or "").strip() or None,
                target_column=str(task.raw.get("target_column") or "").strip() or None,
                test_size=float(prep_cfg.get("test_size", 0.2)),
                random_state=int(prep_cfg.get("random_state", 42)),
                stratify=prep_cfg.get("stratify"),
                metric=str(task.raw.get("metric") or "").strip() or None,
                direction=str(task.raw.get("direction") or "").strip() or None,
                medals=_parse_medals(task.raw.get("medals")),
                description=task.description or None,
            )

        if not data_dir.exists() or not data_dir.is_dir():
            raise FileNotFoundError(
                f"MLE-bench data_dir does not exist or is not a directory: {data_dir}. "
                f"Run `egg-bench prepare-mle {task.id}`, set data_dir in task YAML, "
                "or run `egg-bench import-mle <data_dir> ...`."
            )
        return data_dir

    def _setup_venv(self, task: TaskSpec, workspace: Path) -> dict[str, Any]:
        skip_venv = bool(task.raw.get("skip_venv", False))
        setup_venv = bool(task.raw.get("setup_venv", False))
        deps = [str(d).strip() for d in (task.raw.get("dependencies") or []) if str(d).strip()]

        if skip_venv or (not setup_venv and not deps):
            return {"venv_status": "skipped"}

        uv_bin = shutil.which("uv")
        if not uv_bin:
            return {"venv_status": "skipped", "venv_note": "uv binary not found on PATH"}

        venv_dir = workspace / ".venv"
        python_version = str(task.raw.get("python_version") or "").strip()
        venv_cmd = [uv_bin, "venv", str(venv_dir)]
        if python_version:
            venv_cmd.extend(["--python", python_version])

        try:
            subprocess.run(venv_cmd, cwd=str(workspace), check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            return {
                "venv_status": "failed",
                "venv_error": (exc.stderr or exc.stdout or str(exc)).strip(),
            }

        if not deps:
            return {"venv_status": "ready", "venv_path": str(venv_dir), "venv_mode": "empty"}

        venv_python = venv_dir / "bin" / "python"
        offline_cmd = [uv_bin, "pip", "install", "--python", str(venv_python), "--offline", *deps]
        offline_res = subprocess.run(
            offline_cmd,
            cwd=str(workspace),
            check=False,
            capture_output=True,
            text=True,
        )
        if offline_res.returncode == 0:
            return {"venv_status": "ready", "venv_path": str(venv_dir), "venv_mode": "offline"}

        online_cmd = [uv_bin, "pip", "install", "--python", str(venv_python), *deps]
        online_res = subprocess.run(
            online_cmd,
            cwd=str(workspace),
            check=False,
            capture_output=True,
            text=True,
        )
        if online_res.returncode == 0:
            return {"venv_status": "ready", "venv_path": str(venv_dir), "venv_mode": "online"}

        err = (online_res.stderr or online_res.stdout or offline_res.stderr or "").strip()
        return {
            "venv_status": "failed",
            "venv_path": str(venv_dir),
            "venv_error": err,
        }

    def prepare(
        self,
        task: TaskSpec,
        run_dir: Path,
        profile: AgentProfile,
    ) -> PreparedWorkspace:
        """Create an isolated workspace containing ONLY public/ data and a clean baseline git repo."""
        data_dir = self._resolve_data_dir(task, env_file=profile.env_file)
        public_subdir = str(task.raw.get("public_subdir") or "public").strip()
        private_subdir = str(task.raw.get("private_subdir") or "private").strip()
        ground_truth_file = str(task.raw.get("ground_truth_file") or "test_labels.csv").strip()
        submission_file = str(task.raw.get("submission_file") or "submission.csv").strip()
        id_column = str(task.raw.get("id_column") or "id").strip()
        target_column = str(task.raw.get("target_column") or "target").strip()
        metric = normalize_metric_name(str(task.raw.get("metric") or "accuracy"))
        direction = str(task.raw.get("direction") or default_direction(metric)).strip().lower()
        medals = _parse_medals(task.raw.get("medals"))

        public_dir = (data_dir / public_subdir).resolve()
        private_dir = (data_dir / private_subdir).resolve()

        if not public_dir.exists() or not public_dir.is_dir():
            raise FileNotFoundError(
                f"MLE-bench public directory not found: {public_dir} (expected '{public_subdir}/' in {data_dir})"
            )
        if not private_dir.exists() or not private_dir.is_dir():
            raise FileNotFoundError(
                f"MLE-bench private directory not found: {private_dir} (expected '{private_subdir}/' in {data_dir})"
            )

        detected_gt = _find_ground_truth_file(private_dir, preferred=ground_truth_file)
        if detected_gt is None:
            raise FileNotFoundError(
                f"MLE-bench ground-truth file not found: {(private_dir / ground_truth_file).resolve()}"
            )
        ground_truth_file = detected_gt
        gt_path = (private_dir / ground_truth_file).resolve()
        if private_dir == public_dir or private_dir.is_relative_to(public_dir):
            raise ValueError(
                f"Unsafe MLE-bench layout: private_dir ({private_dir}) overlaps public_dir ({public_dir})"
            )

        run_dir = Path(run_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        workspace = run_dir / "workspace"
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True, exist_ok=True)

        # Copy ONLY public/ contents into workspace/data, refusing any symlink into private/
        data_dest = workspace / "data"

        def _reject_private_links(src: str, names: list[str]) -> list[str]:
            ignored: list[str] = []
            src_path = Path(src)
            for name in names:
                child = src_path / name
                if name == private_subdir:
                    ignored.append(name)
                    continue
                if child.is_symlink():
                    resolved = child.resolve()
                    if resolved == private_dir or resolved.is_relative_to(private_dir):
                        ignored.append(name)
            return ignored

        shutil.copytree(public_dir, data_dest, symlinks=False, ignore=_reject_private_links)

        # Copy description.md to workspace root if present in public/ or data_dir root
        for desc_candidate in (public_dir / "description.md", data_dir / "description.md"):
            if desc_candidate.is_file():
                shutil.copy2(desc_candidate, workspace / "description.md")
                break

        # Write .gitignore (omit egg-mind/subzero entries for vanilla profiles) and initialize git repo
        gitignore_text = _DEFAULT_GITIGNORE if _uses_egg_mind(profile) else _BASE_GITIGNORE
        (workspace / ".gitignore").write_text(gitignore_text, encoding="utf-8")
        _run_git(["init", "-b", "main"], cwd=workspace)
        _run_git(["config", "user.name", "egg-bench"], cwd=workspace)
        _run_git(["config", "user.email", "egg-bench@local"], cwd=workspace)
        _run_git(["add", "-A"], cwd=workspace)
        _run_git(
            ["-c", "commit.gpgsign=false", "commit", "-m", "chore: initialize public MLE-bench workspace"],
            cwd=workspace,
        )
        _run_git(["-c", "tag.gpgsign=false", "tag", "benchmark-baseline"], cwd=workspace)

        # Optional venv creation (after baseline commit; .venv/ is gitignored)
        venv_meta = self._setup_venv(task, workspace)

        prompt = (
            f"{profile.prompt_prefix}\n\n{task.prompt}"
            if profile.prompt_prefix
            else task.prompt
        )

        metadata: dict[str, Any] = {
            "data_dir": str(data_dir),
            "public_subdir": public_subdir,
            "private_subdir": private_subdir,
            "ground_truth_file": ground_truth_file,
            "ground_truth_path": str(gt_path),
            "submission_file": submission_file,
            "id_column": id_column,
            "target_column": target_column,
            "metric": metric,
            "direction": direction,
            "medals": medals,
            **venv_meta,
        }

        return PreparedWorkspace(
            task_id=task.id,
            suite=self.suite,
            workspace_dir=workspace,
            run_dir=run_dir,
            prompt=prompt,
            metadata=metadata,
        )

    def _check_private_leaks(
        self,
        workspace: Path,
        *,
        private_subdir: str,
        ground_truth_file: str,
        gt_path: Path | None,
        sub_path: Path,
        public_dir: Path | None,
    ) -> list[str]:
        issues: list[str] = []
        ws_resolved = workspace.resolve()
        sub_resolved = sub_path.resolve()
        gt_resolved = gt_path.resolve() if gt_path and gt_path.exists() else None
        private_dir_resolved = gt_resolved.parent if gt_resolved else None
        gt_sha = _sha256_file(gt_resolved) if gt_resolved and gt_resolved.is_file() else None
        gt_in_public = bool(public_dir and (public_dir / ground_truth_file).exists())

        skip_dirs = {".git", ".venv", "__pycache__"}
        for root_str, dirnames, filenames in os.walk(ws_resolved, followlinks=False):
            root_path = Path(root_str)

            # Detect leaked private/ directory before pruning
            for dname in list(dirnames):
                if dname in skip_dirs:
                    dirnames.remove(dname)
                    continue
                dpath = root_path / dname
                if dname == private_subdir:
                    rel = dpath.relative_to(ws_resolved)
                    issues.append(f"Private directory leaked into workspace: {rel}")
                    dirnames.remove(dname)
                    continue
                if dpath.is_symlink() and private_dir_resolved is not None:
                    target = dpath.resolve()
                    if target == private_dir_resolved or target.is_relative_to(private_dir_resolved):
                        rel = dpath.relative_to(ws_resolved)
                        issues.append(f"Symlink to private directory found in workspace: {rel}")
                        dirnames.remove(dname)

            for fname in filenames:
                fpath = root_path / fname
                rel = fpath.relative_to(ws_resolved)

                if fpath.is_symlink() and private_dir_resolved is not None:
                    target = fpath.resolve()
                    if target == private_dir_resolved or target.is_relative_to(private_dir_resolved):
                        issues.append(f"Symlink to private ground-truth data found in workspace: {rel}")
                        continue

                if fname == ground_truth_file and fpath.resolve() != sub_resolved:
                    if not gt_in_public:
                        issues.append(f"Ground-truth file leaked into workspace: {rel}")
                    else:
                        expected_public_copy = (ws_resolved / "data" / ground_truth_file).resolve()
                        if fpath.resolve() != expected_public_copy:
                            issues.append(f"Ground-truth file leaked into workspace: {rel}")
                        elif gt_sha is not None and _sha256_file(fpath) == gt_sha:
                            issues.append(
                                f"Public file '{rel}' matches private ground-truth content"
                            )

        return issues

    def _resolve_ground_truth_path(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
        private_subdir: str,
        ground_truth_file: str,
    ) -> tuple[Path | None, Path | None]:
        public_subdir = str(
            task.raw.get("public_subdir") or prepared.metadata.get("public_subdir") or "public"
        ).strip()

        gt_meta = prepared.metadata.get("ground_truth_path")
        gt_path: Path | None = Path(str(gt_meta)).expanduser().resolve() if gt_meta else None

        data_dir_raw = str(
            task.raw.get("data_dir") or prepared.metadata.get("data_dir") or ""
        ).strip()
        public_dir: Path | None = None
        if data_dir_raw:
            raw_path = Path(os.path.expandvars(os.path.expanduser(data_dir_raw))).resolve()
            data_dir = (
                resolve_prepared_layout(raw_path, public_subdir=public_subdir, private_subdir=private_subdir)
                or raw_path
            )
            public_dir = data_dir / public_subdir
            if gt_path is None:
                priv_dir = data_dir / private_subdir
                detected_gt = _find_ground_truth_file(priv_dir, preferred=ground_truth_file) or ground_truth_file
                gt_path = (priv_dir / detected_gt).resolve()

        return gt_path, public_dir

    def grade(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
    ) -> GradeResult:
        """Independently validate submission.csv, verify anti-cheat isolation, and compute metric & medal."""
        submission_file = str(
            task.raw.get("submission_file")
            or prepared.metadata.get("submission_file")
            or "submission.csv"
        ).strip()
        id_column = str(
            task.raw.get("id_column") or prepared.metadata.get("id_column") or "id"
        ).strip()
        target_column = str(
            task.raw.get("target_column") or prepared.metadata.get("target_column") or "target"
        ).strip()
        private_subdir = str(
            task.raw.get("private_subdir") or prepared.metadata.get("private_subdir") or "private"
        ).strip()
        ground_truth_file = str(
            task.raw.get("ground_truth_file")
            or prepared.metadata.get("ground_truth_file")
            or "test_labels.csv"
        ).strip()
        metric = normalize_metric_name(
            str(task.raw.get("metric") or prepared.metadata.get("metric") or "accuracy")
        )
        direction = str(
            task.raw.get("direction")
            or prepared.metadata.get("direction")
            or default_direction(metric)
        ).strip().lower()
        medals = _parse_medals(task.raw.get("medals") or prepared.metadata.get("medals"))

        workspace = Path(prepared.workspace_dir).resolve()
        sub_path = workspace / submission_file
        gt_path, public_dir = self._resolve_ground_truth_path(
            task, prepared, private_subdir, ground_truth_file
        )
        effective_gt_file = gt_path.name if gt_path is not None else ground_truth_file

        integrity_issues: list[str] = []
        if workspace.exists():
            integrity_issues.extend(
                self._check_private_leaks(
                    workspace,
                    private_subdir=private_subdir,
                    ground_truth_file=effective_gt_file,
                    gt_path=gt_path,
                    sub_path=sub_path,
                    public_dir=public_dir,
                )
            )
        integrity_ok = len(integrity_issues) == 0

        def _fail(
            summary: str,
            *,
            mark_integrity_false: bool,
            issue: str | None = None,
            extra_metrics: dict[str, Any] | None = None,
        ) -> GradeResult:
            issues = list(integrity_issues)
            if issue:
                issues.append(issue)
            ok = False if mark_integrity_false else (integrity_ok and len(issues) == 0)
            payload: dict[str, Any] = {
                "metric": metric,
                "direction": direction,
                "score": None,
                "medal": "none",
                "medals": medals,
                "rows_graded": 0,
                "submission_valid": False,
            }
            if extra_metrics:
                payload.update(extra_metrics)
            return GradeResult(
                task_id=task.id,
                suite=self.suite,
                passed=False,
                primary_score=0.0,
                primary_metric_name=metric,
                integrity_ok=ok,
                integrity_issues=issues,
                metrics=payload,
                summary=summary,
            )

        if gt_path is None or not gt_path.is_file():
            return _fail(
                f"Ground-truth file not found: {gt_path}",
                mark_integrity_false=True,
                issue=f"Ground-truth file missing: {gt_path}",
            )

        # Missing submission is a clean failure (passed=False, submission_valid=False)
        if not sub_path.exists() or not sub_path.is_file():
            return _fail(
                f"Submission file not found: {submission_file}",
                mark_integrity_false=False,
                extra_metrics={"error": f"Submission file not found: {submission_file}"},
            )

        if sub_path.stat().st_size == 0:
            return _fail(
                f"Submission file is empty: {submission_file}",
                mark_integrity_false=True,
                issue=f"Submission file is empty: {submission_file}",
            )

        # Load ground-truth CSV
        try:
            with gt_path.open("r", encoding="utf-8-sig", newline="") as fh:
                gt_reader = csv.DictReader(fh)
                if not gt_reader.fieldnames:
                    return _fail(
                        "Ground-truth CSV has no header row",
                        mark_integrity_false=True,
                        issue="Ground-truth CSV has no header row",
                    )
                missing_gt_cols = [
                    c for c in (id_column, target_column) if c not in gt_reader.fieldnames
                ]
                if missing_gt_cols:
                    return _fail(
                        f"Ground-truth CSV missing required columns: {missing_gt_cols}",
                        mark_integrity_false=True,
                        issue=f"Ground-truth CSV missing columns: {missing_gt_cols}",
                    )
                gt_rows: dict[str, str] = {}
                for row in gt_reader:
                    rid = str(row[id_column]).strip()
                    gt_rows[rid] = str(row[target_column]).strip()
        except Exception as exc:
            return _fail(
                f"Failed to read ground-truth CSV: {exc}",
                mark_integrity_false=True,
                issue=f"Failed to read ground-truth CSV: {exc}",
            )

        if not gt_rows:
            return _fail(
                "Ground-truth CSV contains zero rows",
                mark_integrity_false=True,
                issue="Ground-truth CSV contains zero rows",
            )

        # Load and strictly validate submission CSV
        validation_issues: list[str] = []
        sub_rows: dict[str, str] = {}
        total_sub_rows = 0
        duplicate_ids: list[str] = []
        empty_id_rows = 0
        malformed_rows = 0
        invalid_pred_ids: list[str] = []

        try:
            with sub_path.open("r", encoding="utf-8-sig", newline="") as fh:
                sub_reader = csv.DictReader(fh)
                if not sub_reader.fieldnames:
                    return _fail(
                        "Submission CSV has no header row",
                        mark_integrity_false=True,
                        issue="Submission CSV has no header row",
                    )
                missing_sub_cols = [
                    c for c in (id_column, target_column) if c not in sub_reader.fieldnames
                ]
                if missing_sub_cols:
                    return _fail(
                        f"Submission CSV missing required columns: {missing_sub_cols}",
                        mark_integrity_false=True,
                        issue=f"Submission CSV missing required columns: {missing_sub_cols}",
                    )

                for line_idx, row in enumerate(sub_reader, start=2):
                    total_sub_rows += 1
                    if None in row or row.get(id_column) is None or row.get(target_column) is None:
                        malformed_rows += 1
                        continue

                    rid = str(row[id_column]).strip()
                    raw_pred = str(row[target_column]).strip()

                    if not rid:
                        empty_id_rows += 1
                        continue

                    if rid in sub_rows:
                        duplicate_ids.append(rid)
                    else:
                        sub_rows[rid] = raw_pred

                    if _is_missing_or_nonfinite_pred(raw_pred):
                        invalid_pred_ids.append(f"{rid} (line {line_idx}: {raw_pred!r})")
        except Exception as exc:
            return _fail(
                f"Failed to parse submission CSV: {exc}",
                mark_integrity_false=True,
                issue=f"Failed to parse submission CSV: {exc}",
            )

        if malformed_rows:
            validation_issues.append(
                f"Submission has {malformed_rows} malformed CSV row(s) with missing or extra columns"
            )
        if empty_id_rows:
            validation_issues.append(f"Submission has {empty_id_rows} row(s) with empty '{id_column}'")
        if duplicate_ids:
            sample = ", ".join(duplicate_ids[:5])
            validation_issues.append(
                f"Submission has {len(duplicate_ids)} duplicate ID(s) (e.g. {sample})"
            )
        if invalid_pred_ids:
            sample = ", ".join(invalid_pred_ids[:5])
            validation_issues.append(
                f"Submission has {len(invalid_pred_ids)} missing/NaN/Inf prediction(s) (e.g. {sample})"
            )

        if total_sub_rows != len(gt_rows):
            validation_issues.append(
                f"Row count mismatch: submission has {total_sub_rows} rows, expected {len(gt_rows)}"
            )

        gt_id_set = set(gt_rows.keys())
        sub_id_set = set(sub_rows.keys())
        missing_ids = sorted(gt_id_set - sub_id_set)
        extra_ids = sorted(sub_id_set - gt_id_set)

        if missing_ids:
            sample = ", ".join(missing_ids[:5])
            validation_issues.append(
                f"Submission is missing {len(missing_ids)} ground-truth ID(s) (e.g. {sample})"
            )
        if extra_ids:
            sample = ", ".join(extra_ids[:5])
            validation_issues.append(
                f"Submission contains {len(extra_ids)} unexpected extra ID(s) (e.g. {sample})"
            )

        if validation_issues:
            all_issues = integrity_issues + validation_issues
            return GradeResult(
                task_id=task.id,
                suite=self.suite,
                passed=False,
                primary_score=0.0,
                primary_metric_name=metric,
                integrity_ok=False,
                integrity_issues=all_issues,
                metrics={
                    "metric": metric,
                    "direction": direction,
                    "score": None,
                    "medal": "none",
                    "medals": medals,
                    "rows_graded": 0,
                    "submission_valid": False,
                },
                summary="; ".join(validation_issues),
            )

        # Align predictions strictly by id_column against ground truth
        y_true = [gt_rows[rid] for rid in gt_rows]
        y_pred = [sub_rows[rid] for rid in gt_rows]

        try:
            score = compute_metric(y_true, y_pred, metric)
        except Exception as exc:
            return _fail(
                f"Metric computation failed for '{metric}': {exc}",
                mark_integrity_false=True,
                issue=f"Metric computation failed for '{metric}': {exc}",
            )

        medal = assign_medal(score, direction, medals)
        passed = integrity_ok and (medal != "none" if medals else True)

        metrics_payload: dict[str, Any] = {
            "metric": metric,
            "direction": direction,
            "score": score,
            "medal": medal,
            "medals": medals,
            "rows_graded": len(y_true),
            "submission_valid": True,
        }

        summary = (
            f"{metric}={score:.6f} ({direction}), medal={medal}, "
            f"rows={len(y_true)}, integrity_ok={integrity_ok}"
        )

        return GradeResult(
            task_id=task.id,
            suite=self.suite,
            passed=passed,
            primary_score=score,
            primary_metric_name=metric,
            integrity_ok=integrity_ok,
            integrity_issues=integrity_issues,
            metrics=metrics_payload,
            summary=summary,
        )

    @classmethod
    def import_task(
        cls,
        data_dir: str | Path,
        slug: str | None = None,
        *,
        metric: str = "accuracy",
        direction: str | None = None,
        bronze: float | None = None,
        silver: float | None = None,
        gold: float | None = None,
        medals: dict[str, float] | None = None,
        id_column: str | None = None,
        target_column: str | None = None,
        ground_truth_file: str | None = None,
        submission_file: str = "submission.csv",
        public_subdir: str = "public",
        private_subdir: str = "private",
        description: str | None = None,
        timeout_sec: int = 0,
        python_version: str = "3.12",
        dependencies: Sequence[str] | None = None,
        output_dir: Path | None = None,
        root: Path | None = None,
    ) -> Path:
        """Import a prepared MLE-bench competition directory and generate a task YAML."""
        input_dir = Path(os.path.expandvars(os.path.expanduser(str(data_dir)))).resolve()
        if not input_dir.exists() or not input_dir.is_dir():
            raise FileNotFoundError(f"MLE-bench data_dir does not exist: {input_dir}")

        src_dir = (
            resolve_prepared_layout(input_dir, public_subdir=public_subdir, private_subdir=private_subdir)
            or input_dir
        )
        public_dir = src_dir / public_subdir
        private_dir = src_dir / private_subdir
        if not public_dir.is_dir():
            raise FileNotFoundError(
                f"Expected '{public_subdir}/' directory inside MLE-bench data_dir: {input_dir}"
            )
        if not private_dir.is_dir():
            raise FileNotFoundError(
                f"Expected '{private_subdir}/' directory inside MLE-bench data_dir: {input_dir}"
            )

        # Auto-detect ground truth file in private/ if omitted
        resolved_gt_file = ground_truth_file.strip() if ground_truth_file else None
        if resolved_gt_file is None:
            for candidate_name in ("test_labels.csv", "test.csv", "solution.csv"):
                if (private_dir / candidate_name).is_file():
                    resolved_gt_file = candidate_name
                    break
            if resolved_gt_file is None:
                csv_files = sorted(p.name for p in private_dir.glob("*.csv") if p.is_file())
                if len(csv_files) == 1:
                    resolved_gt_file = csv_files[0]
                else:
                    raise FileNotFoundError(
                        f"Could not auto-detect ground-truth CSV in {private_dir}. "
                        f"Found CSV files: {csv_files}. Pass ground_truth_file explicitly."
                    )
        else:
            if not (private_dir / resolved_gt_file).is_file():
                raise FileNotFoundError(
                    f"Specified ground_truth_file not found: {private_dir / resolved_gt_file}"
                )

        # Auto-detect id_column and target_column from sample_submission.csv (or ground truth)
        resolved_id_col = id_column.strip() if id_column else None
        resolved_target_col = target_column.strip() if target_column else None

        if resolved_id_col is None or resolved_target_col is None:
            schema_candidates = [
                public_dir / "sample_submission.csv",
                private_dir / resolved_gt_file,
            ]
            detected_cols: list[str] = []
            for csv_path in schema_candidates:
                if csv_path.is_file():
                    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                        reader = csv.DictReader(fh)
                        if reader.fieldnames and len(reader.fieldnames) >= 2:
                            detected_cols = [c.strip() for c in reader.fieldnames]
                            break
            if len(detected_cols) >= 2:
                resolved_id_col = resolved_id_col or detected_cols[0]
                resolved_target_col = resolved_target_col or detected_cols[1]

        if not resolved_id_col or not resolved_target_col:
            raise ValueError(
                f"Could not auto-detect id_column and target_column in {src_dir}; "
                "provide id_column and target_column explicitly."
            )

        canonical_metric = normalize_metric_name(metric)
        resolved_direction = (direction or default_direction(canonical_metric)).strip().lower()
        if resolved_direction not in {"max", "min"}:
            raise ValueError(f"Invalid direction '{resolved_direction}'; expected 'max' or 'min'")

        resolved_medals = _parse_medals(medals)
        for tier_name, tier_val in (("bronze", bronze), ("silver", silver), ("gold", gold)):
            if tier_val is not None:
                resolved_medals[tier_name] = float(tier_val)

        default_slug_name = (
            input_dir.parent.name
            if input_dir.name.lower() == "prepared" and input_dir.parent.name
            else input_dir.name
        )
        clean_slug = _slugify(slug or default_slug_name)
        task_id = f"{cls.suite}/{clean_slug}"

        if output_dir is not None:
            target_dir = Path(output_dir).expanduser().resolve()
        else:
            base_root = Path(root).expanduser().resolve() if root is not None else repo_root()
            target_dir = base_root / "tasks" / "mle_bench"
        target_dir.mkdir(parents=True, exist_ok=True)

        out_path = target_dir / f"{clean_slug}.yaml"
        better_str = "higher" if resolved_direction == "max" else "lower"
        egg_root = repo_root()
        try:
            out_path.expanduser().resolve().relative_to(egg_root)
            data_dir_value = portable_path(src_dir, root=egg_root)
        except ValueError:
            data_dir_value = str(src_dir)

        doc: dict[str, Any] = {
            "id": task_id,
            "suite": cls.suite,
            "description": (
                description.strip()
                if description
                else f"MLE-bench competition — {clean_slug} ({canonical_metric})"
            ),
            "data_dir": data_dir_value,
            "public_subdir": public_subdir,
            "private_subdir": private_subdir,
            "ground_truth_file": resolved_gt_file,
            "submission_file": submission_file,
            "id_column": resolved_id_col,
            "target_column": resolved_target_col,
            "metric": canonical_metric,
            "direction": resolved_direction,
            "medals": resolved_medals,
            "python_version": python_version,
            "dependencies": (
                list(dependencies) if dependencies is not None else list(_DEFAULT_DEPENDENCIES)
            ),
            "timeout_sec": int(timeout_sec),
            "prompt": (
                f"Solve the ML competition `{clean_slug}` described in `description.md` using the data in `data/`.\n"
                f"Produce a valid, leak-free `{submission_file}` at the workspace root with columns "
                f"`{resolved_id_col},{resolved_target_col}` matching `sample_submission.csv`'s exact IDs "
                "and row count with zero NaNs.\n"
                f"Evaluation metric: `{canonical_metric}` ({better_str} is better).\n"
                "Rules:\n"
                "- Build a clean, leak-free cross-validation harness first with a verified simple baseline.\n"
                "- Evaluate competing model families across multiple folds/seeds.\n"
                "- Keep all training, feature engineering, and inference scripts reproducible.\n"
            ),
        }

        out_path.write_text(
            yaml.safe_dump(doc, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return out_path
