"""Fit the CatBoost challenger on the verified development cohorts."""

import sys
from itertools import product
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from catboost import CatBoostClassifier, CatBoostError, Pool
from catboost.utils import get_gpu_device_count

from credit_risk.model_development import (
    choose_candidate,
    fit_sigmoid,
    load_development_inputs,
    model_identity,
    publish_run,
    review_metrics,
    verified_report,
)

_MODEL_FILES = ("catboost_model.cbm", "sigmoid_calibrator.joblib")
_TRAINING = {
    "thread_count": 4,
    "loss_function": "Logloss",
    "nan_mode": "Min",
    "use_best_model": False,
    "allow_writing_files": False,
    "verbose": False,
}
_MISSING_CATEGORY = "__missing__"


def _training_options(device, gpu_device):
    if device not in {"cpu", "gpu"}:
        raise ValueError("CatBoost device must be cpu or gpu")
    options = {**_TRAINING, "task_type": device.upper()}
    if device == "gpu":
        if gpu_device < 0:
            raise ValueError("CatBoost GPU index must be nonnegative")
        options["devices"] = str(gpu_device)
    return options


def _require_gpu(gpu_device):
    count = get_gpu_device_count()
    if gpu_device >= count:
        raise ValueError(
            f"CatBoost sees {count} CUDA device(s), so GPU {gpu_device} is unavailable. "
            "Run nvidia-smi and check the NVIDIA driver in this environment."
        )
    return count


def check_catboost_gpu(gpu_device: int = 0) -> dict:
    """Train a small mixed-feature model with the requested CUDA device."""
    options = _training_options("gpu", gpu_device)
    try:
        count = _require_gpu(gpu_device)
        predictors = np.asarray(
            [[float(i % 11), "P" if i % 2 else _MISSING_CATEGORY] for i in range(64)],
            dtype=object,
        )
        pool = Pool(
            predictors,
            label=[int(i % 3 == 0) for i in range(64)],
            cat_features=[1],
            thread_count=options["thread_count"],
        )
        model = CatBoostClassifier(
            **options, iterations=4, depth=2, learning_rate=0.1, random_seed=42
        ).fit(pool)
        if model.tree_count_ != 4:
            raise ValueError("The GPU smoke test produced an incomplete model")
    except CatBoostError as error:
        raise ValueError(f"CatBoost GPU smoke test failed: {error}") from error
    return {
        "device": "GPU",
        "gpu_index": gpu_device,
        "visible_cuda_devices": count,
        "trained_trees": model.tree_count_,
    }


def _grid(settings):
    axes = ("depth", "learning_rate", "iterations")
    grid = [
        dict(zip(axes, values, strict=True))
        for values in product(*(settings["grid"][axis] for axis in axes))
    ]
    if not grid or any(
        type(item["depth"]) is not int
        or item["depth"] < 1
        or type(item["iterations"]) is not int
        or item["iterations"] < 1
        or type(item["learning_rate"]) not in (int, float)
        or not np.isfinite(item["learning_rate"])
        or item["learning_rate"] <= 0
        for item in grid
    ):
        raise ValueError("The protocol does not specify a valid CatBoost grid")
    return grid


def _pool(cohort, features, *, training=False):
    predictors = cohort.predictors.copy()
    categorical = []
    for index, (name, kind) in enumerate(features.items()):
        if kind == "categorical":
            categorical.append(index)
            tokens = predictors[:, index]
            missing = np.asarray(
                [isinstance(value, float) and np.isnan(value) for value in tokens]
            )
            if any(not isinstance(value, str) for value in tokens[~missing]):
                raise ValueError(
                    f"{name} must contain categorical text or missing values"
                )
            tokens[missing] = _MISSING_CATEGORY
    return Pool(
        predictors,
        label=cohort.labels if training else None,
        feature_names=list(features),
        cat_features=categorical,
        thread_count=_TRAINING["thread_count"],
    )


def _scores(model, pool):
    threads = _TRAINING["thread_count"]
    return (
        model.predict(pool, prediction_type="RawFormulaVal", thread_count=threads),
        model.predict_proba(pool, thread_count=threads)[:, 1],
    )


def _fit_challenger(data, grid, training_options):
    train, tune, calibration = (
        data.cohorts["train"],
        data.cohorts["tune"],
        data.cohorts["calibration"],
    )
    train_pool = _pool(train, data.features, training=True)
    tune_pool = _pool(tune, data.features)
    seed = data.provenance["random_seed"]
    models, candidates = [], []
    grid_start = perf_counter()
    for index, params in enumerate(grid, start=1):
        print(
            f"CatBoost {index}/{len(grid)} on {training_options['task_type']} {params}",
            file=sys.stderr,
            flush=True,
        )
        fit_start = perf_counter()
        model = CatBoostClassifier(
            **training_options,
            **params,
            random_seed=seed,
        ).fit(train_pool)
        fit_seconds = perf_counter() - fit_start
        margins, probabilities = _scores(model, tune_pool)
        metrics = review_metrics(tune, margins, probabilities, data.review_fraction)
        models.append(model)
        candidates.append({"params": params, "fit_seconds": fit_seconds, **metrics})
    grid_seconds = perf_counter() - grid_start

    best = choose_candidate(candidates)
    challenger = models[best]
    margin, probability = _scores(challenger, _pool(calibration, data.features))
    calibrator, calibration_fit = fit_sigmoid(calibration, margin, probability, seed)
    report = {
        "selected_params": grid[best],
        "effective_model_params": challenger.get_all_params(),
        "grid_seconds": grid_seconds,
        "tune": candidates[best],
        "tune_grid": candidates,
        "calibration_fit": calibration_fit,
    }
    return challenger, calibrator, report


def fit_catboost_challenger(
    input_dir: Path,
    protocol_path: Path,
    output_dir: Path | None = None,
    *,
    device: str | None = None,
    gpu_device: int = 0,
) -> dict:
    """Train the protocol grid, choose one challenger and fit its sigmoid."""
    data = load_development_inputs(input_dir, protocol_path, "catboost")
    settings = data.protocol["models"]["catboost"]
    grid = _grid(settings)
    protocol_device = settings["device"]
    training = _training_options(device or protocol_device, gpu_device)
    if output_dir is None:
        output_dir = Path("artifacts/catboost_challenger")
        if training["task_type"] == "GPU":
            output_dir = output_dir.with_name("catboost_challenger_gpu")
    identity = {
        **model_identity(data, Path(__file__), additional_dependencies=("catboost",)),
        "model_id": "catboost",
        "protocol_device": protocol_device.upper(),
        "training": training,
        "missing_category": _MISSING_CATEGORY,
    }
    if output_dir.exists():
        report = verified_report(output_dir, identity, _MODEL_FILES)
    else:
        try:
            if training["task_type"] == "GPU":
                _require_gpu(gpu_device)
            challenger, calibrator, report = _fit_challenger(data, grid, training)
        except CatBoostError as error:
            raise ValueError(f"CatBoost failed: {error}") from error

        def save_models(staged):
            challenger.save_model(str(staged / "catboost_model.cbm"))
            joblib.dump(calibrator, staged / "sigmoid_calibrator.joblib", compress=3)

        report = publish_run(output_dir, identity, report, _MODEL_FILES, save_models)

    return {
        "manifest": str(output_dir / "manifest.json"),
        "report": str(output_dir / "metrics.json"),
        "device": training["task_type"],
        "gpu_index": gpu_device if training["task_type"] == "GPU" else None,
        "protocol_device": protocol_device.upper(),
        "selected_params": report["selected_params"],
        "grid_seconds": report["grid_seconds"],
        "tune": {
            key: value for key, value in report["tune"].items() if key != "months"
        },
        "calibration_fit": report["calibration_fit"],
    }
