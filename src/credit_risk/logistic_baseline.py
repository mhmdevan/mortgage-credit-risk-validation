"""Fit the prevalence diagnostic and the L2 logistic reference model."""

import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from credit_risk.model_development import (
    Cohort as Cohort,
)
from credit_risk.model_development import (
    choose_candidate,
    fit_sigmoid,
    load_development_inputs,
    model_identity,
    publish_run,
    review_metrics,
    verified_report,
)

_MODEL_FILES = ("logistic_pipeline.joblib", "sigmoid_calibrator.joblib")


def _fit_reference(train, tune, calibration, features, seed, grid, fraction):
    numeric = [
        index for index, kind in enumerate(features.values()) if kind == "numeric"
    ]
    categorical = [
        index for index, kind in enumerate(features.values()) if kind == "categorical"
    ]
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant", fill_value="__missing__"
                            ),
                        ),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )

    p0 = float(train.labels.mean())
    constant = np.full(len(tune.labels), p0)
    baseline = review_metrics(tune, constant, constant, fraction)

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        x_train = preprocessor.fit_transform(train.predictors)
        x_tune = preprocessor.transform(tune.predictors)
        candidates = []
        models = []
        for c in grid:
            model = LogisticRegression(
                C=c,
                penalty="l2",
                solver="lbfgs",
                max_iter=1000,
                tol=1e-8,
                random_state=seed,
            ).fit(x_train, train.labels)
            metrics = review_metrics(
                tune,
                model.decision_function(x_tune),
                model.predict_proba(x_tune)[:, 1],
                fraction,
            )
            candidates.append({"C": c, **metrics})
            models.append(model)
        index = choose_candidate(candidates)
        reference = Pipeline([("preprocess", preprocessor), ("model", models[index])])
        calibrator, calibration_fit = fit_sigmoid(
            calibration,
            reference.decision_function(calibration.predictors),
            reference.predict_proba(calibration.predictors)[:, 1],
            seed,
        )

    report = {
        "train_prevalence": p0,
        "selected_C": grid[index],
        "tune": {"constant": baseline, "logistic_regression": candidates[index]},
        "tune_grid": candidates,
        "calibration_fit": calibration_fit,
    }
    return reference, calibrator, report


def fit_logistic_baseline(
    input_dir: Path, protocol_path: Path, output_dir: Path
) -> dict:
    """Train and select the reference, then fit a sigmoid on its frozen margins."""
    data = load_development_inputs(input_dir, protocol_path, "logistic_regression")
    settings = data.protocol["models"]["logistic_regression"]
    grid = [float(value) for value in settings["grid"]["C"]]
    if (
        settings["regularization"] != "l2"
        or not grid
        or any(not np.isfinite(value) or value <= 0 for value in grid)
    ):
        raise ValueError("The protocol does not specify a valid L2 logistic grid")
    identity = model_identity(data, Path(__file__))
    if output_dir.exists():
        report = verified_report(output_dir, identity, _MODEL_FILES)
    else:
        try:
            reference, calibrator, report = _fit_reference(
                data.cohorts["train"],
                data.cohorts["tune"],
                data.cohorts["calibration"],
                data.features,
                data.provenance["random_seed"],
                grid,
                data.review_fraction,
            )
        except ConvergenceWarning as error:
            raise ValueError(
                f"Logistic optimization did not converge: {error}"
            ) from error

        def save_models(staged):
            joblib.dump(reference, staged / "logistic_pipeline.joblib", compress=3)
            joblib.dump(calibrator, staged / "sigmoid_calibrator.joblib", compress=3)

        report = publish_run(output_dir, identity, report, _MODEL_FILES, save_models)

    return {
        "manifest": str(output_dir / "manifest.json"),
        "report": str(output_dir / "metrics.json"),
        "train_prevalence": report["train_prevalence"],
        "selected_C": report["selected_C"],
        "tune": {
            name: {key: value for key, value in metrics.items() if key != "months"}
            for name, metrics in report["tune"].items()
        },
        "calibration_fit": report["calibration_fit"],
    }
