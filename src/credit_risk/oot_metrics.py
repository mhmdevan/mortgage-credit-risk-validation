"""Apply the locked monthly review policy to paired OOT scores."""

import hashlib

import numpy as np
from sklearn.metrics import average_precision_score

REFERENCE = "logistic_regression"
CHALLENGER = "catboost"
CONSTANT = "train_prevalence"

# These bands are diagnostic. Selection still uses the full monthly queue.
SLICE_BANDS = {"ltv_band": [80, 90], "missingness_band": [0, 1]}


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _ranking(indices, scores, ids, hashes):
    return indices[np.lexsort((ids[indices], hashes[indices], -scores[indices]))]


def _coverage(labels):
    rows = len(labels)
    known = int(np.count_nonzero(labels >= 0))
    positives = int(np.count_nonzero(labels == 1))
    return {
        "rows": rows,
        "known_outcomes": known,
        "unknown_outcomes": rows - known,
        "label_coverage": _ratio(known, rows),
        "positives": positives,
        "prevalence": _ratio(positives, known),
    }


def _review(labels, indices, selected):
    reviewed = labels[indices[selected[indices]]]
    hits = int(np.count_nonzero(reviewed == 1))
    unknown = int(np.count_nonzero(reviewed < 0))
    coverage = _coverage(labels[indices])
    slots = len(reviewed)
    return {
        **coverage,
        "review_slots": slots,
        "selected_positives": hits,
        "unknown_selected": unknown,
        "selected_known_outcome_coverage": _ratio(slots - unknown, slots),
        "recall_at_5pct": _ratio(hits, coverage["positives"]),
        "precision_at_5pct": None if unknown else _ratio(hits, slots),
        "precision_lower": _ratio(hits, slots),
        "precision_upper": _ratio(hits + unknown, slots),
    }


def _score_metrics(labels, raw, calibrated):
    known = labels >= 0
    y = labels[known]
    if not len(y):
        return {"average_precision": None, "raw_brier": None, "calibrated_brier": None}
    return {
        "average_precision": float(average_precision_score(y, calibrated[known]))
        if y.any()
        else None,
        "raw_brier": float(np.mean((raw[known] - y) ** 2)),
        "calibrated_brier": float(np.mean((calibrated[known] - y) ** 2)),
    }


def _reliability(labels, probabilities, bin_count):
    bins = np.minimum((probabilities * bin_count).astype(int), bin_count - 1)
    counts = np.bincount(bins, minlength=bin_count)
    totals = np.bincount(bins, weights=probabilities, minlength=bin_count)
    positives = np.bincount(bins, weights=labels, minlength=bin_count)
    return [
        {
            "lower_probability": index / bin_count,
            "upper_probability": (index + 1) / bin_count,
            "rows": int(count),
            "mean_probability": _ratio(float(totals[index]), int(count)),
            "observed_rate": _ratio(float(positives[index]), int(count)),
        }
        for index, count in enumerate(counts)
    ]


def _paired_intervals(labels, scores, ids, hashes, months, fraction, protocol):
    """Use draw multiplicities to reproduce rankings and AP without expanding draws."""
    settings = protocol["uncertainty"]
    replicates = settings["replicates"]
    rng = np.random.default_rng(settings["seed"])
    groups = [np.flatnonzero(months == month) for month in np.unique(months)]
    capacity = [int(fraction * len(group)) for group in groups]
    ranks = {
        name: [_ranking(group, values, ids, hashes) for group in groups]
        for name, values in scores.items()
    }
    ap_order = {}
    for name, values in scores.items():
        order = np.argsort(-values, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1]
        ap_order[name] = (order, starts)

    deltas = []
    precision_values = {name: [] for name in (*scores, CONSTANT)}
    if labels.any():
        for offset in range(0, replicates, 32):
            weights = np.zeros(
                (min(32, replicates - offset), len(labels)), dtype=np.int64
            )
            for row in weights:
                for group in groups:
                    size = len(group)
                    row[group] = np.bincount(
                        rng.integers(size, size=size), minlength=size
                    )
            positives = weights @ labels
            valid = positives > 0
            hits = {}
            for name in scores:
                hits[name] = np.zeros(len(weights), dtype=np.int64)
                for order, slots in zip(ranks[name], capacity, strict=True):
                    if slots:
                        counts = weights[:, order]
                        before = np.cumsum(counts, axis=1) - counts
                        selected = np.minimum(counts, np.maximum(slots - before, 0))
                        hits[name] += selected @ labels[order]
                order, starts = ap_order[name]
                counts = weights[:, order]
                group_rows = np.add.reduceat(counts, starts, axis=1)
                group_positives = np.add.reduceat(
                    counts * labels[order], starts, axis=1
                )
                total_rows = np.cumsum(group_rows, axis=1)
                precision = np.divide(
                    np.cumsum(group_positives, axis=1),
                    total_rows,
                    out=np.zeros_like(total_rows, dtype=float),
                    where=total_rows > 0,
                )
                weighted = np.sum(precision * group_positives, axis=1)
                precision_values[name].extend(weighted[valid] / positives[valid])

            deltas.extend(
                (hits[CHALLENGER] - hits[REFERENCE])[valid] / positives[valid]
            )
            precision_values[CONSTANT].extend(positives[valid] / len(labels))

    tail = (1 - settings["confidence_level"]) / 2
    return {
        "replicates": replicates,
        "valid_replicates": len(deltas),
        "undefined_replicates": replicates - len(deltas),
        "seed": settings["seed"],
        "confidence_level": settings["confidence_level"],
        "recall_delta_interval": np.quantile(deltas, [tail, 1 - tail]).tolist()
        if deltas
        else None,
        "average_precision_intervals": {
            name: np.quantile(values, [tail, 1 - tail]).tolist() if values else None
            for name, values in precision_values.items()
        },
    }


def _compare(index, by_month, labels, scores, ids, hashes, fraction):
    reports = {}
    rankings = {}
    for name, probabilities in scores.items():
        rank = np.zeros(len(ids), dtype=np.int32)
        selected = np.zeros(len(ids), dtype=bool)
        for group in by_month.values():
            order = _ranking(group, probabilities, ids, hashes)
            rank[order] = np.arange(1, len(order) + 1)
            selected[order[: int(fraction * len(order))]] = True
        reports[name] = {
            **_review(labels, index, selected),
            "months": {
                month: _review(labels, group, selected)
                for month, group in by_month.items()
            },
        }
        rankings[name] = (rank, selected)
    delta = _ratio(
        reports[CHALLENGER]["selected_positives"]
        - reports[REFERENCE]["selected_positives"],
        reports[REFERENCE]["positives"],
    )
    return {
        **_coverage(labels[index]),
        "models": reports,
        "recall_delta": delta,
    }, rankings


def _decision(primary, interval, protocol):
    models = primary["models"]
    reference = models[REFERENCE]["calibrated_brier"]
    challenger = models[CHALLENGER]["calibrated_brier"]
    multiplier = protocol["metrics"]["guardrails"]["brier_score"][
        "challenger_max_reference_multiplier"
    ]
    threshold = protocol["promotion"]["min_recall_gain_absolute"]
    lower_bound = protocol["promotion"]["min_recall_delta_ci_lower_bound_exclusive"]
    adequate_interval = (
        interval["valid_replicates"] >= protocol["uncertainty"]["min_valid_replicates"]
        and interval["recall_delta_interval"] is not None
        and interval["recall_delta_interval"][0] > lower_bound
    )
    delta = primary["recall_delta"]
    brier_limit = reference * multiplier if reference is not None else None
    if delta is None or brier_limit is None or challenger is None:
        status, reason = "insufficient_evidence", "undefined_primary_metrics"
    elif delta < threshold or challenger > brier_limit:
        status, reason = "retain_logistic", "recall_or_brier_threshold_failed"
    elif not adequate_interval:
        status, reason = "insufficient_evidence", "paired_interval_gate_failed"
    else:
        status, reason = "promote_catboost", "all_gates_passed"
    return {
        "status": status,
        "reason": reason,
        "recall_gain_threshold": threshold,
        "calibrated_brier_limit": brier_limit,
        "calibrated_brier_pass": challenger <= brier_limit
        if challenger is not None and brier_limit is not None
        else None,
        "paired_interval_pass": bool(adequate_interval),
    }


def summarize_oot(cohort, feature_names, scores, reo, early_payoff, fraction, protocol):
    """Report the primary comparison and sensitivity checks from one score set."""
    labels = cohort.labels
    ids, months = cohort.loan_ids, cohort.months
    hashes = np.asarray(
        [hashlib.sha256(loan.encode("utf-8")).hexdigest() for loan in ids]
    )
    groups = {str(month): months == month for month in np.unique(months)}
    probabilities = {name: values[1] for name, values in scores.items()}
    known = labels >= 0
    sensitivity_labels = np.where(reo, 1, labels)
    primary, ranks = _compare(
        np.flatnonzero(known),
        {month: np.flatnonzero(mask & known) for month, mask in groups.items()},
        labels,
        probabilities,
        ids,
        hashes,
        fraction,
    )

    diagnostics = protocol["metrics"]["diagnostics"]
    min_positives = diagnostics["min_positive_count_for_main_slice"]
    ltv = cohort.predictors[:, feature_names.index("original_ltv")].astype(float)
    missing = np.count_nonzero(cohort.predictors != cohort.predictors, axis=1)
    coverage = {
        month: {
            **_coverage(labels[mask]),
            "limited_evidence": int((labels[mask] == 1).sum()) < min_positives,
        }
        for month, mask in groups.items()
    }
    slices = {
        "ltv_band": {
            "le_80": ltv <= SLICE_BANDS["ltv_band"][0],
            "gt_80_le_90": (ltv > SLICE_BANDS["ltv_band"][0])
            & (ltv <= SLICE_BANDS["ltv_band"][1]),
            "gt_90": ltv > SLICE_BANDS["ltv_band"][1],
            "missing": np.isnan(ltv),
        },
        "missingness_band": {
            "zero": missing == SLICE_BANDS["missingness_band"][0],
            "one": missing == SLICE_BANDS["missingness_band"][1],
            "two_or_more": missing > SLICE_BANDS["missingness_band"][1],
        },
    }
    for name, (raw, calibrated) in scores.items():
        model = primary["models"][name]
        model.update(_score_metrics(labels, raw, calibrated))
        model["reliability"] = {
            kind: _reliability(
                labels[known], prob[known], diagnostics["reliability_bins"]
            )
            for kind, prob in (("raw", raw), ("calibrated", calibrated))
        }
        selected = ranks[name][1]
        model["stability_slices"] = {
            axis: {
                band: {
                    **_review(labels, np.flatnonzero(mask & known), selected),
                    **_score_metrics(labels[mask], raw[mask], calibrated[mask]),
                    "limited_evidence": int((labels[mask] == 1).sum()) < min_positives,
                }
                for band, mask in bands.items()
            }
            for axis, bands in slices.items()
        }

    paired = _paired_intervals(
        labels[known],
        {name: probabilities[name][known] for name in (REFERENCE, CHALLENGER)},
        ids[known],
        hashes[known],
        months[known],
        fraction,
        protocol,
    )
    sensitivity = {}
    for name, keep, scenario_labels in (
        ("include_reo_ra", sensitivity_labels >= 0, sensitivity_labels),
        ("exclude_early_payoff_negatives", known & ~early_payoff, labels),
        ("rank_all_eligible", np.ones(len(labels), dtype=bool), labels),
    ):
        sensitivity[name], _ = _compare(
            np.flatnonzero(keep),
            {month: np.flatnonzero(mask & keep) for month, mask in groups.items()},
            scenario_labels,
            probabilities,
            ids,
            hashes,
            fraction,
        )
        delta = sensitivity[name]["recall_delta"]
        original = primary["recall_delta"]
        sensitivity[name]["recall_delta_change"] = (
            delta - original if delta is not None and original is not None else None
        )
    return {
        "outcome_coverage": {**_coverage(labels), "months": coverage},
        "primary": primary,
        "uncertainty": paired,
        "sensitivity": sensitivity,
        "decision": _decision(primary, paired, protocol),
    }, ranks
