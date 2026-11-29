"""Sombras circulares del M1 de momentum sobre las particiones CPCV guardadas."""

from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tfm.cpcv_regime import RESULT_NAMES as CPCV_RESULTS
from tfm.diagnostics import START, END
from tfm.logistic import MODEL_PARAMETERS, fit_partition, load_logistic_inputs, summarize_predictions
from tfm.model_shadows import (AUC_REFERENCE, QUANTILE_METHOD, SHADOW_QUANTILE,
                               circular_shifts, compare_shadows, model_calendar)
from tfm.regime_reference import CPCV_RESULT_NAMES, REFERENCE_VARIANT
from tfm.screening import MIN_SHIFT, REGIME_MIN_HISTORY
from tfm.validation import EMBARGO_MONTHS, PURGE_MONTHS, REGIME_CPCV_START, REGIME_RESULT_NAMES
from tfm.walk_forward import SIGNAL_COLUMNS, VARIANT, load_walk_forward_inputs


RULE = "momentum"
RESULT_NAMES = ("momentum_m1_shadows", "momentum_m1_shadow_comparison")
REFERENCE_RESULTS = ("momentum_m1_120_shadows", "momentum_m1_120_shadow_comparison")
REFERENCE_TRIAL_LOG = "outputs/experiments/momentum_m1_120_shadow_trials.jsonl"


def load_momentum_shadow_inputs(root: Path) -> tuple:
    from tfm.data import read_result

    samples, splits, label_report, _ = load_logistic_inputs(root)
    predictions, pred_report = read_result(root, CPCV_RESULTS[0])
    metrics, report = read_result(root, CPCV_RESULTS[2])
    versions = {name: version(name) for name in ("scikit-learn", "numpy", "pandas")}
    if (not report.get("attempt") or pred_report.get("attempt") != report["attempt"]
            or not report.get("variant_attempts", {}).get("M1") or report.get("experiment_status") != "completed"
            or report.get("candidate_variants", {}).get("M1") != VARIANT
            or report.get("model_columns", {}).get("M1") != SIGNAL_COLUMNS
            or report.get("model_parameters") != MODEL_PARAMETERS
            or report.get("parameters") != label_report["parameters"] or report.get("versions") != versions
            or report.get("development") != [START, END] or report.get("purge_months") != PURGE_MONTHS
            or report.get("embargo_months") != EMBARGO_MONTHS or report.get("partitions") != splits.split_id.nunique()):
        raise ValueError("Ejecuta la sección 8 del notebook 05 con las entradas actuales antes del contraste.")
    original = predictions.loc[predictions.candidate_model.eq("M1") & predictions.strategy.eq(RULE)]
    original = original.drop(columns="candidate_model").rename(columns={"probability_model": "probability_logistic"})
    baseline = metrics.loc[metrics.strategy.eq(RULE) & metrics.model.isin(["M0", "M1"])
                           & metrics.aggregation.ne("common_period")].copy()
    baseline["model"] = baseline.model.map({"M0": "naive", "M1": "logistic"})
    return samples, splits, original, baseline, report


def momentum_folds(samples: pd.DataFrame, splits: pd.DataFrame, calendar: pd.DataFrame) -> list:
    """Emparejar fechas una vez y fijar la posición de cada señal en el calendario común."""
    index = pd.Series(np.arange(len(calendar)), index=calendar.target_period)
    usable = samples.loc[samples.strategy.eq(RULE) & samples.sample_usable, ["target_period", "label"]].copy()
    usable["feature_index"] = usable.target_period.map(index)
    if usable.feature_index.isna().any():
        raise ValueError("Faltan señales activas en el calendario de las sombras de M1.")
    folds = []
    for split, dates in splits.groupby("split_id", sort=True):
        rows = usable.merge(dates[["target_period", "role"]], on="target_period", validate="one_to_one")
        folds.append((int(split), rows.loc[rows.role.eq("train")], rows.loc[rows.role.eq("validation")]))
    return folds


def evaluate_momentum_shadow(folds: list, values: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Repetir los mismos ajustes y el resumen CPCV para las columnas indicadas."""
    pieces, completed = [], 0
    for split, train, validation in folds:
        prepared_train = train[["target_period", "label"]].copy()
        prepared_validation = validation[["target_period", "label"]].copy()
        prepared_train[SIGNAL_COLUMNS] = values[train.feature_index.to_numpy(dtype=int)]
        prepared_validation[SIGNAL_COLUMNS] = values[validation.feature_index.to_numpy(dtype=int)]
        prediction, _, diagnostic = fit_partition(prepared_train, prepared_validation, strategy=RULE,
                                                  split_id=split, columns=SIGNAL_COLUMNS)
        pieces.append(prediction)
        completed += diagnostic["status"] == "completed"
    predictions = pd.concat(pieces, ignore_index=True)
    partitions = pd.DataFrame({"split_id": [fold[0] for fold in folds], "strategy": RULE})
    _, metrics = summarize_predictions(predictions, partitions=partitions)
    return predictions, metrics, completed


def run_momentum_shadows(root: Path, *, progress=None) -> tuple[dict, dict]:
    samples, splits, original, baseline, previous = load_momentum_shadow_inputs(root)
    return _run_shadows(root, samples, splits, original, baseline, previous, progress=progress)


def compare_reference_shadows(shadows: pd.DataFrame, baseline: pd.DataFrame, shifts: list[int]) -> tuple:
    comparison, coverage = compare_shadows(shadows, baseline, shifts, rules=(RULE,))
    comparison = comparison.drop(columns=["meets_operational_criterion", "exceeds_shadow_threshold",
                                          "improvement_threshold_95", "fraction_shadows_below_original_improvement"])
    comparison = comparison.rename(columns={"auc_threshold_95_descriptive": "auc_threshold_95"})
    available = comparison.comparison_available
    better = comparison.original_auc.gt(comparison.auc_threshold_95.where(available, np.nan))
    comparison["exceeds_shadow_auc"] = better.astype("boolean").where(available)
    passes = comparison.auc_at_least_054 & comparison.exceeds_shadow_auc
    comparison["meets_operational_criterion"] = passes.where(available)
    comparison["status"] = np.select([~available, passes.fillna(False).to_numpy(dtype=bool)],
                                     ["unavailable", "meets_criterion"], default="does_not_meet_criterion")
    return comparison, coverage


def run_reference_momentum_shadows(root: Path, *, progress=None) -> tuple[dict, dict]:
    """Contrastar por AUC la referencia actual en todo su CPCV de desarrollo."""
    from tfm.data import read_result

    samples, labels, _ = load_walk_forward_inputs(root, min_history=REGIME_MIN_HISTORY)
    splits, _ = read_result(root, REGIME_RESULT_NAMES[0])
    predictions, pred_report = read_result(root, CPCV_RESULT_NAMES[0])
    metrics, report = read_result(root, CPCV_RESULT_NAMES[2])
    versions = {name: version(name) for name in ("scikit-learn", "numpy", "pandas")}
    expected = {"variant": REFERENCE_VARIANT, "experiment_status": "completed",
                "min_history": REGIME_MIN_HISTORY, "model_columns": SIGNAL_COLUMNS,
                "model_parameters": MODEL_PARAMETERS, "parameters": labels["parameters"], "versions": versions,
                "development": [START, END], "cpcv_interval": [REGIME_CPCV_START, END],
                "purge_months": PURGE_MONTHS, "cpcv_embargo_months": EMBARGO_MONTHS}
    if (not report.get("attempt") or pred_report.get("attempt") != report["attempt"]
            or any(info.get(key) != value for info in (report, pred_report) for key, value in expected.items())):
        raise ValueError("Ejecuta la referencia M0/M1 con 120 meses de la sección 4 del notebook 05 con las entradas vigentes.")
    original = predictions.loc[predictions.candidate_model.eq("M1") & predictions.strategy.eq(RULE)]
    original = original.drop(columns="candidate_model").rename(columns={"probability_model": "probability_logistic"})
    baseline = metrics.loc[metrics.strategy.eq(RULE) & metrics.model.isin(["M0", "M1"])
                           & metrics.aggregation.ne("common_period")].copy()
    baseline["model"] = baseline.model.map({"M0": "naive", "M1": "logistic"})
    return _run_shadows(root, samples, splits, original, baseline, report, progress=progress, reference_120=True)


def _run_shadows(root, samples, splits, original, baseline, previous, *, progress, reference_120=False):
    calendar = model_calendar(samples)
    shifts = circular_shifts(len(calendar))
    values = calendar[SIGNAL_COLUMNS].to_numpy(dtype=float)
    folds = momentum_folds(samples, splits, calendar)
    recreated, metrics, reference_fits = evaluate_momentum_shadow(folds, values)
    try:
        pd.testing.assert_frame_equal(recreated, original.reset_index(drop=True), check_exact=True)
        pd.testing.assert_frame_equal(metrics, baseline.reset_index(drop=True), check_exact=True)
    except AssertionError as exc:
        raise ValueError("M1 no reproduce las predicciones CPCV guardadas para las mismas señales.") from exc
    naive = baseline.loc[baseline.model.eq("naive")].reset_index(drop=True)
    naive_loss = float(naive.loc[naive.aggregation.eq("monthly_mean"), "log_loss"].iloc[0])

    path = root / (REFERENCE_TRIAL_LOG if reference_120 else "outputs/experiments/momentum_m1_shadow_trials.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    reference_attempt = previous["attempt"] if reference_120 else previous["variant_attempts"]["M1"]
    record = {"attempt": datetime.now(timezone.utc).isoformat(), "purpose": "circular_shadow_reference",
        "reference_variant": REFERENCE_VARIANT if reference_120 else VARIANT, "reference_attempt": reference_attempt,
        "cpcv_attempt": previous["attempt"], "strategy": RULE, "model_columns": SIGNAL_COLUMNS,
        "model_parameters": MODEL_PARAMETERS, "parameters": previous["parameters"], "versions": previous["versions"],
        "development": [START, END], "common_months": len(calendar), "common_start": calendar.target_period.iloc[0],
        "common_end": calendar.target_period.iloc[-1], "shift_months": shifts, "minimum_circular_distance": MIN_SHIFT,
        "partitions": len(folds), "purge_months": PURGE_MONTHS, "embargo_months": EMBARGO_MONTHS,
        "expected_fits": len(shifts) * len(folds), "reference_fits": reference_fits, "candidate_configurations_added": 0,
        "auc_reference": AUC_REFERENCE, "shadow_quantile": SHADOW_QUANTILE, "quantile_method": QUANTILE_METHOD}
    if reference_120:
        record.update(min_history=REGIME_MIN_HISTORY, primary_statistic="auc", evaluation_interval=previous["cpcv_interval"])
    records, shift = [], None
    with path.open("a", encoding="utf-8") as history:
        def log_event(status: str, **details) -> None:
            history.write(json.dumps({**record, "status": status, **details}, ensure_ascii=False, allow_nan=False) + "\n")
            history.flush()

        log_event("started")
        try:
            for index, shift in enumerate(shifts, 1):
                _, scores, completed = evaluate_momentum_shadow(folds, np.roll(values, shift, axis=0))
                pd.testing.assert_frame_equal(scores.loc[scores.model.eq("naive")].reset_index(drop=True), naive, check_exact=True)
                score = scores.loc[scores.aggregation.eq("monthly_mean") & scores.model.eq("logistic")].iloc[0]
                available = (score.status == "completed" and completed == len(folds)
                             and np.isfinite([score.log_loss, score.auc]).all())
                records.append({"shift_months": shift, "circular_distance_months": min(shift, len(calendar)-shift),
                    "strategy": RULE, "examples": int(score.examples), "log_loss": score.log_loss, "auc": score.auc,
                    "naive_log_loss": naive_loss, "log_loss_improvement": naive_loss-score.log_loss,
                    "completed_fits": completed, "status": "completed" if available else "unavailable"})
                if progress and (index % 25 == 0 or index == len(shifts)):
                    progress(index, len(shifts))
            shadows = pd.DataFrame(records)
            if reference_120:
                comparison, summary = compare_reference_shadows(shadows, baseline, shifts)
            else:
                comparison, summary = compare_shadows(shadows, baseline, shifts, rules=(RULE,))
            status = "completed" if summary["shadow_comparison_available"] else "incomplete"
            log_event(status, comparison=json.loads(comparison.to_json(orient="records")))
        except (Exception, KeyboardInterrupt) as exc:
            log_event("failed", shift_months_at_failure=shift, error=str(exc))
            raise
    names = REFERENCE_RESULTS if reference_120 else RESULT_NAMES
    protocol = "docs/sombras_momentum_m1.md"
    if reference_120:
        protocol += "#sombras-con-120-meses"
    return dict(zip(names, [shadows, comparison], strict=True)), {
        **record, **summary, "experiment_status": status, "trial_log": str(path.relative_to(root)),
        "protocol": protocol}
