"""Comparar familias de M1 con las mismas señales y la preparación de 120 meses."""

from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tfm.boosting import BOOSTING_PARAMETERS, _classifier as boosting_classifier
from tfm.cpcv_regime import _common_period_metrics, compare_cpcv_models
from tfm.ebm import EBM_PARAMETERS, _classifier as ebm_classifier
from tfm.economic_validation import aligned_accounts
from tfm.economics import DECISION_POLICY, RISK_PARAMETERS, _simulate_economic_accounts
from tfm.forest import FOREST_PARAMETERS, _classifier as forest_classifier
from tfm.logistic import MODEL_PARAMETERS, summarize_predictions
from tfm.regime_reference import CPCV_RESULT_NAMES, REFERENCE_VARIANT, TEST_INTERVAL, WALK_FORWARD_RESULT_NAMES
from tfm.screening import REGIME_MIN_HISTORY, RULES
from tfm.validation import REGIME_CPCV_START, REGIME_RESULT_NAMES, summarize_validation
from tfm.walk_forward import (SIGNAL_COLUMNS, build_walk_forward_splits, compare_walk_forward_models,
    load_walk_forward_inputs, summarize_walk_forward, summarize_walk_forward_predictions)


KEYS = ["split_id", "strategy", "target_period", "label"]
FAMILIES = {"RF_M1": (forest_classifier, FOREST_PARAMETERS),
            "GB_M1": (boosting_classifier, BOOSTING_PARAMETERS),
            "EBM_M1": (ebm_classifier, EBM_PARAMETERS)}
VARIANTS = {model: f"{model.lower()}_warmup120" for model in FAMILIES}
MODELS = {"M0": "probability_naive", "L2_M1": "probability_logistic",
          **{name: f"probability_{name.lower()}" for name in FAMILIES}}
PAIRS = [("L2_M1", name) for name in FAMILIES]
RESULT_NAMES = ("m1_families_120_walk_predictions", "m1_families_120_walk_metrics",
                "m1_families_120_walk_comparison", "m1_families_120_stability",
                "m1_families_120_cpcv_predictions", "m1_families_120_cpcv_metrics",
                "m1_families_120_cpcv_comparison")
ECONOMIC_RESULTS = ("m1_families_120_accounts", "m1_families_120_economic_metrics",
                    "m1_families_120_capital_gaps", "m1_families_120_economic_comparison")
TRIAL_LOG = "outputs/experiments/m1_families_120_trials.jsonl"
PROTOCOL = "docs/comparacion_m1_120.md"


def _assert_same_rows(left: pd.DataFrame, right: pd.DataFrame, fields: list[str]) -> None:
    try:
        order = KEYS[:3]
        pd.testing.assert_frame_equal(left[fields].sort_values(order).reset_index(drop=True),
                                      right[fields].sort_values(order).reset_index(drop=True), check_exact=True)
    except (AssertionError, KeyError) as exc:
        raise ValueError("La referencia de 120 meses no coincide con la muestra o el calendario actual.") from exc


def _reference(root: Path, name: str, samples: pd.DataFrame, splits: pd.DataFrame, labels: dict) -> tuple:
    from tfm.data import read_result

    predictions, report = read_result(root, name)
    if (report.get("variant") != REFERENCE_VARIANT or report.get("min_history") != REGIME_MIN_HISTORY
            or report.get("model_columns") != SIGNAL_COLUMNS or report.get("model_parameters") != MODEL_PARAMETERS
            or report.get("parameters") != labels["parameters"] or report.get("test_interval") != TEST_INTERVAL
            or report.get("experiment_status") != "completed" or not report.get("attempt")):
        raise ValueError("Ejecuta la sección 4 del cuaderno 05 para obtener la referencia M0/M1 de 120 meses.")
    usable = samples.loc[samples.sample_usable, ["strategy", "target_period", "label"]]
    test = splits.loc[splits.role.eq("validation")].merge(usable, on="target_period")
    train = splits.loc[splits.role.eq("train"), ["split_id", "target_period"]].merge(usable, on="target_period")
    prior = train.groupby(["split_id", "strategy"]).label.mean().astype(float).rename("probability_naive")
    expected = test.merge(prior.reset_index(), on=["split_id", "strategy"], how="left", validate="many_to_one")
    fields = [*KEYS, "probability_naive", "probability_logistic"]
    checks = [*KEYS, "probability_naive"]
    if "test_year" in splits:
        fields.insert(1, "test_year")
        checks.append("test_year")
    else:
        predictions = predictions.loc[predictions.candidate_model.eq("M1")].rename(
            columns={"probability_model": "probability_logistic"})
    _assert_same_rows(predictions, expected, checks)
    return predictions[fields].reset_index(drop=True), report


def _fit_family(samples: pd.DataFrame, splits: pd.DataFrame, reference: pd.DataFrame, factory,
                *, progress=None) -> np.ndarray:
    parts = []
    for split, calendar in splits.groupby("split_id", sort=True):
        eligible = samples.merge(calendar[["target_period", "role"]], on="target_period", validate="many_to_one")
        for rule in RULES:
            rows = eligible.loc[eligible.strategy.eq(rule)]
            train = rows.loc[rows.role.eq("train")]
            validation = rows.loc[rows.role.eq("validation")]
            if train.label.nunique() != 2:
                raise ValueError(f"El ajuste de {rule} en la partición {split} requiere las dos clases.")
            fitted = factory().fit(train[SIGNAL_COLUMNS].to_numpy(dtype=float), train.label.to_numpy(dtype=int))
            probabilities = (fitted.predict_proba(validation[SIGNAL_COLUMNS].to_numpy(dtype=float))[:, 1]
                             if len(validation) else np.empty(0, dtype=float))
            parts.append(validation[KEYS[1:]].assign(split_id=int(split), probability=probabilities))
        if progress:
            progress(int(split), splits.split_id.nunique())
    predictions = pd.concat(parts, ignore_index=True)
    _assert_same_rows(predictions, reference, KEYS)
    return predictions.set_index(KEYS).probability.reindex(pd.MultiIndex.from_frame(reference[KEYS])).to_numpy()


def _cpcv_metrics(predictions: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    scores = []
    for model, column in MODELS.items():
        pair = predictions[[*KEYS, "probability_naive"]].assign(probability_logistic=predictions[column])
        monthly, metrics = summarize_predictions(pair, partitions=coverage[["split_id", "strategy"]])
        metrics = pd.concat([metrics, _common_period_metrics(monthly)], ignore_index=True)
        scores.append(metrics.loc[metrics.model.eq("logistic")].assign(model=model))
    return pd.concat(scores, ignore_index=True)


def _predictive_stability(walk_comparison: pd.DataFrame, annual: list[dict],
                          cpcv_comparison: pd.DataFrame, partitions: list[dict]) -> pd.DataFrame:
    keys = ["reference_model", "candidate_model", "strategy"]
    annual = pd.DataFrame(annual)
    main = walk_comparison.loc[walk_comparison.aggregation.eq("pooled")]
    common = cpcv_comparison.loc[cpcv_comparison.aggregation.eq("common_period")]
    for frame, name in ((main, "walk"), (common, "cpcv")):
        deltas = frame[[*keys, "auc_improvement", "log_loss_improvement"]].rename(
            columns={field: f"{name}_{field}" for field in ("auc_improvement", "log_loss_improvement")})
        annual = annual.merge(deltas, on=keys, validate="one_to_one")
    annual["predictive_support"] = (annual.meets_majority & annual.walk_auc_improvement.gt(0)
                                    & annual.walk_log_loss_improvement.gt(0))
    annual["cpcv_support"] = annual.cpcv_auc_improvement.gt(0) & annual.cpcv_log_loss_improvement.gt(0)
    fold_fields = ["improved_partitions", "worsened_partitions", "tied_partitions", "unavailable_partitions"]
    return annual.merge(pd.DataFrame(partitions)[[*keys, *fold_fields]], on=keys, validate="one_to_one")


def run_m1_families_120(root: Path, *, progress=None) -> tuple[dict, dict]:
    """Reusar M0 y L2 y registrar las tres configuraciones nuevas antes de ajustarlas."""
    from tfm.data import read_result

    samples, labels, preparation = load_walk_forward_inputs(root, min_history=REGIME_MIN_HISTORY)
    usable = samples.loc[samples.sample_usable]
    walk_splits = build_walk_forward_splits()
    summarize_walk_forward(samples, walk_splits)
    cpcv_splits, calendar = read_result(root, REGIME_RESULT_NAMES[0])
    coverage = summarize_validation(cpcv_splits, samples, calendar_start=REGIME_CPCV_START)
    walk, reference = _reference(root, WALK_FORWARD_RESULT_NAMES[1], samples, walk_splits, labels)
    cpcv, cpcv_reference = _reference(root, CPCV_RESULT_NAMES[0], samples, cpcv_splits, labels)
    if cpcv_reference["attempt"] != reference["attempt"]:
        raise ValueError("Las dos referencias M1 deben proceder del mismo ajuste de la sección 4 del cuaderno 05.")

    versions = {name: version(name) for name in ("scikit-learn", "numpy", "pandas", "interpret-core")}
    if any(versions[name] != reference.get("versions", {}).get(name) for name in ("scikit-learn", "numpy", "pandas")):
        raise ValueError("Repite la referencia M0/M1 de 120 meses en el entorno actual.")
    batch = datetime.now(timezone.utc).isoformat()
    report = {"attempt": batch, "scope": "development_m1_family_comparison_120", "test_interval": TEST_INTERVAL,
              "min_history": REGIME_MIN_HISTORY, "development": [calendar["development_start"], calendar["development_end"]],
              "cpcv_interval": [REGIME_CPCV_START, calendar["cpcv_calendar_end"]],
              "validation_schemes": ["walk_forward", "CPCV"], "purge_months": calendar["purge_months"],
              "cpcv_embargo_months": calendar["embargo_months"], "strategies": list(RULES), "target": "label",
              "parameters": labels["parameters"], "model_columns": SIGNAL_COLUMNS, "versions": versions,
              "reference_attempt": reference["attempt"], "sample_counts": preparation["sample_counts"],
              "trial_log": TRIAL_LOG, "protocol": PROTOCOL}
    path = root / TRIAL_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    attempts = {}
    total = len(FAMILIES) * (walk_splits.split_id.nunique() + cpcv_splits.split_id.nunique())
    completed = 0
    for model, (factory, parameters) in FAMILIES.items():
        attempt = datetime.now(timezone.utc).isoformat()
        attempts[model] = attempt
        record = {**report, "attempt": attempt, "batch_attempt": batch, "candidate": f"{model}_120",
                  "variant": VARIANTS[model], "model_parameters": parameters,
                  "candidate_configurations_per_rule": 1}

        def append(status, **details):
            with path.open("a", encoding="utf-8") as history:
                history.write(json.dumps({**record, "status": status, **details}, ensure_ascii=False, allow_nan=False) + "\n")

        def update(split, _):
            if progress:
                progress(completed + split, total)

        append("started")
        try:
            for splits, predictions in ((walk_splits, walk), (cpcv_splits, cpcv)):
                probabilities = _fit_family(usable, splits, predictions, factory, progress=update)
                if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
                    raise ValueError(f"Faltan probabilidades válidas para {model}.")
                predictions[MODELS[model]] = probabilities
                completed += splits.split_id.nunique()
            append("completed")
        except (Exception, KeyboardInterrupt) as exc:
            append("failed", error=str(exc))
            raise

    walk_metrics = summarize_walk_forward_predictions(walk, models=MODELS)
    cpcv_metrics = _cpcv_metrics(cpcv, coverage)
    walk_comparison, annual = compare_walk_forward_models(walk_metrics, PAIRS)
    cpcv_comparison, partitions = compare_cpcv_models(cpcv_metrics, pairs=[(*pair, None) for pair in PAIRS])
    stability = _predictive_stability(walk_comparison, annual, cpcv_comparison, partitions)
    tables = (walk, walk_metrics, walk_comparison, stability, cpcv, cpcv_metrics, cpcv_comparison)
    return dict(zip(RESULT_NAMES, tables, strict=True)), {
        **report, "experiment_status": "completed", "variant_attempts": attempts,
        "model_parameters": {"L2_M1": MODEL_PARAMETERS, **{name: parameters for name, (_, parameters) in FAMILIES.items()}}}


def run_m1_family_economics(root: Path) -> tuple[dict, dict]:
    """Simular solo predicciones cronológicas y aplicar la comparación previamente fijada."""
    from tfm.data import load_monthly, read_result

    predictions, report = read_result(root, RESULT_NAMES[0])
    stability, stability_report = read_result(root, RESULT_NAMES[3])
    linear, reference = read_result(root, WALK_FORWARD_RESULT_NAMES[1])
    _, label_report = read_result(root, "labelled_signals")
    parameters = label_report["parameters"]
    if (not report.get("attempt") or report.get("attempt") != stability_report.get("attempt")
            or report.get("reference_attempt") != reference.get("attempt")
            or report.get("scope") != "development_m1_family_comparison_120"
            or report.get("experiment_status") != "completed" or report.get("test_interval") != TEST_INTERVAL
            or report.get("min_history") != REGIME_MIN_HISTORY or report.get("parameters") != parameters):
        raise ValueError("Repite la sección 14 del cuaderno 05 con las referencias vigentes.")
    _assert_same_rows(predictions, linear, [*KEYS, "test_year", "probability_logistic", "probability_naive"])
    support_keys = ["strategy", "candidate_model"]
    expected = {(rule, model) for rule in RULES for model in FAMILIES}
    if (len(stability) != len(expected)
            or set(stability[support_keys].itertuples(index=False, name=None)) != expected
            or stability[["predictive_support", "cpcv_support"]].isna().any().any()):
        raise ValueError("Faltan comparaciones predictivas de la sección 14 del cuaderno 05.")
    signals, _ = read_result(root, "shiller_signals")
    components, _ = read_result(root, "monthly_return_components")
    signals = signals.loc[signals.target_period.between(*TEST_INTERVAL)].reset_index(drop=True)
    components = components.loc[components.period.between(*TEST_INTERVAL)].reset_index(drop=True)
    models = {"M1": MODELS["L2_M1"], **{model: MODELS[model] for model in FAMILIES}}
    _, accounts, metrics = _simulate_economic_accounts(
        load_monthly(root), signals, components, predictions, parameters, models)
    aligned_accounts(accounts, set(metrics.strategy))

    capital = accounts.pivot(index="period", columns="strategy", values="capital_end")
    if not np.isfinite(capital.to_numpy(dtype=float)).all() or capital.le(0).any().any():
        raise ValueError("La brecha requiere capitales positivos y finitos.")
    log_capital = np.log(capital.astype(float))
    scores = metrics.set_index("strategy")
    gaps, comparisons = [], []
    for support in stability.itertuples(index=False):
        rule = support.strategy
        candidate = support.candidate_model
        policy = f"{rule}_{candidate.lower()}"
        base = f"{rule}_m1"
        gap = log_capital[policy] - log_capital[base]
        gaps.append(gap.rename("log_capital_gap").reset_index().assign(rule=rule, model=candidate))
        controls = [base, rule, f"{rule}_bear", f"{rule}_volatility"]
        sharpe = scores.at[policy, "sharpe"]
        control_sharpes = scores.loc[controls, "sharpe"].dropna()
        beats_controls = bool(pd.notna(sharpe) and pd.notna(scores.at[base, "sharpe"])
                              and sharpe > control_sharpes.max())
        versus_cash = scores.at[policy, "capital_final"] - scores.at["cash", "capital_final"]
        comparisons.append({"rule": rule, "model": candidate, "sharpe_gain_vs_m1": sharpe - scores.at[base, "sharpe"],
                            "capital_gain_vs_cash": versus_cash, "final_log_capital_gap": gap.iloc[-1],
                            "beats_control_sharpes": beats_controls, "predictive_support": support.predictive_support,
                            "cpcv_support": support.cpcv_support,
                            "warrants_review": bool(support.predictive_support and support.cpcv_support and beats_controls
                                                    and (rule != "reversal" or versus_cash > 0))})
    tables = (accounts, metrics, pd.concat(gaps, ignore_index=True), pd.DataFrame(comparisons))
    return dict(zip(ECONOMIC_RESULTS, tables, strict=True)), {
        "attempt": datetime.now(timezone.utc).isoformat(), "scope": "development_m1_family_economics_120",
        "experiment_status": "completed", "family_attempt": report["attempt"], "reference_attempt": reference["attempt"],
        "variant_attempts": report["variant_attempts"], "min_history": REGIME_MIN_HISTORY, "test_interval": TEST_INTERVAL,
        "parameters": parameters, "decision_policy": DECISION_POLICY, "volatility_parameters": RISK_PARAMETERS,
        "model_probabilities": models, "protocol": PROTOCOL}


def load_or_run_m1_family_economics(root: Path) -> tuple[dict, dict]:
    """Reutilizar las mismas cuentas al revisar DSR/PBO y al mostrar las cuentas."""
    from tfm.data import read_result, save_result

    paths = root / "data/processed"
    if all((paths / f"{name}.{suffix}").is_file()
           for name in ECONOMIC_RESULTS for suffix in ("parquet", "json")):
        _, predictions = read_result(root, RESULT_NAMES[0])
        stored = {name: read_result(root, name) for name in ECONOMIC_RESULTS}
        report = stored[ECONOMIC_RESULTS[0]][1]
        if (report.get("attempt") and report.get("family_attempt") == predictions.get("attempt")
                and report.get("reference_attempt") == predictions.get("reference_attempt")
                and report.get("variant_attempts") == predictions.get("variant_attempts")
                and all(info.get("attempt") == report["attempt"] for _, info in stored.values())):
            return {name: table for name, (table, _) in stored.items()}, report
    tables, report = run_m1_family_economics(root)
    for name, table in tables.items():
        save_result(root, name, table, report)
    return tables, report
