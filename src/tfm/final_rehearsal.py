"""Ensayo del protocolo final sobre meses del desarrollo, sin acceso al tramo reservado."""

from pathlib import Path

import pandas as pd

from tfm.diagnostics import END, START
from tfm.economic_validation import SHARPE_REFERENCES, paired_sharpe_test
from tfm.economics import ACCOUNT_LABELS, build_economic_decisions, simulate_economic_references
from tfm.labels import build_monthly_labels
from tfm.logistic import _sklearn, fit_partition
from tfm.returns import build_return_components
from tfm.screening import REGIME_MIN_HISTORY
from tfm.signals.shiller import build_price_signals
from tfm.simulation import simulate_baselines, summarize_baselines
from tfm.validation import PURGE_MONTHS, prepare_validation_samples
from tfm.walk_forward import SIGNAL_COLUMNS


REHEARSAL_INTERVAL = ("1980-01", "1989-10")
PREFIX_CUTOFF = "1984-10"
REHEARSAL_BREAK = "1985-01"


def _check_interval(start: str, end: str) -> pd.PeriodIndex:
    if not START <= start <= end <= END:
        raise ValueError("El ensayo solo admite fechas hasta diciembre de 1989.")
    months = pd.period_range(start, end, freq="M")
    if months[0].month != 1 or len(months) < 24 or (str(months[0]), str(months[-1])) != (start, end):
        raise ValueError("El ensayo requiere meses completos, empezar en enero y abarcar al menos 24 meses.")
    return months


def _annual_momentum(samples: pd.DataFrame, months: pd.PeriodIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    active = samples.loc[samples.strategy.eq("momentum") & samples.sample_usable]
    predictions, calendar = [], []
    for split_id, year in enumerate(months.year.unique(), 1):
        first = pd.Period(f"{year}-01", freq="M")
        cutoff = str(first - PURGE_MONTHS)
        train = active.loc[active.label_end_period.lt(cutoff)]
        test = active.loc[active.target_period.between(str(first), str(min(first + 11, months[-1])))]
        forecasts, _, report = fit_partition(train, test, strategy="momentum", split_id=split_id,
                                             columns=SIGNAL_COLUMNS)
        if report["status"] != "completed":
            raise ValueError(f"El ajuste de momentum para {year} requiere las dos clases y convergencia.")
        predictions.append(forecasts.assign(test_year=year))
        calendar.append({"year": year, "purged_target": cutoff,
                         "last_training_label": train.label_end_period.max(),
                         "train_examples": len(train), "test_signals": len(test)})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(calendar)


def evaluate_walk_forward_m1(monthly: pd.DataFrame, features: pd.DataFrame, rf: pd.DataFrame,
                             parameters: dict, months: pd.PeriodIndex) -> dict[str, pd.DataFrame]:
    """Motor compartido por el ensayo y el periodo final fijado por sus coordinadores."""
    start, end = str(months[0]), str(months[-1])
    monthly = monthly.loc[monthly.period.le(end)].reset_index(drop=True)
    features = features.loc[features.target_period.le(end)].reset_index(drop=True)
    rf = rf.loc[rf.period.between(START, end)].reset_index(drop=True)
    signals = build_price_signals(monthly)
    signals = signals.loc[signals.target_period.between(START, end)].reset_index(drop=True)
    components = build_return_components(monthly, rf, start=START, end=end)
    labels = build_monthly_labels(components, signals, parameters, end=end).merge(
        features, on=["asset", "target_period", "decision_period"], how="left", validate="many_to_one")
    labels["training_ready"] = labels.features_ready & labels.has_signal
    samples, _ = prepare_validation_samples(features, labels, min_history=REGIME_MIN_HISTORY, end=end)
    predictions, calendar = _annual_momentum(samples, months)
    signals = signals.loc[signals.target_period.ge(start)].reset_index(drop=True)
    components = components.loc[components.period.ge(start)].reset_index(drop=True)
    decisions = build_economic_decisions(signals, predictions, rules=("momentum",), interval=(start, end),
                                         model_probabilities={"M1": "probability_logistic"}, end_limit=end)
    references = simulate_economic_references(monthly, signals, components, parameters)
    m1_signals = signals.assign(momentum_signal=decisions.filtered_signal.to_numpy())
    model = simulate_baselines(components, m1_signals, parameters, strategies=("momentum",))
    accounts = pd.concat([references, model.assign(strategy="momentum_m1")], ignore_index=True)
    return {"samples": samples, "calendar": calendar, "predictions": predictions,
            "decisions": decisions, "accounts": accounts}


def evaluate_rehearsal(monthly: pd.DataFrame, features: pd.DataFrame, rf: pd.DataFrame, parameters: dict, *,
                       start: str, end: str) -> dict[str, pd.DataFrame]:
    months = _check_interval(start, end)
    if any(not values.le(END).all() for values in (monthly.period, features.target_period, rf.period)):
        raise ValueError("Las entradas del ensayo deben proceder únicamente del desarrollo.")
    return evaluate_walk_forward_m1(monthly, features, rf, parameters, months)


def summarize_m1_predictions(predictions: pd.DataFrame) -> dict:
    _, _, log_loss, roc_auc_score = _sklearn()
    probabilities = predictions.probability_logistic
    labels = predictions.label
    return {"signals": len(predictions), "positive": int(labels.sum()), "negative": int(len(labels) - labels.sum()),
            "auc": roc_auc_score(labels, probabilities) if labels.nunique() == 2 else None,
            "log_loss": log_loss(labels, probabilities, labels=[0, 1]) if len(labels) else None}


def summarize_walk_forward_m1(tables: dict, parameters: dict, *, break_month: str) -> dict[str, pd.DataFrame]:
    accounts = tables["accounts"]
    summaries = []
    for phase, selection in (("Completo", accounts), ("Primer tramo", accounts.loc[accounts.period.lt(break_month)]),
                             ("Segundo tramo", accounts.loc[accounts.period.ge(break_month)])):
        for name, rows in selection.groupby("strategy", sort=False):
            params = {**parameters, "initial_capital": float(rows.capital_start.iloc[0])}
            summary, = summarize_baselines(rows, params, strategies={name: ACCOUNT_LABELS[name]})
            summaries.append({"segment": phase, "first_period": rows.period.iloc[0],
                              "last_period": rows.period.iloc[-1], **summary})
    wide = accounts.pivot(index="period", columns="strategy", values="net_return")
    rf = accounts.loc[accounts.strategy.eq("cash")].set_index("period").rf_return
    metrics = pd.DataFrame(summaries)
    sharpe = metrics.loc[metrics.segment.eq("Completo")].set_index("strategy").sharpe
    contrast = []
    for name in SHARPE_REFERENCES:
        pair = wide[["momentum_m1", name]].sub(rf, axis=0)
        try:
            comparison = paired_sharpe_test(pair.to_numpy(), allow_partial=True)
            comparison["status"] = "Estimable"
        except ValueError as exc:
            comparison = {"months": len(pair), "sharpe_candidate": sharpe["momentum_m1"],
                          "sharpe_reference": sharpe[name], "sharpe_difference": sharpe["momentum_m1"] - sharpe[name],
                          "ci_low": None, "ci_high": None, "p_value": None, "status": str(exc)}
        contrast.append({"reference": ACCOUNT_LABELS[name], **comparison})
    return {"economics": metrics, "sharpe": pd.DataFrame(contrast)}


def run_final_rehearsal(root: Path) -> dict[str, pd.DataFrame]:
    from tfm.data import load_french_rf, load_monthly, read_result

    monthly = load_monthly(root)
    features, _ = read_result(root, "monthly_features")
    rf, _ = load_french_rf(root)
    _, label_report = read_result(root, "labelled_signals")
    args = (monthly, features, rf, label_report["parameters"])
    start, end = REHEARSAL_INTERVAL
    tables = evaluate_rehearsal(*args, start=start, end=end)
    shortened = evaluate_rehearsal(*args, start=start, end=PREFIX_CUTOFF)
    for table_name in ("samples", "predictions", "decisions"):
        prefix = tables[table_name].loc[lambda t: t.target_period.le(PREFIX_CUTOFF)]
        pd.testing.assert_frame_equal(prefix.reset_index(drop=True), shortened[table_name], check_exact=True)
    # Liquidar en otro mes cambia el cierre del propio mes de corte.
    before_close = tables["accounts"].loc[lambda t: t.period.lt(PREFIX_CUTOFF)]
    shortened_prefix = shortened["accounts"].loc[lambda t: t.period.lt(PREFIX_CUTOFF)]
    pd.testing.assert_frame_equal(before_close.reset_index(drop=True), shortened_prefix.reset_index(drop=True),
                                  check_exact=True)
    predictive = summarize_m1_predictions(tables["predictions"])
    return {**tables, **summarize_walk_forward_m1(tables, args[3], break_month=REHEARSAL_BREAK),
            "predictive": pd.DataFrame([{name: predictive[name] for name in ("signals", "auc", "log_loss")}]),
            "prefix_check": pd.DataFrame([{"cutoff": PREFIX_CUTOFF, "status": "passed"}])}
