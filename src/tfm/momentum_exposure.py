"""Control exploratorio para distinguir exposición media y selección de meses."""

from pathlib import Path

import numpy as np
import pandas as pd

from tfm.economic_validation import TEST_INTERVAL, load_reference_economic_accounts
from tfm.economics import build_economic_decisions
from tfm.regime_reference import WALK_FORWARD_RESULT_NAMES
from tfm.sensitivity import TRANSACTION_RATES
from tfm.simulation import simulate_baselines, summarize_baselines


LABELS = {"momentum": "Momentum original", "momentum_matched": "Momentum · exposición equiparada",
          "momentum_m1": "Momentum · M1"}


def compare_momentum_exposure(signals: pd.DataFrame, components: pd.DataFrame, predictions: pd.DataFrame,
                              saved: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """Simular la misma exposición media con las fechas de la regla original."""
    rule = "momentum"
    decisions = build_economic_decisions(signals, predictions.loc[predictions.strategy.eq(rule)], rules=(rule,),
                                         model_probabilities={"M1": "probability_logistic"})
    filtered = signals.assign(momentum_signal=decisions.filtered_signal.to_numpy())
    active = int(decisions.original_signal.ne(0).sum())
    if not active:
        raise ValueError("El control de exposición necesita señales activas de momentum.")
    scale = int(decisions.accepted.sum()) / active
    exposure = pd.Series(scale, index=components.period)

    central = parameters["transaction_cost_rate"]
    comparisons = []
    for rate in sorted(set(TRANSACTION_RATES) | {central}):
        params = {**parameters, "transaction_cost_rate": rate}
        original = simulate_baselines(components, signals, params, strategies=(rule,))
        model = simulate_baselines(components, filtered, params, strategies=(rule,)).assign(strategy="momentum_m1")
        control = simulate_baselines(components, signals, params, strategies=(rule,), exposure_scale=exposure)
        control["strategy"] = "momentum_matched"
        if not np.isclose(control.position.mean(), model.position.mean(), rtol=0, atol=1e-12):
            raise ValueError("El control debe reproducir la exposición media de M1.")
        if rate == central:
            for account in (original, model):
                reference = saved.loc[saved.strategy.eq(account.strategy.iloc[0]), account.columns]
                try:
                    pd.testing.assert_frame_equal(account, reference.reset_index(drop=True),
                                                  check_exact=True, check_dtype=False)
                except AssertionError as exc:
                    raise ValueError("La simulación central debe reproducir las cuentas guardadas de M1 y momentum.") from exc
        accounts = pd.concat([original, control, model], ignore_index=True)
        summary = pd.DataFrame(summarize_baselines(accounts, params, strategies=LABELS))
        summary["mean_exposure"] = summary.strategy.map(accounts.groupby("strategy").position.mean())
        summary["transaction_cost_rate"] = rate
        summary["central"] = rate == central
        comparisons.append(summary)
    return pd.concat(comparisons, ignore_index=True)


def run_momentum_exposure(root: Path) -> pd.DataFrame:
    from tfm.data import read_result

    accounts, report = load_reference_economic_accounts(root)
    forecasts, origin = read_result(root, WALK_FORWARD_RESULT_NAMES[1])
    if origin.get("attempt") != report["reference_attempt"]:
        raise ValueError("Las probabilidades y las cuentas de M1 deben proceder del mismo ajuste.")
    signals, _ = read_result(root, "shiller_signals")
    components, _ = read_result(root, "monthly_return_components")
    signals = signals.loc[signals.target_period.between(*TEST_INTERVAL)].reset_index(drop=True)
    components = components.loc[components.period.between(*TEST_INTERVAL)].reset_index(drop=True)
    return compare_momentum_exposure(signals, components, forecasts, accounts, report["parameters"])
