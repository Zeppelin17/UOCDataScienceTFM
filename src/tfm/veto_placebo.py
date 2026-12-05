"""Placebo económico de vetos de momentum en el desarrollo 1950–1989."""

from pathlib import Path

import numpy as np
import pandas as pd

from tfm.economic_validation import TEST_INTERVAL, load_reference_economic_accounts
from tfm.economics import REFERENCE_ECONOMIC_RESULTS, THRESHOLD
from tfm.simulation import simulate_baselines, summarize_baselines


REPETITIONS = 1000
SEED = 42
EPISODE = ("1987-10", "1987-11")
SCENARIOS = {"unconditional": "Vetos al azar", "fixed_1987": "Con los dos vetos de 1987"}


def _draw_vetoes(active, count, forced, rng):
    remaining = np.setdiff1d(active, forced)
    sample = rng.choice(remaining, size=count - len(forced), replace=False)
    return np.concatenate((forced, sample))


def summarize_placebos(draws: pd.DataFrame, observed: float) -> pd.DataFrame:
    """Comunicar el percentil estricto y contar los empates en la cola superior."""
    records = []
    for scenario, group in draws.groupby("scenario", sort=False):
        scores = group.sharpe
        records.append({
            "scenario": scenario, "repetitions": len(scores), "sharpe_m1": observed,
            "median": scores.median(), "p95": scores.quantile(.95),
            "m1_percentile": 100 * scores.lt(observed).mean(),
            "equal_or_higher": int(scores.ge(observed).sum()),
            "both_episode_vetoes": int(group.both_episode_vetoes.sum()),
        })
    return pd.DataFrame(records)


def run_veto_placebo(root: Path, *, progress=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simular las dos distribuciones sin ajustar modelos ni escribir resultados."""
    from tfm.data import read_result

    accounts, report = load_reference_economic_accounts(root)
    decisions, origin = read_result(root, REFERENCE_ECONOMIC_RESULTS[0])
    keys = ("reference_attempt", "parameters", "decision_policy", "test_interval", "min_history")
    if any(origin.get(key) != report[key] for key in keys):
        raise ValueError("Repite las cuentas de M1 con 120 meses para recuperar sus decisiones vigentes.")
    parameters = report["parameters"]
    signals, _ = read_result(root, "shiller_signals")
    components, _ = read_result(root, "monthly_return_components")
    signals = signals.loc[signals.target_period.between(*TEST_INTERVAL)].reset_index(drop=True)
    components = components.loc[components.period.between(*TEST_INTERVAL)].reset_index(drop=True)
    decisions = decisions.loc[decisions.rule.eq("momentum") & decisions.model.eq("M1")].reset_index(drop=True)
    calendar = pd.period_range(*TEST_INTERVAL, freq="M").astype(str).tolist()
    if any(list(values) != calendar for values in
           (signals.target_period, components.period, decisions.target_period)):
        raise ValueError("Se necesita el calendario común completo de 1950–1989.")

    original = signals.momentum_signal.to_numpy()
    active = np.flatnonzero(original == 1)
    probabilities = decisions.probability.to_numpy(dtype=float, na_value=np.nan)
    filtered = decisions.filtered_signal.to_numpy()
    episode = np.flatnonzero(signals.target_period.isin(EPISODE))
    count = int((original != filtered).sum())
    if (len(active) != 331 or count != 52 or not np.isin(original, [0, 1]).all()
            or not np.array_equal(decisions.original_signal.to_numpy(), original)
            or not np.isfinite(probabilities[active]).all()
            or not np.array_equal(filtered, original * (probabilities > THRESHOLD))
            or not np.isin(episode, active).all() or filtered[episode].any()):
        raise ValueError("Las decisiones no reproducen las 331 señales y los 52 vetos de M1 de referencia.")

    def replay(positions):
        return simulate_baselines(components, signals.assign(momentum_signal=positions),
                                  parameters, strategies=("momentum",))

    def sharpe(account):
        value = summarize_baselines(account, parameters, strategies={"momentum": "Momentum"})[0]["sharpe"]
        if value is None or not np.isfinite(value):
            raise ValueError("El Sharpe neto anualizado debe ser estimable en todas las cuentas.")
        return value

    observed_account = replay(filtered)
    for name, replayed in (("momentum", replay(original)), ("momentum_m1", observed_account)):
        published = accounts.loc[accounts.strategy.eq(name)].reset_index(drop=True)
        pd.testing.assert_frame_equal(replayed.drop(columns="strategy"), published.drop(columns="strategy"),
                                      check_exact=True, check_dtype=False)
    observed = sharpe(observed_account)

    draws = []
    streams = np.random.SeedSequence(SEED).spawn(len(SCENARIOS))
    for scenario, seed in zip(SCENARIOS, streams, strict=True):
        rng = np.random.default_rng(seed)
        forced = episode if scenario == "fixed_1987" else np.empty(0, dtype=int)
        for repetition in range(1, REPETITIONS + 1):
            vetoes = _draw_vetoes(active, count, forced, rng)
            positions = original.copy()
            positions[vetoes] = 0
            draws.append({"scenario": scenario, "repetition": repetition, "vetoes": count,
                          "both_episode_vetoes": bool(np.isin(episode, vetoes).all()),
                          "sharpe": sharpe(replay(positions))})
            if progress and repetition % 250 == 0:
                progress(scenario, repetition, REPETITIONS)
    draws = pd.DataFrame(draws)
    return draws, summarize_placebos(draws, observed)
