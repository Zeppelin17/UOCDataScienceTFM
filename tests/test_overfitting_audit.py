"""Cobertura de la búsqueda y correspondencia de las cuentas con el registro."""

import json
from pathlib import Path

import pandas as pd
import pytest

from test_selection_returns import selection_inputs
from tfm.clustered_mda import VARIANT as MDA_VARIANT
from tfm.data import read_result, save_result
from tfm.economic_validation import TEST_INTERVAL
from tfm.economics import DECISION_POLICY, REFERENCE_ECONOMIC_RESULTS, RISK_PARAMETERS
from tfm.logistic import VARIANT as ALL_FEATURES_VARIANT
from tfm.m1_families import (ECONOMIC_RESULTS as FAMILY_ACCOUNTS, FAMILIES, MODELS,
                             RESULT_NAMES as FAMILY_RESULTS, VARIANTS as FAMILY_VARIANTS)
from tfm.overfitting_audit import CPCV_ONLY, IN_UPDATED, run_overfitting_audit
from tfm.overfitting_update import UPDATED_RESULTS, run_updated_overfitting
from tfm.regime_m2 import RESULT_NAMES as M2_RESULTS, VARIANT as M2_VARIANT
from tfm.regime_reference import REFERENCE_VARIANT, WALK_FORWARD_RESULT_NAMES
from tfm.screening import RULES
from tfm.selection_returns import AUDITED_FILTERS, FAMILY_POLICIES, FILTERS, RESULT_NAME, SELECTION_ALIASES, build_selection_returns
from tfm.walk_forward import SIGNAL_COLUMNS


@pytest.fixture
def audit_inputs(tmp_path):
    signals, components, forecasts, parameters, accounts = selection_inputs()
    matrix = build_selection_returns(signals, components, forecasts, parameters, accounts)
    history = tmp_path / "outputs/experiments"
    history.mkdir(parents=True)
    common = {"candidate_configurations_per_rule": 1, "strategies": list(RULES), "target": "label",
              "model_parameters": {"C": 1.0}, "parameters": parameters, "model_columns": ["a", "b"]}

    def attempt(variant, key, **settings):
        return {**common, "variant": variant, "attempt": key, "status": "completed", **settings}

    def write_log(name, entries):
        (history / f"{name}_trials.jsonl").write_text("\n".join(map(json.dumps, entries)), encoding="utf-8")

    last_block = SELECTION_ALIASES[ALL_FEATURES_VARIANT]
    candidates = {policy: {"variant": policy, "attempt": policy, "source": "predicciones"} for policy in FILTERS}
    candidates["Con_regimen"] = {"variant": last_block, "attempt": "L2_M1",
                                 "source": "reproducción del recorrido por bloques", "model_columns": ["b", "a"]}
    trials = [attempt(entry["variant"], policy, test_interval=TEST_INTERVAL) for policy, entry in candidates.items()]
    # Una repetición del mismo ajuste, una sombra y fechas fuera del desarrollo.
    trials.extend([attempt("L2_M1", "repetición", test_interval=TEST_INTERVAL),
                   attempt("sombra", "s", test_interval=TEST_INTERVAL, candidate_configurations_per_rule=0),
                   attempt("fuera", "f", test_interval=["1990-01", "2000-12"])])
    write_log("walk_forward", trials)
    original = attempt(ALL_FEATURES_VARIANT, "cpcv", development=["1927-01", "1989-12"], model_columns=["b", "a"])
    write_log("logistic", [original])
    write_log("clustered_mda", [attempt(MDA_VARIANT, "mda", development=["1927-01", "1989-12"])])
    write_log("reference_120", [attempt(REFERENCE_VARIANT, "ref-120", test_interval=TEST_INTERVAL)])
    write_log("compounds_m2", [attempt(M2_VARIANT, "m2-120", test_interval=TEST_INTERVAL)])
    metadata = {"test_interval": TEST_INTERVAL, "parameters": parameters, "decision_policy": DECISION_POLICY}
    save_result(tmp_path, RESULT_NAME, matrix, {**metadata, "attempt": "matrix", "candidates": candidates,
                                             "aliases": SELECTION_ALIASES})
    reference = {**metadata, "min_history": 120, "experiment_status": "completed"}
    save_result(tmp_path, WALK_FORWARD_RESULT_NAMES[1], forecasts,
                {**reference, "attempt": "ref-120", "variant": REFERENCE_VARIANT})
    m2 = forecasts.rename(columns={"probability_logistic": "probability_m1"}).assign(
        probability_m2=.4, validation_scheme="walk_forward", fit_status_m2="completed")
    save_result(tmp_path, M2_RESULTS[0], m2,
                {**reference, "attempt": "m2-120", "variant": M2_VARIANT, "reference_attempt": "ref-120"})
    updated = accounts.loc[~accounts.strategy.str.endswith(("_m0", "_m2", "_m3"))].copy()
    report = {**reference, "reference_attempt": "ref-120", "reference_variant": REFERENCE_VARIANT}
    save_result(tmp_path, REFERENCE_ECONOMIC_RESULTS[1], updated, report)
    return signals, components, forecasts, parameters, updated, report, attempt, write_log


def test_audit_counts_configurations_and_checks_economic_coverage(tmp_path, monkeypatch, audit_inputs):
    pytest.importorskip("IPython")
    *_, updated, report, attempt, write_log = audit_inputs
    original = attempt(ALL_FEATURES_VARIANT, "cpcv", development=["1927-01", "1989-12"], model_columns=["b", "a"])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    monkeypatch.setattr("tfm.data.project_root", lambda: tmp_path)
    monkeypatch.setattr("IPython.display.display", lambda *_: None)
    notebook = json.loads((Path(__file__).parents[1] / "notebooks/06_validacion_del_filtro.ipynb").read_text())
    cell, = [c for c in notebook["cells"] if c["id"] == "overfitting-audit-01"]
    assert cell["execution_count"] is None and not cell["outputs"]
    scope = {}
    exec(compile("".join(cell["source"]), "06:overfitting-audit", "exec"), scope)
    summary = scope["cobertura_dsr_pbo"]
    assert summary.identifiers.tolist() == [20, 20]
    assert summary.tested.tolist() == [19, 19]
    assert summary.attempts.tolist() == [21, 21]
    assert summary.comparable_accounts.tolist() == [17, 17]
    assert summary.forecast_only.tolist() == summary.cpcv_only.tolist() == [1, 1]
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before

    write_log("logistic", [{**original, "model_parameters": {"C": 2.0}}])
    with pytest.raises(ValueError, match="diez variables no coincide"):
        run_overfitting_audit(tmp_path)
    write_log("logistic", [original])
    bad = updated.copy()
    bad.loc[bad.strategy.eq("cash"), "net_return"] += .001
    save_result(tmp_path, REFERENCE_ECONOMIC_RESULTS[1], bad, report)
    with pytest.raises(ValueError, match="comparadores y el efectivo"):
        run_overfitting_audit(tmp_path)


def test_family_audit_adds_three_accounts_and_preserves_the_earlier_universes(tmp_path, monkeypatch, audit_inputs):
    signals, components, forecasts, _, accounts, reference, attempt, write_log = audit_inputs
    matrix, matrix_report = read_result(tmp_path, RESULT_NAME)
    # La política sintética de M2 necesita retornos con varianza también en el recorrido inicial.
    matrix.loc[matrix.policy.eq("L2_M2"), "net_return"] = matrix.loc[matrix.policy.eq("original"), "net_return"].to_numpy()
    save_result(tmp_path, RESULT_NAME, matrix, matrix_report)
    m2, m2_report = read_result(tmp_path, M2_RESULTS[0])
    save_result(tmp_path, M2_RESULTS[0], m2.assign(probability_m2=.65), m2_report)

    attempts = {model: f"attempt-{model}" for model in FAMILIES}
    write_log("m1_families_120", [attempt(variant, attempts[model], test_interval=TEST_INTERVAL,
              model_columns=SIGNAL_COLUMNS, model_parameters=FAMILIES[model][1], min_history=120,
              batch_attempt="families") for model, variant in FAMILY_VARIANTS.items()])
    family_prediction_report = {**reference, "scope": "development_m1_family_comparison_120",
                                "attempt": "families", "variant_attempts": attempts}
    save_result(tmp_path, FAMILY_RESULTS[0], forecasts, family_prediction_report)
    new_accounts = pd.concat(
        [accounts, *(accounts.loc[accounts.strategy.eq(rule)].assign(strategy=f"{rule}_{model.lower()}")
                     for rule in RULES for model in FAMILIES)],
        ignore_index=True)
    family_report = {**reference, "scope": "development_m1_family_economics_120", "family_attempt": "families",
                     "attempt": "accounts-family", "variant_attempts": attempts, "volatility_parameters": RISK_PARAMETERS,
                     "model_probabilities": {"M1": MODELS["L2_M1"], **{model: MODELS[model] for model in FAMILIES}}}
    save_result(tmp_path, FAMILY_ACCOUNTS[0], new_accounts, family_report)

    raw = {"shiller_signals": signals, "monthly_return_components": components}
    monkeypatch.setattr("tfm.data.read_result", lambda root, name: (raw[name], {}) if name in raw else read_result(root, name))
    tables, info = run_updated_overfitting(tmp_path)
    _, returns, dsr, pbo, splits = UPDATED_RESULTS
    assert info["filters"] == list(AUDITED_FILTERS)
    assert info["registered_configurations"] == dict.fromkeys(RULES, 22)
    assert {r["configuration"] for r in info["configurations_without_accounts"]} == {MDA_VARIANT}
    assert tables[returns].groupby(["rule", "policy"]).size().eq(480).all()
    assert tables[dsr].accounts.eq(21).all() and tables[dsr].registered_trials.eq(22).all()
    assert tables[pbo].groupby("rule").trials.apply(list).tolist() == [[16, 18, 21]] * 2
    assert tables[splits].groupby("rule").size().eq(12870).all()
    for name, table in tables.items():
        save_result(tmp_path, name, table, info)
    summary, inventory = run_overfitting_audit(tmp_path)
    assert summary.comparable_accounts.tolist() == [21, 21]
    assert summary.in_updated.tolist() == [5, 5]
    assert inventory.loc[inventory.configuration.eq(MDA_VARIANT), "status"].eq(CPCV_ONLY).all()
    assert inventory.loc[inventory.series.isin(FAMILY_POLICIES.values()), "status"].eq(IN_UPDATED).all()

    changed = new_accounts.copy()
    changed.loc[changed.strategy.eq("momentum_m1"), "net_return"] += .001
    save_result(tmp_path, FAMILY_ACCOUNTS[0], changed, family_report)
    with pytest.raises(ValueError, match="reproducir M1"):
        run_updated_overfitting(tmp_path)
    with pytest.raises(ValueError, match="DSR y PBO actualizados"):
        read_result(tmp_path, dsr)
