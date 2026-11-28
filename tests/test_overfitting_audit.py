"""Cobertura de la búsqueda y correspondencia de las cuentas con el registro."""

import json
from pathlib import Path

import pandas as pd
import pytest

from test_selection_returns import selection_inputs
from tfm.clustered_mda import VARIANT as MDA_VARIANT
from tfm.data import save_result
from tfm.economic_validation import TEST_INTERVAL
from tfm.economics import DECISION_POLICY, REFERENCE_ECONOMIC_RESULTS
from tfm.logistic import VARIANT as ALL_FEATURES_VARIANT
from tfm.overfitting_audit import run_overfitting_audit
from tfm.regime_m2 import RESULT_NAMES as M2_RESULTS, VARIANT as M2_VARIANT
from tfm.regime_reference import REFERENCE_VARIANT, WALK_FORWARD_RESULT_NAMES
from tfm.screening import RULES
from tfm.selection_returns import FILTERS, RESULT_NAME, SELECTION_ALIASES, build_selection_returns


def test_audit_counts_configurations_and_checks_economic_coverage(tmp_path, monkeypatch):
    pytest.importorskip("IPython")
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
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    monkeypatch.setattr("tfm.data.project_root", lambda: tmp_path)
    monkeypatch.setattr("IPython.display.display", lambda *_: None)
    notebook = json.loads((Path(__file__).parents[1] / "notebooks/14_referencia_walk_forward.ipynb").read_text())
    cell, = [c for c in notebook["cells"] if c["id"] == "overfitting-audit-01"]
    assert cell["execution_count"] is None and not cell["outputs"]
    scope = {}
    exec(compile("".join(cell["source"]), "14:overfitting-audit", "exec"), scope)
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
