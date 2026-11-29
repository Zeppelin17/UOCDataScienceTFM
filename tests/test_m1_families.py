"""Fechas comunes, cuentas y trazabilidad de las familias de M1."""

import numpy as np
import pandas as pd
import pytest

from test_economics import economic_inputs
from tfm.data import read_result, save_result
from tfm.m1_families import (ECONOMIC_RESULTS, FAMILIES, KEYS, MODELS, RESULT_NAMES,
                             _fit_family, run_m1_family_economics)
from tfm.regime_reference import TEST_INTERVAL, WALK_FORWARD_RESULT_NAMES
from tfm.walk_forward import SIGNAL_COLUMNS


def test_family_uses_only_training_rows_and_aligns_to_reference_keys():
    samples = pd.DataFrame([
        {"strategy": rule, "target_period": month, "label": label,
         SIGNAL_COLUMNS[0]: first, SIGNAL_COLUMNS[1]: -first}
        for rule in ("momentum", "reversal")
        for month, label, first in (
            ("1949-10", 0, .10), ("1949-11", 1, .20), ("1949-12", 1, .99),
            ("1950-01", 1, .40), ("1950-02", 0, .30))
    ])
    splits = pd.DataFrame({"split_id": 1, "target_period": samples.target_period.unique(),
                           "role": ["train", "train", "purge", "validation", "validation"]})
    reference = samples.loc[samples.target_period.ge("1950-01")].assign(split_id=1)[KEYS].iloc[::-1]

    class CheckingClassifier:
        def fit(self, x, y):
            np.testing.assert_array_equal(x, [[.10, -.10], [.20, -.20]])
            np.testing.assert_array_equal(y, [0, 1])
            return self

        def predict_proba(self, x):
            return np.column_stack([1 - x[:, 0], x[:, 0]])

    probabilities = _fit_family(samples, splits, reference, CheckingClassifier)
    np.testing.assert_array_equal(probabilities, [.30, .40, .30, .40])
    with pytest.raises(ValueError, match="no coincide"):
        _fit_family(samples, splits, reference.iloc[1:], CheckingClassifier)


def test_economic_families_keep_the_logistic_path_and_reject_stale_forecasts(tmp_path, monkeypatch):
    monthly, signals, components, reference, parameters, _ = economic_inputs()
    predictions = reference.assign(**{MODELS[model]: reference.probability_logistic for model in FAMILIES})
    stability = pd.DataFrame([{"strategy": rule, "candidate_model": model,
                               "predictive_support": True, "cpcv_support": True}
                              for rule in ("momentum", "reversal") for model in FAMILIES])
    report = {"attempt": "batch", "reference_attempt": "linear",
              "variant_attempts": {model: model for model in FAMILIES}, "min_history": 120,
              "scope": "development_m1_family_comparison_120", "experiment_status": "completed",
              "parameters": parameters, "test_interval": TEST_INTERVAL}
    saved = {RESULT_NAMES[0]: (predictions, report), RESULT_NAMES[3]: (stability, report.copy()),
             WALK_FORWARD_RESULT_NAMES[1]: (reference, {"attempt": "linear"}),
             "labelled_signals": (pd.DataFrame(), {"parameters": parameters}),
             "shiller_signals": (signals, {}), "monthly_return_components": (components, {})}
    monkeypatch.setattr("tfm.data.read_result", lambda root, name: saved[name])
    monkeypatch.setattr("tfm.data.load_monthly", lambda root: monthly)
    tables, info = run_m1_family_economics(tmp_path)
    accounts, metrics, gaps, comparisons = ECONOMIC_RESULTS
    assert tables[accounts].groupby("strategy").size().eq(480).all()
    assert tables[gaps].log_capital_gap.eq(0).all()
    assert not tables[comparisons].warrants_review.any()
    counts = tables[metrics].set_index("strategy").accepted_signals
    assert counts["momentum_rf_m1"] == counts["momentum_m1"]
    assert info["reference_attempt"] == "linear"

    saved[RESULT_NAMES[3]][1]["attempt"] = "stale"
    with pytest.raises(ValueError, match="sección 14"):
        run_m1_family_economics(tmp_path)
    saved[RESULT_NAMES[3]] = (stability.iloc[:-1], report)
    with pytest.raises(ValueError, match="Faltan comparaciones predictivas"):
        run_m1_family_economics(tmp_path)


def test_republishing_reference_invalidates_only_dependent_family_tables(tmp_path):
    table = pd.DataFrame({"value": [1]})
    for name in (*RESULT_NAMES, *ECONOMIC_RESULTS):
        save_result(tmp_path, name, table, {})
    save_result(tmp_path, RESULT_NAMES[0], table, {})
    pd.testing.assert_frame_equal(read_result(tmp_path, RESULT_NAMES[0])[0], table)
    with pytest.raises(ValueError, match="sección 11"):
        read_result(tmp_path, ECONOMIC_RESULTS[0])
    save_result(tmp_path, WALK_FORWARD_RESULT_NAMES[1], table, {})
    with pytest.raises(ValueError, match="sección 14"):
        read_result(tmp_path, RESULT_NAMES[0])
