"""Ensayo reproducible con inputs sintéticos y límite temporal explícito."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfm.diagnostics import END, START
from tfm.economic_validation import paired_sharpe_test
from tfm.final_rehearsal import evaluate_rehearsal
from tfm.sources.shiller import INSTRUMENT
from test_logistic import PARAMETERS, fixture_samples


def test_rehearsal_rejects_dates_outside_development_before_inspecting_inputs():
    before_development = ("1926-12", "1929-12")
    after_development = ("1988-01", "1990-01")
    for start, end in (before_development, after_development):
        with pytest.raises(ValueError, match="solo admite fechas"):
            evaluate_rehearsal(None, None, None, PARAMETERS, start=start, end=end)


def test_notebook_rehearses_prefix_and_reports_a_partial_last_year(monkeypatch):
    pytest.importorskip("IPython")
    features, _, _ = fixture_samples()
    source_calendar = pd.period_range("1924-12", END, freq="M").astype(str)
    growth = np.random.default_rng(45).normal(.004, .035, len(source_calendar))
    monthly = pd.DataFrame({"asset": INSTRUMENT, "period": source_calendar,
                            "price_monthly_mean": 100 * np.cumprod(1 + growth), "dividend_annualized": 2.})
    rf = pd.DataFrame({"period": pd.period_range(START, END, freq="M").astype(str), "rf_return": .002})
    monkeypatch.setattr("tfm.data.load_monthly", lambda _: monthly)
    monkeypatch.setattr("tfm.data.load_french_rf", lambda _: (rf, {}))
    inputs = {"monthly_features": (features, {}), "labelled_signals": (None, {"parameters": PARAMETERS})}
    monkeypatch.setattr("tfm.data.read_result", lambda _, name: inputs[name])
    monkeypatch.setattr("tfm.data.project_root", lambda: Path.cwd())
    monkeypatch.setattr("IPython.display.display", lambda *_: None)
    book = json.loads((Path(__file__).parents[1] / "notebooks/evaluacion_final.ipynb").read_text())
    scope = {}
    for cell in book["cells"]:
        if cell["cell_type"] == "code" and "final-rehearsal" in cell["metadata"]["tags"]:
            assert cell["execution_count"] is None and not cell["outputs"]
            exec(compile("".join(cell["source"]), "evaluacion_final", "exec"), scope)
    result = scope["ensayo"]
    assert result["prefix_check"].status.item() == "passed"
    calendar = result["calendar"]
    assert (calendar.last_training_label < calendar.purged_target).all()
    assert result["accounts"].groupby("strategy").size().eq(118).all()
    assert result["accounts"].strategy.nunique() == 9
    assert result["accounts"].period.max() == "1989-10"
    assert result["economics"].groupby("segment").size().eq(9).all()
    identical = result["sharpe"].iloc[0]
    assert identical.sharpe_difference == 0 and pd.isna(identical.ci_low)


def test_truncated_block_bootstrap_keeps_the_exact_month_count_and_pairing():
    rng = np.random.default_rng(27)
    pairs = rng.normal([.003, .005], .02, size=(38, 2))
    estimate = paired_sharpe_test(pairs, repetitions=499, allow_partial=True)
    inverse = paired_sharpe_test(pairs[:, ::-1], repetitions=499, allow_partial=True)
    assert estimate["months"] == 38
    assert estimate["ci_low"] == pytest.approx(-inverse["ci_high"])
    assert estimate["p_value"] == inverse["p_value"]
