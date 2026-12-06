"""Comprobar el corte, el recorrido fuera de muestra y su publicación."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfm.diagnostics import HISTORY_START, INDUSTRIES, START
from tfm.features import build_monthly_features
from tfm.final_evaluation import CENTRAL_PARAMETERS, RESULT_FOLDER, run_final_evaluation
from tfm.final_sources import _coverage_cutoff, _parse_fred_table
from tfm.sources.shiller import INSTRUMENT


def test_source_coverage_respects_lag_and_the_last_complete_price_month():
    coverage = dict(shiller="2026-09", rf="2026-10", industries="2026-07", BAA="2026-10", AAA="2026-10")
    assert _coverage_cutoff(coverage) == "2026-09"
    assert _coverage_cutoff({**coverage, "industries": "2026-06"}) == "2026-08"
    assert _coverage_cutoff(dict.fromkeys(coverage, "2026-12")) == "2026-10"
    with pytest.raises(ValueError, match="segundo subperiodo"):
        _coverage_cutoff({**coverage, "shiller": "2007-12"})


def test_fred_table_reads_extra_rows_and_rejects_an_internal_gap():
    html = """<th>Series ID</th><td>BAA</td>
    <table id="data-table-observations">
    <tr><th scope="row">1989-12-01</th><td>9.8</td></tr>
    </table><div id="extra-rows">#1990-01-01|9.9#1990-02-01|10.0</div>"""
    table = _parse_fred_table(html.encode(), "BAA")
    assert table.period.tolist() == ["1989-12", "1990-01", "1990-02"]
    assert table.yield_percent.tolist() == [9.8, 9.9, 10.0]
    with pytest.raises(ValueError, match="meses ausentes"):
        _parse_fred_table(html.replace("#1990-01-01|9.9", "").encode(), "BAA")


def test_final_notebook_produces_complete_accounts_and_reopens_sealed_results(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    pytest.importorskip("IPython")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))

    end = "2008-07"
    months = pd.period_range(HISTORY_START, end, freq="M").astype(str)
    rng = np.random.default_rng(45)
    growth = rng.normal(.004, .035, len(months))
    monthly = pd.DataFrame({"asset": INSTRUMENT, "period": months,
                            "price_monthly_mean": 100 * np.cumprod(1 + growth), "dividend_annualized": 2.})
    context_months = months[months >= "1926-07"]
    industries = pd.DataFrame(rng.normal(.004, .035, (len(context_months), len(INDUSTRIES))), columns=INDUSTRIES)
    industries["period"] = context_months
    baa = pd.DataFrame({"period": context_months, "yield_percent": rng.normal(6., .3, len(context_months))})
    aaa = pd.DataFrame({"period": context_months, "yield_percent": rng.normal(5., .2, len(context_months))})
    features = build_monthly_features(monthly, industries, baa, aaa, end=end)
    rf = pd.DataFrame({"period": months[months >= START], "rf_return": .002})
    monkeypatch.setattr("tfm.final_sources.cache_final_originals", lambda _: None)
    monkeypatch.setattr("tfm.final_sources.prepare_final_inputs",
                        lambda _: (monthly, features, rf, {"actual_cutoff": end}))
    monkeypatch.setattr("tfm.data.read_result", lambda *_: (None, {"parameters": CENTRAL_PARAMETERS}))
    monkeypatch.setattr("tfm.data.project_root", lambda: tmp_path)
    monkeypatch.setattr("IPython.display.display", lambda *_: None)
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    for name in ("shiller_monthly", "french_rf_monthly", "monthly_features", "labelled_signals"):
        features.iloc[:1].to_parquet(processed / f"{name}.parquet")

    book = json.loads((Path(__file__).parents[1] / "notebooks/evaluacion_final.ipynb").read_text())
    scope = {}
    for cell in book["cells"]:
        if cell["cell_type"] == "code" and "final-evaluation" in cell["metadata"]["tags"]:
            assert cell["execution_count"] is None and not cell["outputs"]
            exec(compile("".join(cell["source"]), "evaluacion_final", "exec"), scope)
    tables = scope["tablas_finales"]
    calendar = tables["calendar"]
    assert calendar.purged_target.tolist() == [f"{year}-12" for year in range(1989, 2008)]
    assert calendar.last_training_label.lt(calendar.purged_target).all()
    assert tables["decisions"].target_period.tolist() == pd.period_range("1990-01", end, freq="M").astype(str).tolist()
    assert tables["sharpe"].months.eq(223).all()
    assert tables["predictive"].first_period.tolist() == ["1990-01", "1990-01", "2008-01"]
    for _, rows in tables["accounts"].groupby("strategy"):
        assert len(rows) == 223
        assert rows.capital_start.iloc[0] == 100
        np.testing.assert_array_equal(rows.capital_start.iloc[1:], rows.capital_end.iloc[:-1])
        assert rows.liquidation_cost.iloc[:-1].eq(0).all()
    assert tables["accounts"].strategy.nunique() == 9

    def unexpected_refit(*args, **kwargs):
        pytest.fail("La lectura de resultados no debe repetir el ajuste.")

    monkeypatch.setattr("tfm.final_evaluation.evaluate_final_period", unexpected_refit)
    reopened, report = run_final_evaluation(tmp_path)
    pd.testing.assert_frame_equal(reopened["accounts"], tables["accounts"])
    assert report["evaluation_interval"] == ["1990-01", end]
    (tmp_path / RESULT_FOLDER / "accounts.parquet").write_bytes(b"modified")
    with pytest.raises(ValueError, match="accounts"):
        run_final_evaluation(tmp_path)
