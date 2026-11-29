"""Causalidad, estadística conocida, sombras completas y recorrido persistido sin red."""

import json
from itertools import cycle
from pathlib import Path
from statistics import stdev

import numpy as np
import pandas as pd
import pytest

from tfm.data import (calculate_signals, prepare_french_data, prepare_return_components,
                      prepare_shiller_data, read_result, save_result)
from tfm.features import FEATURE_COLUMNS, build_monthly_features
from tfm.labels import build_monthly_labels
from tfm.screening import (PREVIOUS_RESULT_NAMES, REGIME_FEATURE_COLUMNS, REGIME_MIN_HISTORY, RESULT_NAMES,
                           bh_adjust, describe_regimes, hac_regression, screen_relationships, transform_features)
from tfm.simulation import simulate_baselines
from tfm.sources.shiller import INSTRUMENT, XLS_SIGNATURE
from test_features import inputs as feature_inputs
from test_return_components import french_zip
from test_shiller import workbook


PARAMETERS = {"initial_capital": 100.0, "transaction_cost_rate": .001,
              "annual_borrow_rate": .01, "include_dividends": True}


def linear_features():
    months = pd.period_range("1927-01", "1989-12", freq="M")
    return pd.DataFrame({"asset": INSTRUMENT, "target_period": months.astype(str),
                         "decision_period": (months - 1).astype(str),
                         "price_source_period": (months - 1).astype(str),
                         "context_source_period": (months - 2).astype(str),
                         **{name: np.arange(len(months), dtype=float) for name in FEATURE_COLUMNS}})


def test_causal_winsorization_warmup_ties_and_date_alignment():
    features = linear_features()
    transformed, report = transform_features(features)
    # Para los 36 valores anteriores 0..35: límites .35 y 34.65; media 17.5.
    expected = (34.65 - 17.5) / stdev([.35, *range(1, 35), 34.65])
    assert transformed.loc[36, "z_price_return_1m"] == pytest.approx(expected)
    assert not transformed.loc[:35, "screening_ready"].any()
    assert transformed.loc[36:, "screening_ready"].all() and len(report["excluded_targets"]) == 36
    changed = features.copy()
    changed.loc[100:, FEATURE_COLUMNS] = 1e6
    after, _ = transform_features(changed)
    pd.testing.assert_frame_equal(transformed.iloc[:100], after.iloc[:100])
    # Cambiar el valor actual no cambia sus límites: ambos extremos altos quedan recortados igual.
    changed.loc[36, FEATURE_COLUMNS] = 1e6
    after, _ = transform_features(changed)
    assert after.loc[36, "z_price_return_1m"] == pytest.approx(expected)
    missing = features.copy(); missing.loc[:6, "industry_breadth_12m"] = np.nan
    actual, _ = transform_features(missing)
    assert actual.loc[43, "screening_ready"] and not actual.loc[:42, "screening_ready"].any()
    updated, report = transform_features(missing, min_history=REGIME_MIN_HISTORY)
    assert report["min_history"] == 120 and len(report["excluded_targets"]) == 127
    assert not updated.loc[:126, "screening_ready"].any() and updated.loc[127:, "screening_ready"].all()
    pd.testing.assert_frame_equal(actual.loc[127:], updated.loc[127:], check_exact=True)
    tied = features.copy(); tied.loc[:36, "credit_spread_pp"] = 7.0
    actual, _ = transform_features(tied)
    assert pd.isna(actual.loc[36, "z_credit_spread_pp"])
    assert actual.loc[36, "tercile_credit_spread_pp"] == 2  # No separar empates.
    assert "constant_history" in actual.loc[36, "exclusion_reason"]
    missing.loc[100, "industry_breadth_12m"] = np.nan
    with pytest.raises(ValueError, match="huecos"):
        transform_features(missing)
    bad = features.copy(); bad.loc[0, "context_source_period"] = "1926-12"
    with pytest.raises(ValueError, match="alineadas"):
        transform_features(bad)


def test_known_hac_and_joint_circular_shadows():
    # Referencia calculada con aritmética racional y el sandwich matricial completo 2x2.
    # Var(b) exacta: 121354813 / 70251148968, sin factor n/(n-2).
    fit = hac_regression(range(12), [1, 2, 1, 4, 3, 6, 4, 8, 7, 9, 8, 12])
    assert fit["intercept"] == pytest.approx(17/39)
    assert fit["slope"] == pytest.approx(259/286)
    assert fit["standard_error"] == pytest.approx(.04156251189049109)
    assert fit["t_hac"] == pytest.approx(21.7887313447384)
    assert fit["p_value"] == pytest.approx(2.9675843783242883e-105, rel=1e-9, abs=0)
    assert not hac_regression(np.ones(12), np.arange(12))["estimable"]
    assert not hac_regression(np.arange(12), np.arange(12))["estimable"]
    with pytest.raises(ValueError, match="finitas"):
        hac_regression([np.nan], [0.0])
    months = pd.period_range("1927-01", periods=100, freq="M").astype(str)
    i = np.arange(100)
    pieces = []
    for rule, y in (("momentum", np.sin(i/6) + np.cos(i/17)),
                    ("reversal", np.cos(i/7) - np.sin(i/12))):
        pieces.append(pd.DataFrame({"strategy": rule, "target_period": months,
            "screening_ready": True, "anomaly_return": y, "has_signal": True,
            **{f"z_{f}": np.sin(i/(j+3)) + .01*i for j, f in enumerate(FEATURE_COLUMNS)},
            **{f"tercile_{f}": 1 + i % 3 for f in FEATURE_COLUMNS}}))
    monthly = pd.concat(pieces, ignore_index=True)
    tests, shadows, report = screen_relationships(monthly)
    assert len(tests) == 32 and shadows.shift_months.tolist() == list(range(36, 65))
    assert set(tests.feature) == set(REGIME_FEATURE_COLUMNS)
    assert set(tests.response) == {"return", "magnitude"}
    assert shadows.circular_distance_months.min() == 36
    assert shadows.estimable_tests.eq(32).all()
    assert report["shadow_threshold_95"] == np.quantile(shadows.max_abs_t_hac, .95, method="higher")
    expected_max = max(abs(hac_regression(np.roll(part[f"z_{f}"].to_numpy(), 36), response)["t_hac"])
                       for part in pieces for response in (part.anomaly_return, part.anomaly_return.abs())
                       for f in REGIME_FEATURE_COLUMNS)
    assert shadows.max_abs_t_hac.iloc[0] == pytest.approx(expected_max)
    magnitude = tests.loc[tests.strategy.eq("momentum") & tests.response.eq("magnitude")
                          & tests.feature.eq("price_volatility_12m")].iloc[0]
    assert magnitude.slope == pytest.approx(hac_regression(
        pieces[0].z_price_volatility_12m, pieces[0].anomaly_return.abs())["slope"])
    terciles, stability = describe_regimes(monthly)
    assert len(terciles) == 48 and len(stability) == 128
    assert terciles.groupby(["strategy", "feature"]).months.sum().eq(100).all()
    first_group = pieces[0].loc[i % 3 == 0, "anomaly_return"]
    assert terciles.worst_month_excess_return.iloc[0] == first_group.min()
    assert terciles.mean_absolute_excess_return.iloc[0] == pytest.approx(first_group.abs().mean())
    # Un retorno constante no fabrica significación ni una referencia nula igual a cero.
    monthly["anomaly_return"] = 0.0
    tests, shadows, report = screen_relationships(monthly)
    assert tests.p_bh.eq(1).all() and not tests.passes_bh.any()
    assert tests.exceeds_shadows.isna().all() and not report["shadow_comparison_available"]
    assert shadows.max_abs_t_hac.isna().all()


def test_bh_known_values_strict_boundary_and_independent_checks(monkeypatch):
    # Referencias por rangos calculadas a mano, en orden original y con empates.
    assert bh_adjust([.04, .002, .03, .01, .2, *([1.] * 15)]) == pytest.approx(
        [.2, .04, .2, .1, .8, *([1.] * 15)])
    assert bh_adjust([.05, .01, .01, 0, 1]) == pytest.approx([.0625, 1/60, 1/60, 0, 1])
    for invalid in ([], [np.nan], [-.01], [1.01], [[.01]]):
        with pytest.raises(ValueError, match="BH"):
            bh_adjust(invalid)

    # Tres asociaciones pasan BH, pero solo una cumple la hipótesis direccional.
    negative = REGIME_FEATURE_COLUMNS.index("market_return_24m")
    exploratory = REGIME_FEATURE_COLUMNS.index("price_volatility_12m")
    accepted = len(REGIME_FEATURE_COLUMNS) + exploratory
    boundary = REGIME_FEATURE_COLUMNS.index("distance_ma_12m")
    p_values = np.ones(32)
    p_values[[negative, exploratory, accepted, boundary]] = [.001, .002, .003, .0125]
    values = cycle(enumerate(p_values))
    def known_fit(x, y, *, month_ordinals=None):
        index, p = next(values)
        slope = -1. if index == negative else 1.
        return {"months": len(x), "intercept": 0., "slope": slope,
                "standard_error": 1., "t_hac": slope,
                "p_value": p, "estimable": True, "reason": "ok"}
    monkeypatch.setattr("tfm.screening.hac_regression", known_fit)
    months = pd.period_range("1927-01", periods=100, freq="M").astype(str)
    monthly = pd.concat([pd.DataFrame({"strategy": rule, "target_period": months,
        "screening_ready": True, "anomaly_return": np.arange(100, dtype=float),
        **{f"z_{feature}": np.arange(100, dtype=float) for feature in FEATURE_COLUMNS}})
        for rule in ("momentum", "reversal")], ignore_index=True)
    tests, _, _ = screen_relationships(monthly)
    assert tests.passes_bh.sum() == 3
    assert tests.passes_directional_screen.sum() == 1
    assert tests.loc[accepted, "passes_directional_screen"] and not tests.loc[accepted, "exceeds_shadows"]
    assert tests.loc[negative, "direction_status"] == "does_not_support_expected_sign"
    assert tests.loc[exploratory, "direction_status"] == "exploratory"
    assert tests.loc[boundary, "p_bh"] == .10 and not tests.loc[boundary, "passes_bh"]
    assert tests.loc[boundary, "evidence_status"] == "no_bh_evidence"


def test_hac_uses_calendar_lags_across_removed_months():
    x = np.arange(12, dtype=float)
    y = np.array([1, 2, 1, 4, 3, 6, 4, 8, 7, 9, 8, 12], dtype=float)
    months = np.r_[0:6, 24:30]
    fit = hac_regression(x, y, month_ordinals=months)
    intercept, slope = np.linalg.lstsq(np.column_stack((np.ones_like(x), x)), y, rcond=None)[0]
    scores = (x - x.mean()) * (y - intercept - slope * x)
    distance = np.abs(months[:, None] - months[None, :])
    weights = np.maximum(1 - distance / 7, 0)
    variance = (scores @ weights @ scores) / (np.sum((x - x.mean()) ** 2) ** 2)
    assert fit["slope"] == pytest.approx(slope)
    assert fit["standard_error"] == pytest.approx(np.sqrt(variance))
    assert fit["standard_error"] != pytest.approx(hac_regression(x, y)["standard_error"])


def test_partial_shadow_does_not_define_a_family_maximum():
    rng = np.random.default_rng(172)
    count = 100
    x = rng.normal(size=(count, len(REGIME_FEATURE_COLUMNS)))
    months = pd.period_range("1927-01", periods=count, freq="M").astype(str)
    pieces = []
    # En la sombra 36, una regresión tiene ajuste perfecto y error HAC nulo.
    # Las otras 31 son estimables: no deben convertirse en una familia completa.
    for rule, y in (("momentum", np.roll(x[:, 0], 36)),
                    ("reversal", rng.normal(size=count))):
        pieces.append(pd.DataFrame({
            "strategy": rule, "target_period": months, "screening_ready": True,
            "anomaly_return": y,
            **{f"z_{feature}": x[:, j] for j, feature in enumerate(REGIME_FEATURE_COLUMNS)},
        }))
    tests, shadows, report = screen_relationships(pd.concat(pieces, ignore_index=True))
    partial = shadows.loc[shadows.shift_months.eq(36)].iloc[0]
    assert tests.estimable.all() and len(tests) == 32
    assert partial.estimable_tests == 31
    assert pd.isna(partial.max_abs_t_hac)
    assert len(shadows) == 29  # No retirar el desplazamiento incompleto.
    assert report["shadow_unavailable_count"] == 1
    assert report["shadow_threshold_95"] is None
    assert not report["shadow_comparison_available"]
    assert tests.shadow_threshold_95.isna().all() and tests.exceeds_shadows.isna().all()
    assert tests.p_bh.tolist() == pytest.approx(bh_adjust(tests.p_value.to_numpy()))


def test_notebook_continuous_response_persistence_and_invalidations(tmp_path, monkeypatch):
    pytest.importorskip("IPython")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    pyplot = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(pyplot, "show", lambda: pyplot.close("all"))
    prices, industries, baa, aaa = feature_inputs()
    rng = np.random.default_rng(92)
    prices["price_monthly_mean"] = 100*np.exp(np.cumsum(rng.normal(.003, .03, len(prices))))
    for name in industries.columns[1:]:
        industries[name] = rng.normal(.003, .04, len(industries))
    baa["yield_percent"] += .2*np.sin(np.arange(len(baa))/11)
    aaa["yield_percent"] += .1*np.cos(np.arange(len(aaa))/13)
    sheet = workbook(monkeypatch)
    original_cell = sheet.cell
    values = prices.set_index("period").price_monthly_mean
    def cell(row, col):
        value = original_cell(row, col)
        if col == 1:
            value.value = float(values.loc[sheet.months[row - 8]])
        return value
    monkeypatch.setattr(sheet, "cell", cell)
    original = tmp_path / "original.xls"; original.write_bytes(XLS_SIGNATURE + b"synthetic")
    french = tmp_path / "original.zip"
    french.write_bytes(french_zip([f"{m.replace('-', '')},unused,unused,unused,0.20"
                       for m in pd.period_range("1927-01", "1989-12", freq="M").astype(str)]))
    prepare_shiller_data(tmp_path, file=original); calculate_signals(tmp_path)
    prepare_french_data(tmp_path, file=french); prepare_return_components(tmp_path)
    features = build_monthly_features(prices, industries, baa, aaa)
    save_result(tmp_path, "monthly_features", features, {"feature_columns": FEATURE_COLUMNS})
    components, _ = read_result(tmp_path, "monthly_return_components")
    signals, _ = read_result(tmp_path, "shiller_signals")
    labels = build_monthly_labels(components, signals, PARAMETERS).merge(features, on=["asset", "target_period", "decision_period"])
    labels["training_ready"] = labels.features_ready & labels.has_signal
    save_result(tmp_path, "labelled_signals", labels, {"feature_columns": FEATURE_COLUMNS, "parameters": PARAMETERS})
    save_result(tmp_path, PREVIOUS_RESULT_NAMES[1], pd.DataFrame({"reference": [36]}), {"min_history": 36})
    previous = tmp_path / "data/processed" / f"{PREVIOUS_RESULT_NAMES[1]}.parquet"
    previous_bytes = previous.read_bytes()
    monkeypatch.setattr("tfm.data.project_root", lambda: tmp_path)
    monkeypatch.setattr("tfm.sources.shiller.urlopen", lambda *a, **k: pytest.fail("No descargar"))
    monkeypatch.setattr("tfm.sources.french.urlopen", lambda *a, **k: pytest.fail("No descargar"))
    notebook = json.loads((Path(__file__).parents[1] / "notebooks/04_analisis_exploratorio.ipynb").read_text())
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and not cell["outputs"]
            exec(compile("".join(cell["source"]), "04_analisis_exploratorio.ipynb", "exec"), namespace)
    monthly = pd.read_parquet(tmp_path / "data/processed" / f"{RESULT_NAMES[0]}.parquet")
    assert previous.read_bytes() == previous_bytes
    expected = simulate_baselines(components, signals, PARAMETERS)
    for rule in ("momentum", "reversal"):
        actual = monthly.loc[monthly.strategy.eq(rule)]
        source = expected.loc[expected.strategy.eq(rule)]
        assert actual.anomaly_return.tolist() == pytest.approx((source.net_return - source.rf_return).tolist())
    assert len(monthly) == 1512 and monthly.groupby("strategy").screening_ready.sum().eq(629).all()
    assert namespace["informe"]["first_target"] == "1937-08"
    assert namespace["informe"]["last_target"] == "1989-12"
    assert len(namespace["contrastes"]) == 32 and len(namespace["sombras"]) == 558
    paths = [tmp_path / "data/processed" / f"{name}.{ext}" for name in RESULT_NAMES for ext in ("parquet", "json")]
    for name in RESULT_NAMES:
        path = tmp_path / "data/processed" / f"{name}.parquet"
        info = json.loads(path.with_suffix(".json").read_text())
        assert len(pd.read_parquet(path)) == info["rows"]
        assert info["family_size"] == 32 and info["scope"] == "descriptive_development_screening_only"
        assert info["min_history"] == 120 and info["regime_feature_columns"] == list(REGIME_FEATURE_COLUMNS)
        assert info["multiple_testing"]["primary"] == {
            "method": "BH", "adjusted_p_threshold": .10, "comparison": "<"}
        assert "secondary" not in info["multiple_testing"]
    persisted = pd.read_parquet(tmp_path / "data/processed" / f"{RESULT_NAMES[1]}.parquet")
    assert {"p_bh", "passes_bh", "response", "passes_directional_screen", "direction_status", "exceeds_shadows"} <= set(persisted)
    assert not {"p_holm", "passes_holm"} & set(persisted)
    before = {p: p.read_bytes() for p in paths}
    for regenerate in (calculate_signals, prepare_return_components, prepare_french_data, prepare_shiller_data):
        for p, content in before.items():p.write_bytes(content)
        regenerate(tmp_path)
        assert not any(p.exists() for p in paths)
        assert not previous.exists()
    for name, table, report in (("monthly_features", features, {"feature_columns": FEATURE_COLUMNS}),
                               ("labelled_signals", labels, {"feature_columns": FEATURE_COLUMNS, "parameters": PARAMETERS})):
        for p, content in before.items():p.write_bytes(content)
        save_result(tmp_path, name, table, report)
        assert not any(p.exists() for p in paths)
