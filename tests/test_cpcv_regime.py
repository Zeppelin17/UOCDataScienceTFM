"""Emparejamiento CPCV, resumen común y secciones independientes del notebook 05."""

import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("sklearn")

from tfm.cpcv_regime import (CANDIDATE_COLUMNS, RESULT_NAMES, evaluate_cpcv_candidate,
                              run_cpcv_regime, _common_period_metrics)
from tfm.data import read_result, save_result
from tfm.economic_validation import read_candidate_attempts
from tfm.features import FEATURE_COLUMNS
from tfm.regime_reference import REFERENCE_VARIANT, RESULT_NAMES as REFERENCE_RESULTS, run_regime_reference
from tfm.screening import REGIME_MIN_HISTORY
from tfm.validation import (REGIME_CPCV_START, REGIME_RESULT_NAMES, build_temporal_splits,
                            prepare_validation_samples, summarize_validation)
from tfm.walk_forward import INTERACTION_COLUMN, build_interaction_feature
from test_logistic import PARAMETERS, fixture_samples


def test_updated_reference_notebook_keeps_one_attempt_and_guarded_inputs(tmp_path, monkeypatch):
    pytest.importorskip("IPython")
    features, labels, _ = fixture_samples()
    samples, preparation = prepare_validation_samples(features, labels, min_history=REGIME_MIN_HISTORY)
    splits, calendar = build_temporal_splits(calendar_start=REGIME_CPCV_START)
    coverage = summarize_validation(splits, samples, calendar_start=REGIME_CPCV_START)
    report = {**calendar, **preparation}
    save_result(tmp_path, "monthly_features", features, {"feature_columns": FEATURE_COLUMNS})
    save_result(tmp_path, "labelled_signals", labels, {"feature_columns": FEATURE_COLUMNS, "parameters": PARAMETERS})
    save_result(tmp_path, REGIME_RESULT_NAMES[0], splits, report)
    save_result(tmp_path, REGIME_RESULT_NAMES[1], coverage, report)
    processed = tmp_path / "data/processed"
    previous = processed / "walk_forward_metrics.parquet"
    previous.write_bytes(b"previous experiment, independent of the 120-month reference")

    monkeypatch.setattr("tfm.data.project_root", lambda: tmp_path)
    monkeypatch.setattr("IPython.display.display", lambda *_: None)
    path = Path(__file__).parents[1] / "notebooks/05_modelado_y_validacion_temporal.ipynb"
    cells = json.loads(path.read_text())["cells"]
    setup, = [cell for cell in cells if cell["id"] == "05-inicio"]
    reference, = [cell for cell in cells if cell["id"] == "reference-120-01"]
    namespace = {}
    for cell in (setup, reference):
        assert cell["execution_count"] is None and not cell["outputs"]
        exec(compile("".join(cell["source"]), path.name, "exec"), namespace)
    tables = namespace["tablas_120"]
    attempt = namespace["informe_120"]
    assert attempt["experiment_status"] == "completed" and attempt["min_history"] == 120
    assert previous.read_bytes() == b"previous experiment, independent of the 120-month reference"

    for name in REFERENCE_RESULTS:
        table, info = read_result(tmp_path, name)
        pd.testing.assert_frame_equal(table, tables[name], check_exact=True)
        assert info["attempt"] == attempt["attempt"] and info["variant"] == REFERENCE_VARIANT
    walk = tables["walk_forward_120_predictions"]
    monthly = tables["cpcv_120_monthly"]
    assert walk.target_period.between("1950-01", "1989-12").all()
    assert monthly.target_period.between(REGIME_CPCV_START, "1989-12").all()
    assert monthly.validation_appearances.eq(5).all() and monthly.available_model.eq(5).all()
    keys = ["strategy", "target_period", "label"]
    common = monthly.loc[monthly.target_period.ge("1950-01"), keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(walk[keys].sort_values(keys).reset_index(drop=True), common, check_exact=True)
    events = [json.loads(line) for line in (tmp_path / attempt["trial_log"]).read_text().splitlines()]
    assert [event["status"] for event in events] == ["started", "completed"]
    assert set(events[-1]["metrics"]) == {"walk_forward", "CPCV"}
    inventory = read_candidate_attempts(tmp_path)
    assert len(inventory) == 2 and inventory.variant.eq(REFERENCE_VARIANT).all()

    wrong = coverage.copy()
    wrong.loc[0, "train_examples"] += 1
    save_result(tmp_path, REGIME_RESULT_NAMES[1], wrong, report)
    with pytest.raises(ValueError, match="resumen CPCV"):
        run_regime_reference(tmp_path)
    assert not any((processed / f"{name}.parquet").exists() for name in REFERENCE_RESULTS)
    assert previous.exists()


def test_cpcv_fit_does_not_use_held_labels_and_common_period_keeps_months():
    features, _, samples = fixture_samples()
    interaction = build_interaction_feature(features)
    samples = samples.merge(interaction[["target_period", INTERACTION_COLUMN]], on="target_period", validate="many_to_one")
    splits, _ = build_temporal_splits()
    original, _ = evaluate_cpcv_candidate(samples, splits, "M3")
    changed = samples.copy()
    held = splits.loc[splits.split_id.eq(1) & splits.role.eq("validation"), "target_period"]
    mask = changed.target_period.isin(held) & changed.sample_usable
    changed.loc[mask, "label"] = 1-changed.loc[mask, "label"]
    repeated, _ = evaluate_cpcv_candidate(changed, splits, "M3")
    pd.testing.assert_frame_equal(original["coefficients"].loc[lambda t: t.split_id.eq(1)],
                                  repeated["coefficients"].loc[lambda t: t.split_id.eq(1)], check_exact=True)
    pd.testing.assert_frame_equal(original["predictions"].loc[lambda t: t.split_id.eq(1)].drop(columns="label"),
                                  repeated["predictions"].loc[lambda t: t.split_id.eq(1)].drop(columns="label"), check_exact=True)
    monthly = original["monthly"]
    assert monthly.validation_appearances.eq(5).all() and monthly.available_model.eq(5).all()
    assert len(monthly) == int(samples.sample_usable.sum())
    common = original["metrics"].loc[lambda t: t.aggregation.eq("common_period") & t.model.eq("M3")]
    for row in common.itertuples(index=False):
        assert row.examples == int((samples.strategy.eq(row.strategy) & samples.sample_usable & samples.target_period.ge("1950-01")).sum())
    empty = monthly.iloc[:0].rename(columns={"probability_model": "probability_logistic"})
    scores = _common_period_metrics(empty)
    assert len(scores) == 4 and scores.examples.eq(0).all() and scores.status.eq("empty_validation").all()
    assert scores[["auc", "log_loss"]].isna().all().all()


def test_cpcv_notebook_section_without_walk_forward_inputs_and_dependencies(tmp_path, monkeypatch):
    pytest.importorskip("IPython")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda: None)
    features, labels, samples = fixture_samples()
    splits, _ = build_temporal_splits()
    coverage = summarize_validation(splits, samples)
    save_result(tmp_path, "monthly_features", features, {"feature_columns": FEATURE_COLUMNS})
    save_result(tmp_path, "labelled_signals", labels, {"feature_columns": FEATURE_COLUMNS, "parameters": PARAMETERS})
    save_result(tmp_path, "validation_splits", splits, {})
    save_result(tmp_path, "validation_summary", coverage, {})
    processed = tmp_path/"data/processed"
    previous = processed/"walk_forward_metrics.parquet"
    previous.write_bytes(b"not an input of the CPCV branch")
    monkeypatch.setattr("tfm.data.project_root", lambda: tmp_path)
    namespace = {}
    path = Path(__file__).parents[1] / "notebooks/05_modelado_y_validacion_temporal.ipynb"
    notebook = json.loads(path.read_text())
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code" and "cpcv" in c.get("metadata", {}).get("tags", [])]
    assert code_cells
    for cell in code_cells:
        assert cell["execution_count"] is None and not cell["outputs"]
        exec(compile("".join(cell["source"]), path.name, "exec"), namespace)
    plt.close("all")
    assert previous.read_bytes() == b"not an input of the CPCV branch"
    assert not (processed/"logistic_predictions.parquet").exists()
    report = namespace["informe_cpcv"]
    assert report["experiment_status"] == "completed" and report["candidate_configurations_added_per_rule"] == 0
    expected = (int(samples.sample_usable.sum())*5*6, int(samples.sample_usable.sum())*6, 238, 930, 204)
    for name, length in zip(RESULT_NAMES, expected):
        table, info = read_result(tmp_path, name)
        assert len(table) == length and info["attempt"] == report["attempt"]
    metrics = namespace["metricas_cpcv"]
    assert set(metrics.model) == {"M0", *CANDIDATE_COLUMNS}
    assert len(metrics.loc[metrics.model.eq("M0")]) == 34
    for model, columns in CANDIDATE_COLUMNS.items():
        coefficients = namespace["tablas_cpcv"]["cpcv_regime_coefficients"].loc[lambda t: t.candidate_model.eq(model)]
        assert set(coefficients.term) == {"intercept", *columns}
    assert all(row["expected_partitions"] == 15 and row["majority_required"] == 8 for row in report["stability"])
    log = tmp_path/report["trial_log"]
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["status"] for e in events] == ["started", "completed"]*6
    assert all(e["validation_scheme"] == "CPCV" and e["candidate_configurations_added_per_rule"] == 0 for e in events)
    files = {processed/f"{name}.{ext}": (processed/f"{name}.{ext}").read_bytes()
             for name in RESULT_NAMES for ext in ("parquet", "json")}
    def failed(*args, **kwargs):raise RuntimeError("Fallo CPCV simulado")
    monkeypatch.setattr("tfm.cpcv_regime.evaluate_cpcv_candidate", failed)
    with pytest.raises(RuntimeError, match="Fallo CPCV"):
        run_cpcv_regime(tmp_path)
    assert [json.loads(line)["status"] for line in log.read_text().splitlines()][-2:] == ["started", "failed"]
    assert all(p.read_bytes() == data for p, data in files.items())
    history = log.read_bytes()
    for name in ("screening_tests", "logistic_metrics", "walk_forward_metrics",
                 "walk_forward_interaction_metrics", "walk_forward_ablation_metrics"):
        save_result(tmp_path, name, pd.DataFrame({"fixture": [1]}), {})
        assert all(p.read_bytes() == data for p, data in files.items())
    for name, table, info in (("validation_splits", splits, {}), ("validation_summary", coverage, {}),
        ("labelled_signals", labels, {"feature_columns": FEATURE_COLUMNS, "parameters": PARAMETERS}),
        ("monthly_features", features, {"feature_columns": FEATURE_COLUMNS})):
        for path, data in files.items():path.write_bytes(data)
        save_result(tmp_path, name, table, info)
        assert not any(p.exists() for p in files) and log.read_bytes() == history
