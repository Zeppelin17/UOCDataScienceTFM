"""Recorrido de los notebooks de preparación y simulación sin red."""

import json
from math import sin
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from tfm.data import (calculate_signals, prepare_french_data, prepare_return_components,
                      prepare_shiller_data, read_result)
from tfm.sources.shiller import XLS_SIGNATURE
from test_diagnostics import fred_csv, industries_zip
from test_return_components import french_zip
from test_shiller import workbook


NOTEBOOKS = Path(__file__).parents[1] / "notebooks"


def run_notebook(name, *, diagnostic=False):
    notebook = json.loads((NOTEBOOKS / name).read_text())
    namespace = {}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if diagnostic and source == "ejecutar_diagnostico = False":
            source = "ejecutar_diagnostico = True"
        exec(compile(source, f"{name}, celda {index + 1}", "exec"), namespace)


def test_notebooks_without_configuration_and_upstream_invalidations(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    pyplot = pytest.importorskip("matplotlib.pyplot")
    ipython_display = pytest.importorskip("IPython.display")
    monkeypatch.setattr(ipython_display, "display", lambda *a, **k: None)
    monkeypatch.setattr(pyplot, "show", lambda: pyplot.close("all"))
    sheet = workbook(monkeypatch)
    original_cell = sheet.cell

    def varying_price_cell(row, column):
        cell = original_cell(row, column)
        if column == 1:
            cell.value = 100 + 0.14 * row + 7 * sin(row / 10)
        return cell

    monkeypatch.setattr(sheet, "cell", varying_price_cell)
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    (raw / "shiller.xls").write_bytes(XLS_SIGNATURE + b"synthetic")
    (raw / "french_factors.zip").write_bytes(french_zip([
        f"{m.replace('-', '')},unused,unused,unused,0.20"
        for m in pd.period_range("1927-01", "1989-12", freq="M").astype(str)
    ]))
    monkeypatch.setattr("tfm.data.project_root", lambda: tmp_path)
    monkeypatch.setattr("tfm.sources.shiller.urlopen", lambda *a, **k: pytest.fail("No debe descargar"))
    monkeypatch.setattr("tfm.sources.french.urlopen", lambda *a, **k: pytest.fail("No debe descargar"))
    monkeypatch.setattr("tfm.diagnostics.urlopen", lambda *a, **k: pytest.fail("No debe descargar"))
    monkeypatch.setattr("tfm.diagnostics.fetch_prices", lambda *a, **k: pytest.fail("No debe descargar"))
    run_notebook("01_datos_y_fuentes.ipynb")
    assert not (tmp_path / "outputs/diagnosis").exists()
    run_notebook("02_estrategias_de_referencia.ipynb")
    products = {"baseline_simulations": 2268, "baseline_sensitivity": 21,
                "bear_filter_simulations": 3780, "simple_comparisons": 6048}
    for name, count in products.items():
        table, report = read_result(tmp_path, name)
        assert len(table) == count and report["last_period"] == "1989-12"
        assert report["parameters"]["transaction_cost_rate"] == 0.001
    basic, _ = read_result(tmp_path, "baseline_simulations")
    joint, _ = read_result(tmp_path, "simple_comparisons")
    assert_frame_equal(basic, joint.loc[joint.strategy.isin(basic.strategy.unique()), basic.columns].reset_index(drop=True), check_dtype=False)
    assert not (tmp_path / "configs").exists()
    paths = [tmp_path / "data/processed" / f"{name}.{suffix}"
             for name in products for suffix in ("parquet", "json")]
    saved = {path: path.read_bytes() for path in paths}
    for regenerate in (calculate_signals, prepare_return_components, prepare_french_data, prepare_shiller_data):
        for path, content in saved.items():
            path.write_bytes(content)
        regenerate(tmp_path)
        assert all(not path.exists() for path in paths)

    diagnosis = raw / "diagnosis"
    diagnosis.mkdir()
    (diagnosis / "12_industries.zip").write_bytes(industries_zip())
    for name in ("BAA", "AAA"):
        (diagnosis / f"{name.lower()}.csv").write_bytes(fred_csv(name))
    dates = pd.bdate_range("1928-01-01", "1989-12-31")
    closes = pd.Series([100 + 0.01 * day + sin(day / 53) for day in range(len(dates))], index=dates, name="Close")
    closes.to_frame().to_parquet(diagnosis / "gspc_daily_1920_1989.parquet")
    run_notebook("01_datos_y_fuentes.ipynb", diagnostic=True)
    coverage = pd.read_parquet(tmp_path / "outputs/diagnosis/coverage.parquet")
    assert coverage.last_analyzed_month.eq("1989-12").all()
