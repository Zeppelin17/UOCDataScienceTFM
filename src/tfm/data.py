"""Preparación y lectura de tablas locales para los notebooks del estudio."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path

import pandas as pd

from tfm.preparation.shiller import COLUMNS, normalize_shiller, preparation_window
from tfm.preparation.french import normalize_french_rf, validate_rf
from tfm.signals.shiller import WARNINGS, build_price_signals
from tfm.sources.shiller import INSTRUMENT, SOURCE_URL as SHILLER_URL, fetch_shiller
from tfm.sources.french import SOURCE_URL as FRENCH_URL, fetch_french
from tfm.returns import COLUMNS as RETURN_COLUMNS, FORMULAS, WARNINGS as RETURN_WARNINGS, build_return_components
from tfm.simulation import STRATEGIES, validate_parameters
from tfm.sensitivity import sensitivity_scenarios
from tfm.comparators import BEAR_STRATEGIES
from tfm.volatility import SIMPLE_STRATEGIES
from tfm.features import FEATURE_COLUMNS
from tfm.screening import (PREVIOUS_RESULT_NAMES as PREVIOUS_SCREENING_RESULTS, REGIME_MIN_HISTORY,
                           RESULT_NAMES as SCREENING_RESULTS)
from tfm.validation import (REGIME_CPCV_START, REGIME_RESULT_NAMES as REGIME_VALIDATION_RESULTS,
                            RESULT_NAMES as VALIDATION_RESULTS, build_temporal_splits)
from tfm.logistic import RESULT_NAMES as LOGISTIC_RESULTS
from tfm.model_shadows import RESULT_NAMES as MODEL_SHADOW_RESULTS
from tfm.clustered_mda import RESULT_NAMES as MDA_RESULTS
from tfm.walk_forward import (RESULT_NAMES as WALK_FORWARD_RESULTS,
                              REGIME_RESULTS as WALK_FORWARD_REGIME_RESULTS,
                              INTERACTION_RESULTS as WALK_FORWARD_INTERACTION_RESULTS, build_walk_forward_splits)

from tfm.walk_forward_ablation import RESULT_NAMES as WALK_FORWARD_ABLATION_RESULTS
from tfm.cpcv_regime import RESULT_NAMES as CPCV_REGIME_RESULTS
from tfm.regime_compounds import RESULT_NAMES as REGIME_COMPOUND_RESULTS
from tfm.regime_m2 import RESULT_NAMES as REGIME_M2_RESULTS
from tfm.regime_reference import RESULT_NAMES as REGIME_REFERENCE_RESULTS
from tfm.momentum_shadows import (REFERENCE_RESULTS as REFERENCE_SHADOW_RESULTS,
                                  RESULT_NAMES as MOMENTUM_SHADOW_RESULTS)
from tfm.economics import REFERENCE_ECONOMIC_RESULTS, RESULT_NAMES as ECONOMIC_RESULTS
from tfm.forest import RESULT_NAMES as FOREST_RESULTS
from tfm.forest_economics import RESULT_NAMES as FOREST_ECONOMIC_RESULTS
from tfm.boosting import RESULT_NAMES as BOOSTING_RESULTS
from tfm.ebm import RESULT_NAMES as EBM_RESULTS
from tfm.m1_families import (ECONOMIC_RESULTS as M1_FAMILY_ACCOUNTS, RESULT_NAMES as M1_FAMILY_RESULTS)
from tfm.selection_returns import (RESULT_NAME as SELECTION_RETURNS, UPDATED_RETURNS,
                                   validate_audited_returns, validate_selection_returns)
from tfm.overfitting import RESULT_NAMES as OVERFITTING_RESULTS
from tfm.overfitting_update import UPDATED_RESULTS as AUDITED_OVERFITTING_RESULTS

# Ventana fijada por el diseño del TFM; la evaluación posterior sigue deshabilitada.
START, END = "1927-01", "1989-12"


def project_root() -> Path:
    """Localizar el proyecto al ejecutar desde su raíz o desde notebooks/."""
    here = Path.cwd().resolve()
    for candidate in (here, here.parent):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src/tfm").is_dir():
            return candidate
    raise ValueError("Abre el notebook desde la raíz del proyecto o desde notebooks/.")



def _simulation_paths(processed: Path) -> tuple[Path, Path]:
    return processed / "baseline_simulations.parquet", processed / "baseline_simulations.json"


def _sensitivity_paths(processed: Path) -> tuple[Path, Path]:
    return processed / "baseline_sensitivity.parquet", processed / "baseline_sensitivity.json"


def _bear_paths(processed: Path) -> tuple[Path, Path]:
    return processed / "bear_filter_simulations.parquet", processed / "bear_filter_simulations.json"


def _simple_paths(processed: Path) -> tuple[Path, Path]:
    return processed / "simple_comparisons.parquet", processed / "simple_comparisons.json"


def _screening_paths(processed: Path) -> tuple[Path, ...]:
    return tuple(processed / f"{name}.{extension}" for name in (*PREVIOUS_SCREENING_RESULTS, *SCREENING_RESULTS)
                 for extension in ("parquet", "json"))


def _validation_paths(processed: Path) -> tuple[Path, ...]:
    return tuple(processed / f"{name}.{extension}" for name in (*VALIDATION_RESULTS, *REGIME_VALIDATION_RESULTS, *REGIME_REFERENCE_RESULTS, *REFERENCE_ECONOMIC_RESULTS, *REGIME_COMPOUND_RESULTS, *REGIME_M2_RESULTS, *LOGISTIC_RESULTS, *MODEL_SHADOW_RESULTS, *MDA_RESULTS, *WALK_FORWARD_RESULTS, *WALK_FORWARD_REGIME_RESULTS, *WALK_FORWARD_INTERACTION_RESULTS, *WALK_FORWARD_ABLATION_RESULTS, *CPCV_REGIME_RESULTS, *MOMENTUM_SHADOW_RESULTS, *REFERENCE_SHADOW_RESULTS, *ECONOMIC_RESULTS, *FOREST_RESULTS, *BOOSTING_RESULTS, *EBM_RESULTS, *FOREST_ECONOMIC_RESULTS, *M1_FAMILY_RESULTS, *M1_FAMILY_ACCOUNTS, SELECTION_RETURNS, *OVERFITTING_RESULTS, *AUDITED_OVERFITTING_RESULTS)
                 for extension in ("parquet", "json"))


def _logistic_paths(processed: Path) -> tuple[Path, ...]:
    return tuple(processed / f"{name}.{extension}" for name in (*LOGISTIC_RESULTS, *MODEL_SHADOW_RESULTS, *MDA_RESULTS, *CPCV_REGIME_RESULTS, *MOMENTUM_SHADOW_RESULTS)
                 for extension in ("parquet", "json"))


def _model_shadow_paths(processed: Path) -> tuple[Path, ...]:
    return tuple(processed / f"{name}.{extension}" for name in MODEL_SHADOW_RESULTS
                 for extension in ("parquet", "json"))


def _mda_paths(processed: Path) -> tuple[Path, ...]:
    return tuple(processed / f"{name}.{extension}" for name in MDA_RESULTS
                 for extension in ("parquet", "json"))


def _walk_forward_regime_paths(processed: Path) -> tuple[Path, ...]:
    return tuple(processed / f"{name}.{extension}" for name in (*WALK_FORWARD_REGIME_RESULTS, *WALK_FORWARD_INTERACTION_RESULTS, *WALK_FORWARD_ABLATION_RESULTS, *ECONOMIC_RESULTS, *FOREST_RESULTS, *BOOSTING_RESULTS, *EBM_RESULTS, *FOREST_ECONOMIC_RESULTS)
                 for extension in ("parquet", "json"))


def _walk_forward_interaction_paths(processed: Path) -> tuple[Path, ...]:
    return tuple(processed / f"{name}.{extension}" for name in (*WALK_FORWARD_INTERACTION_RESULTS, *ECONOMIC_RESULTS, *FOREST_RESULTS, *BOOSTING_RESULTS, *EBM_RESULTS, *FOREST_ECONOMIC_RESULTS)
                 for extension in ("parquet", "json"))


def _economic_paths(processed: Path) -> tuple[Path, ...]:
    return tuple(processed / f"{name}.{extension}" for name in (*ECONOMIC_RESULTS, *FOREST_ECONOMIC_RESULTS)
                 for extension in ("parquet", "json"))


def _walk_forward_ablation_paths(processed: Path) -> tuple[Path, ...]:
    return tuple(processed / f"{name}.{extension}" for name in WALK_FORWARD_ABLATION_RESULTS
                 for extension in ("parquet", "json"))


def _label_paths(processed: Path) -> tuple[Path, Path]:
    return processed / "labelled_signals.parquet", processed / "labelled_signals.json"


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _publish(table: pd.DataFrame, path: Path, summary: dict, *, dependents: tuple[Path, ...] = ()) -> dict:
    """Guardar tabla y resumen; restaurar las salidas anteriores ante un error.

    La copia anterior vive solo en memoria durante esta operación local.
    Los dependientes se retiran después de sustituir la tabla y su resumen.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    report_path = path.with_suffix(".json")
    temporary = path.with_suffix(".parquet.tmp")
    temporary_report = path.with_suffix(".json.tmp")
    previous = {}
    changed = []
    try:
        table.to_parquet(temporary, index=False)
        _json(temporary_report, summary)
        previous = {p: p.read_bytes() if p.exists() else None for p in (path, report_path, *dependents)}
        temporary.replace(path)
        changed.append(path)
        temporary_report.replace(report_path)
        changed.append(report_path)
        for dependent in dependents:
            dependent.unlink(missing_ok=True)
            changed.append(dependent)
    except (Exception, KeyboardInterrupt):
        for target in reversed(changed):
            if previous[target] is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(previous[target])
        raise
    finally:
        temporary.unlink(missing_ok=True)
        temporary_report.unlink(missing_ok=True)
    return {**summary, "path": str(path)}


def _original(raw: Path, file: str | Path | None) -> Path | None:
    if raw.exists():
        if file is not None and Path(file).expanduser().resolve() != raw:
            raise ValueError(f"Ya existe el original {raw}. Ejecuta sin indicar file para reutilizarlo; no se ha sustituido.")
        return raw
    return Path(file).expanduser().resolve() if file is not None else None


def _save_original(raw: Path, content: bytes | pd.DataFrame, provenance: dict) -> None:
    if raw.exists():
        return
    raw.parent.mkdir(parents=True, exist_ok=True)
    info = raw.with_name(f"{raw.stem}_fuente.json")
    # El modo exclusivo también protege el original si otra ejecución lo creó.
    handle = raw.open("xb")
    try:
        with handle:
            if isinstance(content, bytes):
                handle.write(content)
            else:
                content.to_parquet(handle, index=True)
            _json(info, {**provenance, "saved_at_utc": datetime.now(timezone.utc).isoformat()})
    except (Exception, KeyboardInterrupt):
        raw.unlink(missing_ok=True)
        info.unlink(missing_ok=True)
        raise


def prepare_shiller_data(root: Path, *, file: str | Path | None = None, history_start: str = "1924-12") -> dict:
    raw = root / "data/raw/shiller.xls"
    selected = _original(raw, file)
    content, acquisition = fetch_shiller(url=SHILLER_URL, file=selected)
    table, report = normalize_shiller(content, history_start=history_start)
    if report["status"] != "passed":
        errors = ", ".join(f"{key}: {value}" for key, value in report["error_counts"].items() if value)
        raise ValueError(f"No se han preparado los datos de Shiller ({errors}). Revisa el original; no se han rellenado valores.")
    _save_original(raw, content, {"source": "shiller", "url": SHILLER_URL,
                                  "acquisition": acquisition})
    processed = root / "data/processed"
    return _publish(table, processed / "shiller_monthly.parquet",
                    report,
                    dependents=(processed / "monthly_features.parquet", processed / "monthly_features.json",
                                processed / "shiller_signals.parquet", processed / "shiller_signals.json",
                                processed / "monthly_return_components.parquet", processed / "monthly_return_components.json",
                                *_simulation_paths(processed), *_sensitivity_paths(processed), *_bear_paths(processed), *_simple_paths(processed), *_label_paths(processed), *_screening_paths(processed), *_validation_paths(processed)))


def load_monthly(root: Path) -> pd.DataFrame:
    path = root / "data/processed/shiller_monthly.parquet"
    try:
        report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        table = pd.read_parquet(path)
    except FileNotFoundError as exc:
        raise ValueError("Faltan datos de Shiller preparados. Ejecuta primero el notebook 01.") from exc
    if not isinstance(report, dict):
        raise ValueError("El resumen de Shiller no es válido. Vuelve a preparar los datos.")
    history_start = report.get("interval", {}).get("history_start")
    preparation_window(history_start)
    months = pd.period_range(history_start, END, freq="M").astype(str).tolist()
    start = START
    if (report.get("status") != "passed" or table.columns.tolist() != COLUMNS
            or table.period.tolist() != months or report.get("rows") != len(table)
            or not table.asset.eq(INSTRUMENT).all() or not table.source.eq("shiller").all()
            or table.sample_role.tolist() != ["history" if month < start else "development" for month in months]):
        raise ValueError("La tabla de Shiller no tiene los meses o columnas esperados. Vuelve a preparar los datos.")
    for name in ("price_monthly_mean", "dividend_annualized"):
        values = table[name]
        if (not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
                or not values.map(math.isfinite).all()
                or (values.le(0).any() if name == "price_monthly_mean" else values.lt(0).any())):
            raise ValueError("La tabla contiene importes inválidos. Vuelve a preparar los datos de Shiller.")
    return table


def calculate_signals(root: Path) -> dict:
    signals = build_price_signals(load_monthly(root))
    start, end = START, END
    signals = signals.loc[signals.target_period.between(start, end)].reset_index(drop=True)
    if signals.target_period.tolist() != pd.period_range(start, end, freq="M").astype(str).tolist():
        raise ValueError("No se cubren todos los meses objetivo del desarrollo")
    common = signals.loc[signals.both_rules_available, "target_period"]
    if common.empty:
        raise ValueError("No hay meses con historia suficiente para las dos reglas")
    summary = {"rows": len(signals), "target_start": start, "target_end": end,
               "both_rules_available": len(common), "first_common_target": common.iloc[0],
               "missing_momentum_targets": signals.loc[signals.momentum_signal.isna(), "target_period"].tolist(),
               "missing_reversal_targets": signals.loc[signals.reversal_signal.isna(), "target_period"].tolist(),
               "warnings": WARNINGS}
    return _publish(signals, root / "data/processed/shiller_signals.parquet", summary,
                    dependents=(*_simulation_paths(root / "data/processed"),
                                *_sensitivity_paths(root / "data/processed"),
                                *_bear_paths(root / "data/processed"),
                                *_simple_paths(root / "data/processed"),
                                *_label_paths(root / "data/processed"),
                                *_screening_paths(root / "data/processed"),
                                *_validation_paths(root / "data/processed")))


def prepare_french_data(root: Path, *, file: str | Path | None = None) -> dict:
    raw = root / "data/raw/french_factors.zip"
    content, acquisition = fetch_french(url=FRENCH_URL, file=_original(raw, file))
    start, end = START, END
    table, report = normalize_french_rf(content, start=start, end=end)
    _save_original(raw, content, {"source": "kenneth_french", "url": FRENCH_URL,
                                  "acquisition": acquisition})
    processed = root / "data/processed"
    return _publish(table, processed / "french_rf_monthly.parquet",
                    report,
                    dependents=(processed / "monthly_return_components.parquet",
                                processed / "monthly_return_components.json", *_simulation_paths(processed), *_sensitivity_paths(processed), *_bear_paths(processed), *_simple_paths(processed), *_label_paths(processed), *_screening_paths(processed), *_validation_paths(processed)))


def load_french_rf(root: Path) -> tuple[pd.DataFrame, dict]:
    path = root / "data/processed/french_rf_monthly.parquet"
    try:
        report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        table = pd.read_parquet(path)
    except FileNotFoundError as exc:
        raise ValueError("Falta RF preparado. Ejecuta el notebook 01.") from exc
    if (not isinstance(report, dict) or report.get("status") != "passed"
            or report.get("rows") != len(table) or report.get("output_unit") != "decimal_monthly_return"):
        raise ValueError("RF o su resumen no coinciden; vuelve a preparar French.")
    start, end = START, END
    validate_rf(table, start=start, end=end)
    return table, {**report, "path": str(path)}


def prepare_return_components(root: Path) -> dict:
    monthly = load_monthly(root)
    rf, _ = load_french_rf(root)
    start, end = START, END
    table = build_return_components(monthly, rf, start=start, end=end)
    report = {"status": "passed", "rows": len(table), "first_period": start, "last_period": end,
              "unit": "decimal_monthly_return", "basis": "monthly_mean_price",
              "formulas": FORMULAS,
              "warnings": RETURN_WARNINGS}
    return _publish(table, root / "data/processed/monthly_return_components.parquet", report,
                    dependents=(*_simulation_paths(root / "data/processed"),
                                *_sensitivity_paths(root / "data/processed"),
                                *_bear_paths(root / "data/processed"),
                                *_simple_paths(root / "data/processed"),
                                *_label_paths(root / "data/processed"),
                                *_screening_paths(root / "data/processed"),
                                *_validation_paths(root / "data/processed")))


def read_result(root: Path, name: str) -> tuple[pd.DataFrame, dict]:
    """Leer tablas preparadas y comprobar sus meses, estructura y valores."""
    if name == UPDATED_RETURNS:
        table, summary = _read_table(root, name)
        if summary.get("status") != "passed":
            raise ValueError("Repite la celda de DSR y PBO actualizados.")
        validate_audited_returns(table, summary)
        return table, summary
    if name == SELECTION_RETURNS:
        table, summary = _read_table(root, name)
        if summary.get("status") != "passed":
            raise ValueError("Repite la sección 8 del notebook 06 para preparar las series.")
        validate_selection_returns(table)
        return table, summary
    if name in (*SCREENING_RESULTS, *VALIDATION_RESULTS, *REGIME_VALIDATION_RESULTS, *REGIME_REFERENCE_RESULTS, *REFERENCE_ECONOMIC_RESULTS, *REGIME_COMPOUND_RESULTS, *REGIME_M2_RESULTS, *LOGISTIC_RESULTS, *MODEL_SHADOW_RESULTS, *MDA_RESULTS, *WALK_FORWARD_RESULTS, *WALK_FORWARD_REGIME_RESULTS, *WALK_FORWARD_INTERACTION_RESULTS, *WALK_FORWARD_ABLATION_RESULTS, *CPCV_REGIME_RESULTS, *MOMENTUM_SHADOW_RESULTS, *REFERENCE_SHADOW_RESULTS, *ECONOMIC_RESULTS, *FOREST_RESULTS, *BOOSTING_RESULTS, *EBM_RESULTS, *FOREST_ECONOMIC_RESULTS, *M1_FAMILY_RESULTS, *M1_FAMILY_ACCOUNTS, *OVERFITTING_RESULTS, *AUDITED_OVERFITTING_RESULTS):
        table, summary = _read_table(root, name)
        if summary.get("status") != "passed":
            raise ValueError("Resultado sin preparación válida; repite su notebook.")
        if name in REGIME_VALIDATION_RESULTS and (summary.get("min_history") != REGIME_MIN_HISTORY
                or summary.get("cpcv_calendar_start") != REGIME_CPCV_START or summary.get("cpcv_calendar_end") != END):
            raise ValueError("El resultado no corresponde al calendario CPCV con 120 meses; ejecuta la sección 1 del notebook 05.")
        if name in {VALIDATION_RESULTS[0], REGIME_VALIDATION_RESULTS[0]}:
            calendar_start = REGIME_CPCV_START if name == REGIME_VALIDATION_RESULTS[0] else START
            try:
                pd.testing.assert_frame_equal(table, build_temporal_splits(calendar_start=calendar_start)[0], check_exact=True)
            except AssertionError as exc:
                raise ValueError("Las particiones no corresponden al diseño; ejecuta el calendario correspondiente en el notebook 05.") from exc
        if name == "walk_forward_splits":
            try:
                pd.testing.assert_frame_equal(table, build_walk_forward_splits(), check_exact=True)
            except AssertionError as exc:
                raise ValueError("Las particiones no corresponden al diseño; ejecuta la sección 7 del notebook 05.") from exc
        return table, summary
    if name == "labelled_signals":
        table, summary = _read_table(root, name)
        required = {"asset", "strategy", "target_period", "decision_period", "label", "label_no_transaction_cost",
                    "has_signal", "features_ready", "training_ready", "excess_return", *FEATURE_COLUMNS}
        months = pd.period_range(START, END, freq="M")
        rules = ("momentum", "reversal")
        if (summary.get("status") != "passed" or summary.get("feature_columns") != FEATURE_COLUMNS
                or not required <= set(table) or len(table) != 2 * len(months)
                or set(table.strategy) != set(rules) or not table.asset.eq(INSTRUMENT).all()):
            raise ValueError("Faltan etiquetas válidas; ejecuta el notebook 03.")
        validate_parameters(summary.get("parameters"))
        for column in ("has_signal", "features_ready", "training_ready"):
            if not pd.api.types.is_bool_dtype(table[column]) or table[column].isna().any():
                raise ValueError("Marcas de etiquetas inválidas; ejecuta el notebook 03.")
        if not table.training_ready.equals(table.features_ready & table.has_signal):
            raise ValueError("Muestra de etiquetas inválida; ejecuta el notebook 03.")
        for rule in rules:
            rows = table.loc[table.strategy.eq(rule)]
            if (rows.target_period.tolist() != months.astype(str).tolist()
                    or rows.decision_period.tolist() != (months - 1).astype(str).tolist()):
                raise ValueError("Calendario de etiquetas inválido; ejecuta el notebook 03.")
        for column in ("label", "label_no_transaction_cost"):
            if (not table[column].isna().equals(~table.has_signal)
                    or not table.loc[table.has_signal, column].isin([0, 1]).all()):
                raise ValueError("Etiquetas inválidas; ejecuta el notebook 03.")
        if (not pd.api.types.is_numeric_dtype(table.excess_return)
                or not table.excess_return.map(math.isfinite).all()):
            raise ValueError("Resultados de etiquetado inválidos; ejecuta el notebook 03.")
        return table, summary
    if name == "monthly_features":
        table, summary = _read_table(root, name)
        required = {"asset", "target_period", "decision_period", "price_source_period",
                    "context_source_period", "features_ready", *FEATURE_COLUMNS}
        months = pd.period_range(START, END, freq="M")
        if (summary.get("status") != "passed" or summary.get("feature_columns") != FEATURE_COLUMNS
                or not required <= set(table)
                or table.target_period.tolist() != months.astype(str).tolist()
                or table.decision_period.tolist() != (months - 1).astype(str).tolist()
                or table.price_source_period.tolist() != (months - 1).astype(str).tolist()
                or table.context_source_period.tolist() != (months - 2).astype(str).tolist()
                or not table.asset.eq(INSTRUMENT).all()
                or not pd.api.types.is_bool_dtype(table.features_ready)
                or not table.features_ready.equals(table[FEATURE_COLUMNS].notna().all(axis=1))):
            raise ValueError("Las características no corresponden al diseño actual; ejecuta de nuevo el notebook 03.")
        for column in FEATURE_COLUMNS:
            values = table[column]
            first = values.first_valid_index()
            if (not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
                    or first is None or values.loc[first:].isna().any()
                    or (column != "industry_breadth_12m" and values.isna().any())
                    or not values.dropna().map(math.isfinite).all()):
                raise ValueError("Características inválidas; ejecuta de nuevo el notebook 03.")
        return table, summary
    if name == "simple_comparisons":
        read_result(root, "monthly_return_components")
        read_result(root, "shiller_signals")
        path = root / "data/processed/simple_comparisons.parquet"
        try:
            summary = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            table = pd.read_parquet(path)
        except FileNotFoundError as exc:
            raise ValueError("Falta la comparación conjunta. Ejecuta el notebook 02.") from exc
        months = pd.period_range(START,
                                END, freq="M").astype(str).tolist()
        required = {"strategy", "period", "decision_period", "position", "capital_start", "capital_end", "net_return",
                    "transaction_cost", "borrow_cost", "price_pnl", "dividend_pnl", "cash_interest", "liquidation_cost",
                    "lookback_start_period", "bear_market", "original_momentum_signal", "original_reversal_signal",
                    "estimated_annual_volatility", "volatility_scale", "volatility_price_start_period"}
        if (not isinstance(summary, dict) or summary.get("status") != "passed"
                or summary.get("rows") != len(table) or not required <= set(table)
                or len(table) != len(months) * len(SIMPLE_STRATEGIES) or set(table.strategy) != set(SIMPLE_STRATEGIES)
                or any(table.loc[table.strategy.eq(name), "period"].tolist() != months for name in SIMPLE_STRATEGIES)):
            raise ValueError("La comparación conjunta o su resumen no coinciden; ejecuta el notebook 02.")
        numeric = table.drop(columns=["strategy", "period", "decision_period", "lookback_start_period",
                                      "bear_market", "volatility_price_start_period"])
        if (any(not pd.api.types.is_numeric_dtype(numeric[c]) or numeric[c].isna().any()
                or not numeric[c].map(math.isfinite).all() for c in numeric)
                or not pd.api.types.is_bool_dtype(table.bear_market) or table.bear_market.isna().any()
                or table.capital_end.le(0).any() or not table.position.between(-1, 1).all()
                or not table.volatility_scale.between(0, 1).all() or table.estimated_annual_volatility.lt(0).any()):
            raise ValueError("La comparación contiene posiciones o importes inválidos; ejecuta el notebook 02.")
        return table, {**summary, "path": str(path)}
    if name == "bear_filter_simulations":
        read_result(root, "monthly_return_components")
        read_result(root, "shiller_signals")
        path = root / "data/processed/bear_filter_simulations.parquet"
        try:
            summary = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            table = pd.read_parquet(path)
        except FileNotFoundError as exc:
            raise ValueError("Falta la comparación con filtro bajista. Ejecuta el notebook 02.") from exc
        months = pd.period_range(START,
                                END, freq="M").astype(str).tolist()
        required = {"strategy", "period", "decision_period", "position", "capital_start", "capital_end", "net_return",
                    "price_pnl", "dividend_pnl", "cash_interest", "transaction_cost", "borrow_cost", "liquidation_cost",
                    "lookback_start_period", "lookback_start_price", "decision_price", "market_return_24m", "bear_market",
                    "original_momentum_signal", "original_reversal_signal"}
        if (not isinstance(summary, dict) or summary.get("status") != "passed"
                or summary.get("rows") != len(table) or not required <= set(table)
                or len(table) != len(months) * len(BEAR_STRATEGIES) or set(table.strategy) != set(BEAR_STRATEGIES)
                or any(table.loc[table.strategy.eq(name), "period"].tolist() != months for name in BEAR_STRATEGIES)):
            raise ValueError("La comparación bajista o su resumen no coinciden; ejecuta el notebook 02.")
        numeric = table.drop(columns=["strategy", "period", "decision_period", "lookback_start_period", "bear_market"])
        if (any(not pd.api.types.is_numeric_dtype(numeric[c]) or numeric[c].isna().any()
                or not numeric[c].map(math.isfinite).all() for c in numeric)
                or not pd.api.types.is_bool_dtype(table.bear_market) or table.bear_market.isna().any()
                or table.capital_end.le(0).any()):
            raise ValueError("La comparación bajista contiene importes inválidos; ejecuta el notebook 02.")
        return table, {**summary, "path": str(path)}
    if name == "baseline_sensitivity":
        read_result(root, "monthly_return_components")
        read_result(root, "shiller_signals")
        path = root / "data/processed/baseline_sensitivity.parquet"
        try:
            summary = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            table = pd.read_parquet(path)
        except FileNotFoundError as exc:
            raise ValueError("Falta la comparación de supuestos. Ejecuta el notebook 02.") from exc
        scenarios = sensitivity_scenarios(summary.get("parameters", summary.get("configuration", {}).get("simulation", {})))
        expected = [(scenario["scenario"], strategy) for scenario in scenarios for strategy in STRATEGIES]
        required = {"scenario", "scenario_label", "changed_assumption", "strategy", "months", "label",
                    "initial_capital", "transaction_cost_rate", "annual_borrow_rate", "include_dividends", "capital_final", "total_return", "annualized_return",
                    "annualized_volatility", "sharpe", "max_drawdown", "annualized_turnover",
                    "transaction_cost_total", "borrow_cost_total", "annualized_return_delta"}
        months = len(pd.period_range(START,
                                     END, freq="M"))
        if (not isinstance(summary, dict) or summary.get("status") != "passed"
                or summary.get("scenarios") != scenarios or summary.get("rows") != len(table)
                or not required <= set(table)
                or list(zip(table.scenario, table.strategy)) != expected
                or not table.months.eq(months).all()):
            raise ValueError("La comparación o su resumen no coinciden; ejecuta el notebook 02.")
        for scenario in scenarios:
            rows = table.loc[table.scenario.eq(scenario["scenario"])]
            if any(not rows[key].eq(value).all() for key, value in scenario["parameters"].items()):
                raise ValueError("Los supuestos de la comparación no coinciden; ejecuta el notebook 02.")
        numeric = table.drop(columns=["scenario", "scenario_label", "changed_assumption", "strategy", "label", "include_dividends"])
        for column in numeric:
            values = numeric[column].dropna() if column == "sharpe" else numeric[column]
            if (not pd.api.types.is_numeric_dtype(values) or values.isna().any()
                    or not values.map(math.isfinite).all()):
                raise ValueError("La comparación contiene métricas inválidas; ejecuta el notebook 02.")
        if table.capital_final.le(0).any():
            raise ValueError("La comparación contiene capital no positivo; ejecuta el notebook 02.")
        return table, {**summary, "path": str(path)}
    if name == "baseline_simulations":
        read_result(root, "monthly_return_components")
        read_result(root, "shiller_signals")
        path = root / "data/processed/baseline_simulations.parquet"
        try:
            summary = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            table = pd.read_parquet(path)
        except FileNotFoundError as exc:
            raise ValueError("Falta la simulación básica. Ejecuta el notebook 02.") from exc
        months = pd.period_range(START,
                                END, freq="M").astype(str).tolist()
        required = {"strategy", "period", "decision_period", "position", "capital_start", "capital_end", "net_return",
                    "price_pnl", "dividend_pnl", "cash_interest", "transaction_cost", "borrow_cost", "liquidation_cost"}
        if (not isinstance(summary, dict) or summary.get("status") != "passed"
                or summary.get("rows") != len(table) or not required <= set(table)
                or len(table) != len(months) * len(STRATEGIES)
                or set(table.strategy) != set(STRATEGIES)
                or any(table.loc[table.strategy.eq(name), "period"].tolist() != months for name in STRATEGIES)):
            raise ValueError("La simulación o su resumen no coinciden; vuelve a simular.")
        numeric = table.drop(columns=["strategy", "period", "decision_period"])
        if (any(not pd.api.types.is_numeric_dtype(numeric[c]) or not numeric[c].map(math.isfinite).all() for c in numeric)
                or table.capital_end.le(0).any()):
            raise ValueError("La simulación contiene importes inválidos; vuelve a simular.")
        return table, {**summary, "path": str(path)}
    if name == "french_rf_monthly":
        return load_french_rf(root)
    if name == "monthly_return_components":
        load_monthly(root)
        load_french_rf(root)
        path = root / "data/processed/monthly_return_components.parquet"
        try:
            summary = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            table = pd.read_parquet(path)
        except FileNotFoundError as exc:
            raise ValueError("Faltan componentes de rentabilidad. Ejecuta el notebook 01.") from exc
        months = pd.period_range(START,
                                END, freq="M").astype(str).tolist()
        if (not isinstance(summary, dict) or summary.get("status") != "passed"
                or summary.get("rows") != len(table) or table.columns.tolist() != RETURN_COLUMNS
                or table.period.tolist() != months or summary.get("unit") != "decimal_monthly_return"):
            raise ValueError("Los componentes o su resumen no coinciden; vuelve a prepararlos.")
        numeric = table.drop(columns=["asset", "period", "previous_period"])
        if any(not pd.api.types.is_numeric_dtype(numeric[c]) or pd.api.types.is_bool_dtype(numeric[c])
               or not numeric[c].map(math.isfinite).all() for c in numeric):
            raise ValueError("Los componentes contienen importes inválidos; vuelve a prepararlos.")
        return table, {**summary, "path": str(path)}
    if name == "shiller_monthly":
        table = load_monthly(root)
    elif name == "shiller_signals":
        monthly = load_monthly(root)
        expected = build_price_signals(monthly)
        expected = expected.loc[expected.target_period.between(START, END)].reset_index(drop=True)
        table, summary = _read_table(root, name)
        try:
            pd.testing.assert_frame_equal(table, expected)
        except AssertionError as exc:
            raise ValueError("Las señales no corresponden a los precios preparados; ejecuta el notebook 01.") from exc
        return table, summary
    else:
        raise ValueError("Resultado desconocido")
    _, summary = _read_table(root, name)
    return table, summary


def _read_table(root: Path, name: str) -> tuple[pd.DataFrame, dict]:
    path = root / "data/processed" / f"{name}.parquet"
    try:
        summary = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        table = pd.read_parquet(path)
    except FileNotFoundError as exc:
        if name in AUDITED_OVERFITTING_RESULTS:
            raise ValueError("Faltan DSR y PBO actualizados; ejecuta la sección 9 del notebook 06.") from exc
        if name in OVERFITTING_RESULTS:
            raise ValueError("Faltan DSR y PBO; ejecuta la sección 8 del notebook 06.") from exc
        if name == SELECTION_RETURNS:
            raise ValueError("Faltan las series económicas; ejecuta la sección 8 del notebook 06.") from exc
        if name in REFERENCE_SHADOW_RESULTS:
            raise ValueError("Faltan las sombras de M1 con 120 meses; ejecuta la sección 6 del notebook 06.") from exc
        if name in MOMENTUM_SHADOW_RESULTS:
            raise ValueError("Faltan las sombras de momentum M1; ejecuta la sección 6 del notebook 06.") from exc
        if name in FOREST_ECONOMIC_RESULTS:
            raise ValueError("Falta la cuenta del bosque; ejecuta la sección 4 del notebook 06.") from exc
        if name in M1_FAMILY_RESULTS:
            raise ValueError("Falta la comparación de familias con 120 meses; ejecuta la sección 14 del cuaderno 05.") from exc
        if name in M1_FAMILY_ACCOUNTS:
            raise ValueError("Faltan las cuentas de las familias con 120 meses; ejecuta la sección 11 del cuaderno 06.") from exc
        if name in EBM_RESULTS:
            raise ValueError("Falta EBM; ejecuta la sección 13 del notebook 05.") from exc
        if name in BOOSTING_RESULTS:
            raise ValueError("Falta gradient boosting; ejecuta la sección 11 del notebook 05.") from exc
        if name in FOREST_RESULTS:
            raise ValueError("Falta random forest; ejecuta la sección 9 del notebook 05.") from exc
        if name in REFERENCE_ECONOMIC_RESULTS:
            raise ValueError("Faltan las cuentas de M1 con 120 meses; ejecuta la sección 5 del notebook 06.") from exc
        if name in ECONOMIC_RESULTS:
            raise ValueError("Falta la evaluación económica; ejecuta la sección 3 del notebook 06.") from exc
        if name in CPCV_REGIME_RESULTS:
            raise ValueError("Faltan comparaciones CPCV; ejecuta la sección 8 del notebook 05.") from exc
        if name in (*WALK_FORWARD_RESULTS, *WALK_FORWARD_REGIME_RESULTS, *WALK_FORWARD_INTERACTION_RESULTS, *WALK_FORWARD_ABLATION_RESULTS):
            raise ValueError("Faltan resultados cronológicos; ejecuta el bloque correspondiente de la sección 7 del notebook 05.") from exc
        if name in MDA_RESULTS:
            raise ValueError("Faltan resultados de selección de grupos; ejecuta la sección 2 del notebook 06.") from exc
        if name in LOGISTIC_RESULTS:
            raise ValueError("Faltan resultados de la logística; ejecuta la sección de logística del notebook 05.") from exc
        if name in MODEL_SHADOW_RESULTS:
            raise ValueError("Faltan las sombras del modelo; ejecuta la sección 1 del notebook 06.") from exc
        if name in REGIME_VALIDATION_RESULTS:
            raise ValueError("Faltan las particiones CPCV con 120 meses; ejecuta la sección 1 del notebook 05.") from exc
        if name in REGIME_REFERENCE_RESULTS:
            raise ValueError("Falta la referencia M0/M1 con 120 meses; ejecuta la sección 4 del notebook 05.") from exc
        if name in REGIME_COMPOUND_RESULTS:
            raise ValueError("Faltan los compuestos de régimen; ejecuta la sección 5 del notebook 05.") from exc
        if name in REGIME_M2_RESULTS:
            raise ValueError("Falta M2 con compuestos; ejecuta la sección 6 del notebook 05.") from exc
        if name in SCREENING_RESULTS:
            raise ValueError("Falta el cribado con 120 meses; ejecuta el notebook 04.") from exc
        if name == "labelled_signals":
            raise ValueError("Faltan las etiquetas; ejecuta primero el notebook 03.") from exc
        if name == "monthly_features":
            raise ValueError("Faltan las características; ejecuta primero el notebook 03.") from exc
        raise ValueError(f"Falta {name}; ejecuta su notebook de preparación.") from exc
    if not isinstance(summary, dict) or summary.get("rows") != len(table):
        raise ValueError("La tabla y su resumen no coinciden; vuelve a ejecutar su notebook.")
    return table, {**summary, "path": str(path)}


def save_result(root: Path, name: str, table: pd.DataFrame, report: dict) -> dict:
    """Guardar una tabla calculada y sus supuestos, sin configuraciones de entrada."""
    if name not in {"baseline_simulations", "baseline_sensitivity", "bear_filter_simulations", "simple_comparisons", "monthly_features", "labelled_signals", *PREVIOUS_SCREENING_RESULTS, *SCREENING_RESULTS, *VALIDATION_RESULTS, *REGIME_VALIDATION_RESULTS, *REGIME_REFERENCE_RESULTS, *REFERENCE_ECONOMIC_RESULTS, *REGIME_COMPOUND_RESULTS, *REGIME_M2_RESULTS, *LOGISTIC_RESULTS, *MODEL_SHADOW_RESULTS, *MDA_RESULTS, *WALK_FORWARD_RESULTS, *WALK_FORWARD_REGIME_RESULTS, *WALK_FORWARD_INTERACTION_RESULTS, *WALK_FORWARD_ABLATION_RESULTS, *CPCV_REGIME_RESULTS, *MOMENTUM_SHADOW_RESULTS, *REFERENCE_SHADOW_RESULTS, *ECONOMIC_RESULTS, *FOREST_RESULTS, *BOOSTING_RESULTS, *EBM_RESULTS, *FOREST_ECONOMIC_RESULTS, *M1_FAMILY_RESULTS, *M1_FAMILY_ACCOUNTS, SELECTION_RETURNS, *OVERFITTING_RESULTS, *AUDITED_OVERFITTING_RESULTS}:
        raise ValueError("Nombre de resultado desconocido")
    processed = root / "data/processed"
    dependents = ()
    if name == "monthly_features":
        dependents = (*_label_paths(processed), *_screening_paths(processed), *_validation_paths(processed))
    elif name == "labelled_signals":
        dependents = (*_screening_paths(processed), *_validation_paths(processed))
    elif name in VALIDATION_RESULTS:
        dependents = _logistic_paths(processed)
    elif name in REGIME_VALIDATION_RESULTS:
        dependents = tuple(processed / f"{result}.{extension}" for result in (*REGIME_REFERENCE_RESULTS, *REFERENCE_ECONOMIC_RESULTS, *REGIME_COMPOUND_RESULTS, *REGIME_M2_RESULTS, *REFERENCE_SHADOW_RESULTS, *M1_FAMILY_RESULTS, *M1_FAMILY_ACCOUNTS)
                           for extension in ("parquet", "json"))
    elif name == SCREENING_RESULTS[0]:
        dependents = tuple(processed / f"{result}.{extension}" for result in (*REGIME_COMPOUND_RESULTS, *REGIME_M2_RESULTS)
                           for extension in ("parquet", "json"))
    elif name in REGIME_REFERENCE_RESULTS:
        dependents = tuple(processed / f"{result}.{extension}" for result in (*REGIME_M2_RESULTS, *REFERENCE_ECONOMIC_RESULTS, *REFERENCE_SHADOW_RESULTS, *M1_FAMILY_RESULTS, *M1_FAMILY_ACCOUNTS)
                           for extension in ("parquet", "json"))
    elif name in M1_FAMILY_RESULTS:
        dependents = tuple(processed / f"{result}.{extension}" for result in M1_FAMILY_ACCOUNTS
                           for extension in ("parquet", "json"))
    elif name in REGIME_COMPOUND_RESULTS:
        dependents = tuple(processed / f"{result}.{extension}" for result in REGIME_M2_RESULTS
                           for extension in ("parquet", "json"))
    elif name in CPCV_REGIME_RESULTS:
        dependents = tuple(processed / f"{result}.{extension}" for result in MOMENTUM_SHADOW_RESULTS
                           for extension in ("parquet", "json"))
    elif name in LOGISTIC_RESULTS:
        dependents = (*_model_shadow_paths(processed), *_mda_paths(processed))
    elif name in WALK_FORWARD_REGIME_RESULTS:
        dependents = (*_walk_forward_interaction_paths(processed), *_walk_forward_ablation_paths(processed))
    elif name in WALK_FORWARD_RESULTS:
        dependents = _walk_forward_regime_paths(processed)
    elif name in WALK_FORWARD_INTERACTION_RESULTS:
        dependents = _economic_paths(processed)
    elif name in FOREST_RESULTS:
        dependents = tuple(processed / f"{result}.{extension}" for result in (*BOOSTING_RESULTS, *EBM_RESULTS, *FOREST_ECONOMIC_RESULTS)
                           for extension in ("parquet", "json"))
    elif name in BOOSTING_RESULTS:
        dependents = tuple(processed / f"{result}.{extension}" for result in EBM_RESULTS
                           for extension in ("parquet", "json"))
    elif name in ECONOMIC_RESULTS:
        dependents = tuple(processed / f"{result}.{extension}" for result in FOREST_ECONOMIC_RESULTS
                           for extension in ("parquet", "json"))
    if name in (*WALK_FORWARD_RESULTS, *WALK_FORWARD_REGIME_RESULTS, *WALK_FORWARD_INTERACTION_RESULTS,
                *WALK_FORWARD_ABLATION_RESULTS, *ECONOMIC_RESULTS, *FOREST_RESULTS, *BOOSTING_RESULTS,
                *EBM_RESULTS, *FOREST_ECONOMIC_RESULTS):
        dependents += tuple(processed / f"{result}.{extension}" for result in (SELECTION_RETURNS, *OVERFITTING_RESULTS, *AUDITED_OVERFITTING_RESULTS)
                            for extension in ("parquet", "json"))
    if name in (*REGIME_VALIDATION_RESULTS, SCREENING_RESULTS[0], *REGIME_REFERENCE_RESULTS,
                *REGIME_COMPOUND_RESULTS, *REGIME_M2_RESULTS, *REFERENCE_ECONOMIC_RESULTS, SELECTION_RETURNS,
                *M1_FAMILY_RESULTS, M1_FAMILY_ACCOUNTS[0]):
        dependents += tuple(processed / f"{result}.{extension}" for result in AUDITED_OVERFITTING_RESULTS
                            for extension in ("parquet", "json"))
    if name == UPDATED_RETURNS:
        validate_audited_returns(table, report)
        dependents = tuple(processed / f"{result}.{extension}" for result in AUDITED_OVERFITTING_RESULTS[2:]
                           for extension in ("parquet", "json"))
    if name == SELECTION_RETURNS:
        validate_selection_returns(table)
        dependents += tuple(processed / f"{result}.{extension}" for result in OVERFITTING_RESULTS
                            for extension in ("parquet", "json"))
    return _publish(table, processed / f"{name}.parquet",
                    {**report, "status": "passed", "rows": len(table)}, dependents=dependents)
