"""Ejecutar y conservar el protocolo fuera del periodo de desarrollo."""

from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from tfm.diagnostics import END
from tfm.economic_validation import BLOCK_MONTHS, BOOTSTRAP_REPETITIONS, CONFIDENCE, SEED
from tfm.economics import DECISION_POLICY, RISK_PARAMETERS
from tfm.evaluation_period import FINAL_BREAK, FINAL_END, FINAL_START
from tfm.final_rehearsal import evaluate_walk_forward_m1, summarize_m1_predictions, summarize_walk_forward_m1
from tfm.logistic import MODEL_PARAMETERS
from tfm.screening import REGIME_MIN_HISTORY
from tfm.validation import PURGE_MONTHS
from tfm.walk_forward import SIGNAL_COLUMNS


RESULT_FOLDER = Path("outputs/evaluacion_final")
RESULT_NAMES = ("calendar", "predictions", "decisions", "accounts", "economics", "sharpe", "predictive")
MANIFEST = "ejecucion.json"
CENTRAL_PARAMETERS = {
    "initial_capital": 100.0, "transaction_cost_rate": .001, "annual_borrow_rate": .01, "include_dividends": True,
}


def _predictive_summary(predictions: pd.DataFrame, end: str) -> pd.DataFrame:
    first_end = str(pd.Period(FINAL_BREAK, freq="M") - 1)
    segments = (("Completo", FINAL_START, end), ("Primer tramo", FINAL_START, first_end),
                ("Segundo tramo", FINAL_BREAK, end))
    records = []
    for segment, first, last in segments:
        rows = predictions.loc[predictions.target_period.between(first, last)]
        records.append({"segment": segment, "first_period": first, "last_period": last,
                        **summarize_m1_predictions(rows)})
    return pd.DataFrame(records)


def evaluate_final_period(monthly: pd.DataFrame, features: pd.DataFrame, rf: pd.DataFrame, *,
                          end: str) -> dict[str, pd.DataFrame]:
    if not FINAL_BREAK <= end <= FINAL_END or str(pd.Period(end, freq="M")) != end:
        raise ValueError("El corte final debe respetar el periodo y los dos subperiodos fijados.")
    months = pd.period_range(FINAL_START, end, freq="M")
    tables = evaluate_walk_forward_m1(monthly, features, rf, CENTRAL_PARAMETERS, months)
    calendar = tables["calendar"]
    if calendar.purged_target.iloc[0] != END or not calendar.last_training_label.lt(calendar.purged_target).all():
        raise ValueError("El primer ajuste final debe respetar la purga de diciembre de 1989.")
    periods = months.astype(str).tolist()
    accounts = tables["accounts"].groupby("strategy")
    if accounts.ngroups != 9 or any(rows.period.tolist() != periods for _, rows in accounts):
        raise ValueError("Se requieren las nueve cuentas con todos los meses del periodo final.")
    tables.update(summarize_walk_forward_m1(tables, CENTRAL_PARAMETERS, break_month=FINAL_BREAK))
    tables["predictive"] = _predictive_summary(tables["predictions"], end)
    return {name: tables[name] for name in RESULT_NAMES}


def _load_published(folder: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    report = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    if report["status"] != "completed" or set(report["tables"]) != set(RESULT_NAMES):
        raise ValueError("El archivo de evaluación final está incompleto.")
    tables = {}
    for name in RESULT_NAMES:
        path = folder / f"{name}.parquet"
        if sha256(path.read_bytes()).hexdigest() != report["tables"][name]["sha256"]:
            raise ValueError(f"La tabla {name} difiere de la evaluación final guardada.")
        tables[name] = pd.read_parquet(path)
    return tables, report


def run_final_evaluation(root: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    """Publicar una ejecución completa; las aperturas posteriores leen el resultado."""
    from tfm.data import read_result
    from tfm.final_sources import cache_final_originals, prepare_final_inputs

    folder = root / RESULT_FOLDER
    if folder.exists():
        return _load_published(folder)
    cache_final_originals(root)
    monthly, features, rf, coverage = prepare_final_inputs(root)
    _, development_labels = read_result(root, "labelled_signals")
    if development_labels["parameters"] != CENTRAL_PARAMETERS:
        raise ValueError("Los costes y demás supuestos centrales difieren del protocolo final.")
    end = coverage["actual_cutoff"]
    started = datetime.now(timezone.utc).isoformat()
    tables = evaluate_final_period(monthly, features, rf, end=end)
    source_files = ("shiller_monthly", "french_rf_monthly", "monthly_features", "labelled_signals")
    report = {
        "status": "completed", "started_at_utc": started, "evaluation_interval": [FINAL_START, end],
        "subperiod_break": FINAL_BREAK, **coverage, "central_parameters": CENTRAL_PARAMETERS,
        "model_parameters": MODEL_PARAMETERS, "model_columns": SIGNAL_COLUMNS, "min_history": REGIME_MIN_HISTORY,
        "decision_policy": DECISION_POLICY, "volatility_parameters": RISK_PARAMETERS,
        "window": "expanding", "refit": "annual", "purge_months": PURGE_MONTHS,
        "sharpe_bootstrap": {"block_months": BLOCK_MONTHS, "repetitions": BOOTSTRAP_REPETITIONS,
                             "confidence": CONFIDENCE, "seed": SEED},
        "development_sha256": {name: sha256((root / "data/processed" / f"{name}.parquet").read_bytes()).hexdigest()
                               for name in source_files},
        "library_versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "tables": {},
    }
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".evaluacion-final-", dir=folder.parent) as temporary:
        stage = Path(temporary) / "resultado"
        stage.mkdir()
        for name, table in tables.items():
            path = stage / f"{name}.parquet"
            table.to_parquet(path, index=False)
            report["tables"][name] = {"rows": len(table), "sha256": sha256(path.read_bytes()).hexdigest()}
        (stage / MANIFEST).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
        stage.rename(folder)
    return tables, report
