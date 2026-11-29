"""Tablas de entrega de la sublínea 1.B a partir de resultados de desarrollo guardados."""

from pathlib import Path

import pandas as pd

from tfm.cpcv_regime import RESULT_NAMES as CPCV_RESULTS
from tfm.economics import REFERENCE_ECONOMIC_RESULTS, RESULT_NAMES as ECONOMIC_RESULTS
from tfm.features import feature_dictionary
from tfm.momentum_shadows import REFERENCE_RESULTS as SHADOW_120, RESULT_NAMES as SHADOW_PREVIOUS
from tfm.overfitting_audit import IN_MATRIX, IN_UPDATED, run_overfitting_audit
from tfm.overfitting_update import UPDATED_RESULTS
from tfm.regime_m2 import RESULT_NAMES as M2_RESULTS
from tfm.regime_reference import CPCV_RESULT_NAMES, REFERENCE_VARIANT, WALK_FORWARD_RESULT_NAMES
from tfm.screening import RESULT_NAMES as SCREENING_RESULTS, RULES
from tfm.selection_returns import FAMILY_POLICIES, M1_POLICY
from tfm.walk_forward import INTERACTION_RESULTS, REGIME_RESULTS, RESULT_NAMES as WALK_RESULTS


def _select(table: pd.DataFrame, **fields) -> pd.Series:
    rows = table
    for column, value in fields.items():
        rows = rows.loc[rows[column].eq(value)]
    if len(rows) != 1:
        raise ValueError(f"Se esperaba una fila de desarrollo para {fields}.")
    return rows.iloc[0]


def _count(records: list[dict], *, rule: str, model: str, years: bool) -> str:
    row = _select(pd.DataFrame(records), strategy=rule, candidate_model=model)
    keys = ("auc_improved_years", "expected_years", "auc_tied_years", "auc_unavailable_years") if years else (
        "improved_partitions", "expected_partitions", "tied_partitions", "unavailable_partitions")
    wins, total, ties, missing = (row[key] for key in keys)
    return f"{wins}/{total} · {ties} empates · {missing} sin AUC"


def _candidate_tables(load) -> pd.DataFrame:
    walk = {name: load(source)[0] for name, source in (
        ("base", WALK_RESULTS[3]), ("M2", REGIME_RESULTS[1]), ("M3", INTERACTION_RESULTS[1]))}
    walk_stability = {"M2": [{**row, "candidate_model": "M2"} for row in load(REGIME_RESULTS[3])[1]["stability"]],
                      "M3": [row for row in load(INTERACTION_RESULTS[3])[1]["stability"]
                             if row["reference_model"] == "M1"]}
    cpcv = load(CPCV_RESULTS[2])[0]
    cpcv_stability = [row for row in load(CPCV_RESULTS[4])[1]["stability"]
                      if row["reference_model"] == "M1"]
    econ = load(ECONOMIC_RESULTS[2])[0]
    old_shadow = load(SHADOW_PREVIOUS[1])[0].iloc[0]
    current_shadow, shadow_report = load(SHADOW_120[1])
    current_shadow = current_shadow.iloc[0]
    current_walk, walk_report = load(WALK_FORWARD_RESULT_NAMES[2])
    current_cpcv, cpcv_report = load(CPCV_RESULT_NAMES[2])
    current_m2, m2_report = load(M2_RESULTS[1])
    current_econ = load(UPDATED_RESULTS[0])[0]
    if (shadow_report.get("reference_attempt") != cpcv_report.get("attempt")
            or m2_report.get("reference_attempt") != walk_report.get("attempt")
            or walk_report.get("attempt") != cpcv_report.get("attempt")):
        raise ValueError("Revisa la referencia de 120 meses, sus sombras y la comparación M2.")
    records = []
    for rule in RULES:
        for model in ("M0", "M1", "M2", "M3"):
            row = {"protocol": "Recorrido inicial", "rule": rule, "model": model,
                   "auc_walk": _select(walk.get(model, walk["base"]), aggregation="pooled", strategy=rule, model=model).auc,
                   "auc_cpcv": _select(cpcv, aggregation="monthly_mean", strategy=rule, model=model).auc,
                   "sharpe": _select(econ, strategy=f"{rule}_{model.lower()}").sharpe,
                   "shadow_metric": "Sin contraste específico", "shadow_percentile": None, "shadow_fraction_below": None,
                   "annual_stability": "Referencia", "cpcv_stability": "Referencia", "decision": "Referencia histórica"}
            if model == "M1" and rule == "momentum":
                row.update(shadow_metric="Mejora de log-loss", shadow_percentile=old_shadow.improvement_threshold_95,
                           shadow_fraction_below=old_shadow.fraction_shadows_below_original_improvement)
            if model in ("M2", "M3"):
                row.update(annual_stability=_count(walk_stability[model], rule=rule, model=model, years=True),
                           cpcv_stability=_count(cpcv_stability, rule=rule, model=model, years=False),
                           decision="Régimen descartado por falta de estabilidad")
            records.append(row)
        for model in ("M0", "M1", "M2"):
            is_regime = model == "M2"
            auc_walk = (_select(current_m2, validation_scheme="walk_forward", aggregation="pooled",
                                strategy=rule).auc_candidate if is_regime else
                        _select(current_walk, aggregation="pooled", strategy=rule, model=model).auc)
            auc_cpcv = (_select(current_m2, validation_scheme="CPCV", aggregation="monthly_mean",
                                strategy=rule).auc_candidate if is_regime else
                        _select(current_cpcv, aggregation="monthly_mean", strategy=rule, model=model).auc)
            row = {"protocol": "Calentamiento de 120 meses", "rule": rule, "model": model, "auc_walk": auc_walk,
                   "auc_cpcv": auc_cpcv, "sharpe": (
                       _select(current_econ, strategy=f"{rule}_{model.lower()}").sharpe if model != "M0" else None),
                   "shadow_metric": "Sin contraste específico", "shadow_percentile": None, "shadow_fraction_below": None,
                   "annual_stability": "Referencia", "cpcv_stability": "Referencia",
                   "decision": {"M0": "Tasa base", "M1": "Filtro por debajo del efectivo",
                                "M2": "Régimen descartado por AUC inferior"}[model]}
            if model == "M1" and rule == "momentum":
                row.update(shadow_metric="AUC", shadow_percentile=current_shadow.auc_threshold_95,
                           shadow_fraction_below=current_shadow.fraction_shadows_below_original_auc,
                           decision="Filtro seleccionado" if current_shadow.comparison_available
                           and current_shadow.meets_operational_criterion else "Revisar puerta predictiva")
            if is_regime:
                row.update(annual_stability=_count(m2_report["walk_forward_stability"], rule=rule, model=model, years=True),
                           cpcv_stability=_count(m2_report["cpcv_stability"], rule=rule, model=model, years=False))
            records.append(row)
        records.append({"protocol": "Calentamiento de 120 meses", "rule": rule, "model": "M3",
                        "decision": "Evaluado en el recorrido inicial"})
    return pd.DataFrame(records)


def collect_development_delivery(root: Path) -> dict[str, pd.DataFrame]:
    from tfm.data import read_result

    def load(name):
        return read_result(root, name)

    screening = load(SCREENING_RESULTS[1])[0].merge(
        feature_dictionary()[["feature", "description"]], on="feature", validate="many_to_one")
    inventory = run_overfitting_audit(root)[1]
    inventory["selected_filter"] = inventory.rule.eq("momentum") & inventory.configuration.eq(REFERENCE_VARIANT)
    returns = load(UPDATED_RESULTS[1])[0]
    represented = inventory.loc[inventory.status.isin([IN_MATRIX, IN_UPDATED]), ["rule", "series", "configuration"]]
    candidates = returns.loc[returns.role.eq("candidate")].merge(
        represented, left_on=["rule", "policy"], right_on=["rule", "series"], how="left", validate="many_to_one")
    if (candidates.configuration.isna().any() or
            set(candidates[["rule", "series"]].itertuples(index=False, name=None)) !=
            set(represented[["rule", "series"]].itertuples(index=False, name=None))):
        raise ValueError("Las cuentas de la matriz ampliada deben cubrir las series identificadas en la auditoría.")
    dsr = load(UPDATED_RESULTS[2])[0]
    return {"screening": screening, "candidates": _candidate_tables(load),
            "economics": load(REFERENCE_ECONOMIC_RESULTS[2])[0],
            "dsr": dsr.loc[dsr.policy.isin([M1_POLICY, "RF_M1", *FAMILY_POLICIES.values()])],
            "pbo": load(UPDATED_RESULTS[3])[0],
            "inventory": inventory,
            "returns": candidates[["rule", "configuration", "series", "period", "net_return", "rf_return"]]}


def export_development_inventory(root: Path, tables: dict[str, pd.DataFrame]) -> tuple[Path, Path]:
    directory = root / "outputs/entrega"
    directory.mkdir(parents=True, exist_ok=True)
    paths = directory / "registro_configuraciones.csv", directory / "retornos_mensuales_configuraciones.csv"
    for path, key in zip(paths, ("inventory", "returns"), strict=True):
        tables[key].to_csv(path, index=False)
    return paths
