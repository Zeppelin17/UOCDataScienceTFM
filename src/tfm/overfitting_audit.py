"""Inventario de configuraciones y cobertura económica hasta diciembre de 1989."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tfm.clustered_mda import VARIANT as MDA_VARIANT
from tfm.economic_validation import TEST_INTERVAL, aligned_accounts, read_candidate_attempts
from tfm.economics import DECISION_POLICY, REFERENCE_ECONOMIC_RESULTS
from tfm.regime_m2 import KEYS, RESULT_NAMES as M2_RESULTS, VARIANT as M2_VARIANT
from tfm.regime_reference import REFERENCE_VARIANT, WALK_FORWARD_RESULT_NAMES
from tfm.screening import REGIME_MIN_HISTORY, RULES
from tfm.selection_returns import FILTERS, M1_POLICY, M2_POLICY, RESULT_NAME, SELECTION_ALIASES, UPDATED_RETURNS


IN_MATRIX = "En la matriz existente"
IN_UPDATED = "En la matriz ampliada"
READY_ACCOUNT = "Cuenta comparable por incorporar"
READY_PREDICTIONS = "Predicciones disponibles, cuenta pendiente"
CPCV_ONLY = "Solo CPCV, sin cuenta cronológica"
UNCOVERED = "Revisar resultados guardados"


def _verify_attempt(completed: pd.DataFrame, variant: str, attempt: str) -> None:
    matching = completed.loc[completed.variant.eq(variant) & completed.chronological
                             & (completed.attempt.eq(attempt) | completed.batch_attempt.eq(attempt))]
    if not attempt or set(matching.rule) != set(RULES):
        raise ValueError(f"No se encontró en el registro el intento cronológico de {variant}.")


def _matrix_coverage(info: dict, completed: pd.DataFrame) -> dict:
    candidates = info.get("candidates", {})
    if (set(candidates) != set(FILTERS) or info.get("aliases") != SELECTION_ALIASES
            or info.get("test_interval") != TEST_INTERVAL or info.get("decision_policy") != DECISION_POLICY
            or not info.get("attempt") or not info.get("parameters")):
        raise ValueError("Ejecuta las secciones 47–48 del notebook 14 para recuperar la matriz documentada.")
    coverage = {}
    for policy, entry in candidates.items():
        variant, attempt = entry["variant"], entry["attempt"]
        if entry["source"] == "reproducción del recorrido por bloques":
            block = completed.loc[completed.variant.eq(variant) & completed.chronological]
            columns = sorted(entry["model_columns"])
            if (set(block.rule) != set(RULES) or attempt != candidates["L2_M1"]["attempt"]
                    or any(json.loads(spec)["columns"] != columns for spec in block.specification.unique())):
                raise ValueError(f"La cuenta reproducida de {policy} no coincide con el bloque registrado.")
        else:
            _verify_attempt(completed, variant, attempt)
        coverage[variant] = (IN_MATRIX, policy, attempt)
    if len(coverage) != len(candidates):
        raise ValueError("La matriz asigna más de una cuenta a la misma variante.")
    return coverage


def _check_reference_accounts(accounts: pd.DataFrame, matrix: pd.DataFrame) -> None:
    controls = {rule: {"cash": "cash", "buy_and_hold": "buy_and_hold", "original": rule,
                       "bear": f"{rule}_bear", "volatility": f"{rule}_volatility"} for rule in RULES}
    names = {name for mapping in controls.values() for name in mapping.values()}
    returns, rf = aligned_accounts(accounts, names | {f"{rule}_m1" for rule in RULES})
    if returns.le(-1).any().any():
        raise ValueError("Las cuentas de M1 con 120 meses deben conservar capital positivo.")
    for rule, mapping in controls.items():
        references = matrix.loc[matrix.rule.eq(rule) & matrix.role.eq("reference")]
        old = references.pivot(index="period", columns="policy", values="net_return").rename(columns=mapping)
        old_rf = references.loc[references.policy.eq("cash")].set_index("period").rf_return.reindex(rf.index)
        if not np.array_equal(rf, old_rf) or not np.array_equal(returns[old.columns], old):
            raise ValueError("Los comparadores y el efectivo deben coincidir mes a mes con la matriz existente.")


def _new_coverage(root: Path, matrix: pd.DataFrame, origin: dict, completed: pd.DataFrame) -> dict:
    from tfm.data import read_result

    paths = root / "data/processed"
    accounts_name, m2_name = REFERENCE_ECONOMIC_RESULTS[1], M2_RESULTS[0]
    has_accounts = (paths / f"{accounts_name}.parquet").is_file()
    has_m2 = (paths / f"{m2_name}.parquet").is_file()
    if not (has_accounts or has_m2):
        return {}
    reference, info = read_result(root, WALK_FORWARD_RESULT_NAMES[1])
    attempt = info.get("attempt")
    shared = {"test_interval": TEST_INTERVAL, "parameters": origin["parameters"],
              "experiment_status": "completed", "min_history": REGIME_MIN_HISTORY}
    if info.get("variant") != REFERENCE_VARIANT or any(info.get(key) != value for key, value in shared.items()):
        raise ValueError("La referencia M0/M1 con 120 meses debe usar el mismo periodo y supuestos económicos.")
    _verify_attempt(completed, REFERENCE_VARIANT, attempt)

    coverage = {}
    if has_accounts:
        accounts, report = read_result(root, accounts_name)
        expected = {**shared, "decision_policy": DECISION_POLICY, "reference_variant": REFERENCE_VARIANT,
                    "reference_attempt": attempt}
        if any(report.get(key) != value for key, value in expected.items()):
            raise ValueError("Actualiza las cuentas de M1 con la referencia y los costes vigentes.")
        _check_reference_accounts(accounts, matrix)
        coverage[REFERENCE_VARIANT] = (READY_ACCOUNT, "Momentum / Reversión M1 · 120 meses", attempt)

    if has_m2:
        m2, report = read_result(root, m2_name)
        expected = {**shared, "variant": M2_VARIANT, "reference_attempt": attempt}
        if any(report.get(key) != value for key, value in expected.items()):
            raise ValueError("Actualiza las predicciones de M2 con compuestos y su referencia M1.")
        _verify_attempt(completed, M2_VARIANT, report.get("attempt"))
        paired = m2.loc[m2.validation_scheme.eq("walk_forward")].sort_values(KEYS).reset_index(drop=True)
        columns = [*KEYS, "test_year", "label", "probability_m1"]
        ref = reference.rename(columns={"probability_logistic": "probability_m1"})
        try:
            pd.testing.assert_frame_equal(paired[columns], ref.sort_values(KEYS)[columns].reset_index(drop=True),
                                          check_exact=True, check_dtype=False)
        except AssertionError as exc:
            raise ValueError("Las señales cronológicas de M2 deben coincidir con las de M1.") from exc
        if (paired.empty or paired.duplicated(["strategy", "target_period"]).any()
                or not paired.probability_m2.between(0, 1).all()
                or not paired.fit_status_m2.isin(["completed", "reused_m1"]).all()):
            raise ValueError("M2 requiere probabilidades cronológicas completas para simular su cuenta.")
        coverage[M2_VARIANT] = (READY_PREDICTIONS, None, report["attempt"])
    return coverage


def run_overfitting_audit(root: Path, *, include_updated: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verificar el registro y las salidas existentes sin ajustarlas ni recalcular métricas."""
    from tfm.data import read_result

    trials = read_candidate_attempts(root)
    completed = trials.loc[trials.status.eq("completed")]
    specifications = completed.groupby("variant").specification.unique()
    expected = {*SELECTION_ALIASES, *SELECTION_ALIASES.values(), MDA_VARIANT, REFERENCE_VARIANT, M2_VARIANT}
    required = {(variant, rule) for variant in expected for rule in RULES}
    if not required <= set(completed[["variant", "rule"]].itertuples(index=False, name=None)):
        raise ValueError("Faltan experimentos completados en el registro local de desarrollo.")
    if specifications.map(len).gt(1).any():
        raise ValueError("Un identificador del registro contiene configuraciones distintas. Revisa sus parámetros.")
    for alias, variant in SELECTION_ALIASES.items():
        spec = json.loads(specifications[alias][0])
        if (specifications[alias][0] != specifications[variant][0] or not spec.get("columns")
                or not {"target", "model_parameters", "parameters"} <= spec.keys()):
            raise ValueError("La logística de diez variables no coincide con el último bloque registrado.")
    matrix, info = read_result(root, RESULT_NAME)
    coverage = _matrix_coverage(info, completed) | _new_coverage(root, matrix, info, completed)
    updated_path = root / "data/processed" / f"{UPDATED_RETURNS}.parquet"
    if include_updated and updated_path.is_file():
        _, updated = read_result(root, UPDATED_RETURNS)
        updated_policies = {REFERENCE_VARIANT: M1_POLICY, M2_VARIANT: M2_POLICY}
        attempts = {"matrix": info["attempt"]}
        for variant, policy in updated_policies.items():
            if variant not in coverage:
                raise ValueError("Repite el diagnóstico actualizado con las entradas vigentes.")
            attempts[policy] = coverage[variant][2]
        if updated.get("source_attempts") != attempts:
            raise ValueError("Repite el diagnóstico actualizado con las entradas vigentes.")
        coverage.update({variant: (IN_UPDATED, policy, attempts[policy]) for variant, policy in updated_policies.items()})
    trials["configuration"] = trials.variant.replace(SELECTION_ALIASES)

    records = []
    for (rule, variant), rows in trials.groupby(["rule", "configuration"], sort=False):
        finished = rows.loc[rows.status.eq("completed")]
        candidate = rows.loc[rows.variant.eq(variant)].iloc[-1].candidate
        default = CPCV_ONLY if not finished.empty and not finished.chronological.any() else UNCOVERED
        status, policy, attempt = coverage.get(variant, (default, None, None))
        records.append({"rule": rule, "configuration": variant, "candidate": candidate,
                        "ids": " / ".join(sorted(rows.variant.unique())),
                        "sources": " / ".join(sorted(rows.source.unique())), "attempts": len(rows),
                        "completed_attempts": len(finished), "status": status,
                        "months": 480 if status in (IN_MATRIX, IN_UPDATED, READY_ACCOUNT) else 0,
                        "series": policy, "source_attempt": attempt})
    inventory = pd.DataFrame(records).sort_values(["rule", "status", "candidate"], ignore_index=True)
    summary = (inventory.assign(tested=inventory.completed_attempts.gt(0))
               .groupby("rule").agg(recorded=("configuration", "size"), tested=("tested", "sum"),
                                    attempts=("attempts", "sum"), completed_attempts=("completed_attempts", "sum")))
    summary["identifiers"] = trials.groupby("rule").variant.nunique()
    for column, status in (("in_matrix", IN_MATRIX), ("in_updated", IN_UPDATED), ("ready_to_add", READY_ACCOUNT),
                           ("forecast_only", READY_PREDICTIONS), ("cpcv_only", CPCV_ONLY)):
        summary[column] = inventory.status.eq(status).groupby(inventory.rule).sum()
    summary["comparable_accounts"] = summary.in_matrix + summary.in_updated + summary.ready_to_add
    return summary.reset_index(), inventory
