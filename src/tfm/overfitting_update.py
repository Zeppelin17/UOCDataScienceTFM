"""Ampliar el diagnóstico de sobreajuste con las cuentas del protocolo de 120 meses."""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tfm.economic_validation import TEST_INTERVAL
from tfm.economics import ACCOUNT_LABELS, DECISION_POLICY, REFERENCE_ECONOMIC_RESULTS, build_economic_decisions
from tfm.m1_families import ECONOMIC_RESULTS as FAMILY_ACCOUNTS, VARIANTS as FAMILY_VARIANTS
from tfm.overfitting import DSR_THRESHOLD, PBO_BLOCKS, audited_dsr, combinatorial_pbo
from tfm.overfitting_audit import FAMILY_ADDITIONS, IN_MATRIX, READY_ACCOUNT, READY_PREDICTIONS, run_overfitting_audit
from tfm.regime_m2 import RESULT_NAMES as M2_RESULTS, VARIANT as M2_VARIANT
from tfm.regime_reference import REFERENCE_VARIANT
from tfm.screening import RULES
from tfm.selection_returns import (AUDITED_FILTERS, FAMILY_POLICIES, FILTERS, M1_POLICY, M2_POLICY,
                                   RESULT_NAME as SELECTION_RETURNS, UPDATED_FILTERS, UPDATED_RETURNS,
                                   validate_selection_returns)
from tfm.simulation import simulate_baselines, summarize_baselines


UPDATED_RESULTS = ("development_audited_economics", UPDATED_RETURNS, "development_audited_dsr",
                   "development_audited_pbo", "development_audited_pbo_splits")


def extend_selection_returns(matrix: pd.DataFrame, reference: pd.DataFrame, predictions: pd.DataFrame,
                             signals: pd.DataFrame, components: pd.DataFrame, parameters: dict) -> tuple:
    """Construir la cuenta continua de M2 y conservar los retornos ya publicados."""
    decisions = build_economic_decisions(signals, predictions, model_probabilities={"M2": "probability_m2"})
    filtered = signals.copy()
    for rule in RULES:
        filtered[f"{rule}_signal"] = decisions.loc[decisions.rule.eq(rule), "filtered_signal"].to_numpy()
    m2 = simulate_baselines(components, filtered, parameters, strategies=RULES)
    m2["strategy"] += "_m2"
    m1 = reference.loc[reference.strategy.isin([f"{rule}_m1" for rule in RULES])]
    accounts = pd.concat([m1, m2], ignore_index=True)
    names = [f"{rule}_{model}" for rule in RULES for model in ("m1", "m2")]
    labels = {name: ACCOUNT_LABELS[name] for name in names}
    metrics = pd.DataFrame(summarize_baselines(accounts, parameters, strategies=labels))
    months_in_market = accounts.assign(active=accounts.position.ne(0)).groupby("strategy").active.sum()
    metrics["months_in_market"] = metrics.strategy.map(months_in_market)
    metrics["rule"] = metrics.strategy.str.rsplit("_", n=1).str[0]
    metrics["policy"] = metrics.strategy.str.rsplit("_", n=1).str[-1].map({"m1": M1_POLICY, "m2": M2_POLICY})

    returns = []
    for rule in RULES:
        for model, policy in (("m1", M1_POLICY), ("m2", M2_POLICY)):
            rows = accounts.loc[accounts.strategy.eq(f"{rule}_{model}"), ["period", "net_return", "rf_return"]]
            returns.append(rows.assign(rule=rule, policy=policy, role="candidate"))
    updated = pd.concat([matrix, *returns], ignore_index=True)
    validate_selection_returns(updated, filters=UPDATED_FILTERS)
    return updated, metrics


def run_updated_overfitting(root: Path) -> tuple[dict, dict]:
    from tfm.data import read_result

    audit, inventory = run_overfitting_audit(root, include_updated=False)
    summary = audit.set_index("rule")
    origins = inventory.set_index(["rule", "configuration"])
    additions = {REFERENCE_VARIANT: READY_ACCOUNT, M2_VARIANT: READY_PREDICTIONS,
                 **dict.fromkeys(FAMILY_ADDITIONS, READY_ACCOUNT)}
    for variant, status in additions.items():
        coverage = inventory.loc[inventory.configuration.eq(variant)]
        if set(coverage.rule) != set(RULES) or not coverage.status.eq(status).all():
            raise ValueError("Prepara las cuentas de M1 y de las familias en el cuaderno 06 y las predicciones de M2 del 05.")

    matrix, previous = read_result(root, SELECTION_RETURNS)
    accounts, account_report = read_result(root, REFERENCE_ECONOMIC_RESULTS[1])
    forecasts, m2_report = read_result(root, M2_RESULTS[0])
    family_accounts, family_report = read_result(root, FAMILY_ACCOUNTS[0])
    policies = {REFERENCE_VARIANT: M1_POLICY, M2_VARIANT: M2_POLICY, **FAMILY_ADDITIONS}
    attempts = {REFERENCE_VARIANT: account_report["reference_attempt"], M2_VARIANT: m2_report["attempt"],
                **{variant: family_report["variant_attempts"][model] for model, variant in FAMILY_VARIANTS.items()}}
    for variant, attempt in attempts.items():
        if not origins.xs(variant, level="configuration").source_attempt.eq(attempt).all():
            raise ValueError("Las salidas han cambiado durante la auditoría. Repite la celda.")
    signals, _ = read_result(root, "shiller_signals")
    components, _ = read_result(root, "monthly_return_components")
    signals = signals.loc[signals.target_period.between(*TEST_INTERVAL)].reset_index(drop=True)
    components = components.loc[components.period.between(*TEST_INTERVAL)].reset_index(drop=True)
    walk = forecasts.loc[forecasts.validation_scheme.eq("walk_forward")]
    returns, economics = extend_selection_returns(matrix, accounts, walk, signals, components, previous["parameters"])
    fields = ["period", "net_return", "rf_return"]
    rows = [family_accounts.loc[family_accounts.strategy.eq(f"{rule}_{model.lower()}"), fields]
            .assign(rule=rule, policy=policy, role="candidate")
            for rule in RULES for model, policy in FAMILY_POLICIES.items()]
    returns = pd.concat([returns, *rows], ignore_index=True)
    validate_selection_returns(returns, filters=AUDITED_FILTERS)

    dsr, pbo, splits = [], [], []
    for rule in RULES:
        rows = returns.loc[returns.rule.eq(rule) & returns.role.eq("candidate")]
        net = rows.pivot(index="period", columns="policy", values="net_return").loc[:, list(AUDITED_FILTERS)]
        excess = net.sub(rows.drop_duplicates("period").set_index("period").rf_return, axis=0)
        registered = int(summary.loc[rule, "tested"])
        dsr.append(audited_dsr(net, excess, registered_trials=registered).assign(rule=rule))
        previous_pbo, _ = combinatorial_pbo(excess.loc[:, list(FILTERS)])
        prior_120_pbo, _ = combinatorial_pbo(excess.loc[:, list(UPDATED_FILTERS)])
        updated_pbo, detail = combinatorial_pbo(excess)
        pbo.extend([{"rule": rule, "universe": "previous", **previous_pbo},
                    {"rule": rule, "universe": "before_families", **prior_120_pbo},
                    {"rule": rule, "universe": "updated", **updated_pbo}])
        splits.append(detail.assign(rule=rule))
    uncovered = inventory.loc[~inventory.status.isin([IN_MATRIX, READY_ACCOUNT, READY_PREDICTIONS])]
    tables = (economics, returns, pd.concat(dsr, ignore_index=True), pd.DataFrame(pbo),
              pd.concat(splits, ignore_index=True))
    report = {"attempt": datetime.now(timezone.utc).isoformat(), "test_interval": TEST_INTERVAL,
              "source_attempts": {"matrix": previous["attempt"],
                                  **{policy: attempts[variant] for variant, policy in policies.items()}},
              "family_accounts_attempt": family_report["attempt"],
              "parameters": previous["parameters"], "decision_policy": DECISION_POLICY, "filters": list(AUDITED_FILTERS),
              "registered_configurations": summary.tested.to_dict(),
              "configurations_without_accounts": uncovered[["rule", "configuration", "status"]].to_dict("records"),
              "dsr_threshold": DSR_THRESHOLD, "correlation_basis": "net_monthly_return",
              "sharpe_variance": "sample_variance_monthly_excess_sharpes_for_available_accounts",
              "pbo_blocks": PBO_BLOCKS, "pbo_event": "below_median",
              "protocol": "docs/dsr_pbo.md#ampliación-a-las-otras-familias-con-120-meses"}
    return dict(zip(UPDATED_RESULTS, tables, strict=True)), report
