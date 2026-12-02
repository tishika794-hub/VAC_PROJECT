from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from scipy import stats

from backend.ml_engine import (
    apply_bh_fdr,
    audit_confounding_and_collinearity,
    build_lagged_matrix,
    estimate_causal_drivers,
)
from backend.schemas import BenchmarkSummary, BenchmarkTrialResult, DailyEntry


def generate_synthetic_causal_trial(
    trial_id: int,
    n_days: int = 50,
) -> tuple[list[DailyEntry], list[str], list[str], dict[str, str]]:
    """
    Generate a ground-truth N=1 personal timeline with:
    - 1 true same-day causal driver (true_direct)
    - 1 true lag-1 causal driver (true_lag1)
    - 1 confounder Z that drives BOTH Y and a spurious decoy habit X_confounded
    - 2 pure random noise habits (noise_a, noise_b)
    """
    rng = np.random.default_rng(1000 + trial_id)
    start = datetime(2026, 1, 1)

    feature_labels = {
        "true_direct": "True Direct Habit",
        "true_lag1": "True Prior-Day Habit",
        "confounder_z": "Underlying Confounder",
        "decoy_confounded": "Confounded Decoy Habit",
        "noise_a": "Random Noise A",
        "noise_b": "Random Noise B",
    }

    entries: list[DailyEntry] = []
    prev_lag1 = 0.0

    for i in range(n_days):
        dt = start + timedelta(days=i)
        z = float(rng.normal(0, 1))
        x_direct = float(rng.normal(0, 1))
        x_lag1 = float(rng.normal(0, 1))

        # Decoy is strongly caused by confounder Z (zero true effect on Y!)
        decoy = float(1.4 * z + rng.normal(0, 0.45))

        noise_a = float(rng.normal(0, 1))
        noise_b = float(rng.normal(0, 1))

        y = (
            6.0
            + 1.05 * x_direct
            - 0.95 * prev_lag1
            + 1.25 * z
            + rng.normal(0, 0.55)
        )

        entries.append(
            DailyEntry(
                date=dt.strftime("%Y-%m-%d"),
                raw_note="",
                target_value=float(y),
                features={
                    "true_direct": x_direct,
                    "true_lag1": x_lag1,
                    "confounder_z": z,
                    "decoy_confounded": decoy,
                    "noise_a": noise_a,
                    "noise_b": noise_b,
                },
            )
        )
        prev_lag1 = x_lag1

    true_causes = ["true_direct@lag0", "true_lag1@lag1", "confounder_z@lag0"]
    confounded_decoys = ["decoy_confounded@lag0"]
    return entries, true_causes, confounded_decoys, feature_labels


def run_synthetic_benchmark(n_trials: int = 15, n_days: int = 50) -> BenchmarkSummary:
    trials_out: list[BenchmarkTrialResult] = []

    naive_tp = 0
    naive_fp = 0
    naive_fn = 0
    naive_traps = 0

    agent_tp = 0
    agent_fp = 0
    agent_fn = 0
    agent_rejected = 0

    for t in range(n_trials):
        entries, true_causes, decoys, labels = generate_synthetic_causal_trial(t, n_days=n_days)
        lag_df, candidates = build_lagged_matrix(entries, list(labels.keys()), max_lag=1)

        # 1. Naive Pearson Baseline (p < 0.05)
        y = lag_df["target"].to_numpy(dtype=float)
        naive_detected: list[str] = []
        for fname, lag, col in candidates:
            r, p = stats.pearsonr(lag_df[col].to_numpy(dtype=float), y)
            if not np.isnan(r) and p < 0.05 and abs(r) >= 0.25:
                naive_detected.append(f"{fname}@{f'lag{lag}'}")

        # 2. Debiased Causal Agent (DML + BH-FDR)
        raw_findings = estimate_causal_drivers(
            lag_df, candidates, labels, n_bootstrap=80, n_perm=180, seed=42 + t
        )
        fdr_findings = apply_bh_fdr(raw_findings, alpha=0.10)
        audited, _ = audit_confounding_and_collinearity(lag_df, fdr_findings, labels, "Outcome")
        agent_detected = [f"{f.feature}@lag{f.lag}" for f in audited if f.status == "confirmed"]

        true_set = set(true_causes)
        decoy_set = set(decoys)

        n_set = set(naive_detected)
        a_set = set(agent_detected)

        naive_tp += len(n_set & true_set)
        naive_fp += len(n_set - true_set)
        naive_fn += len(true_set - n_set)

        agent_tp += len(a_set & true_set)
        agent_fp += len(a_set - true_set)
        agent_fn += len(true_set - a_set)

        fooled_naive = bool(decoy_set & n_set)
        rejected_agent = not bool(decoy_set & a_set)
        if fooled_naive:
            naive_traps += 1
        if rejected_agent:
            agent_rejected += 1

        trials_out.append(
            BenchmarkTrialResult(
                trial_id=t + 1,
                n_days=n_days,
                true_causes=true_causes,
                confounders=decoys,
                naive_detected=sorted(naive_detected),
                agent_detected=sorted(agent_detected),
                naive_false_positives=len(n_set - true_set),
                agent_false_positives=len(a_set - true_set),
                confounder_fooled_naive=fooled_naive,
                confounder_rejected_agent=rejected_agent,
            )
        )

    naive_recall = naive_tp / max(1, naive_tp + naive_fn)
    naive_fdr = naive_fp / max(1, naive_tp + naive_fp)
    agent_recall = agent_tp / max(1, agent_tp + agent_fn)
    agent_fdr = agent_fp / max(1, agent_tp + agent_fp)

    return BenchmarkSummary(
        n_trials=n_trials,
        naive_recall=round(naive_recall, 3),
        naive_fdr=round(naive_fdr, 3),
        naive_confounder_trap_rate=round(naive_traps / n_trials, 3),
        agent_recall=round(agent_recall, 3),
        agent_fdr=round(agent_fdr, 3),
        agent_confounder_rejection_rate=round(agent_rejected / n_trials, 3),
        trials=trials_out,
    )


if __name__ == "__main__":
    summary = run_synthetic_benchmark(n_trials=15, n_days=50)
    print("=== N=1 Causal Discovery Benchmark (15 Synthetic Ground-Truth Trials) ===")
    print(f"Naive Pearson (p<0.05) -> Recall: {summary.naive_recall:.1%}, FDR: {summary.naive_fdr:.1%}, Confounder Trap Rate: {summary.naive_confounder_trap_rate:.1%}")
    print(f"Debiased Causal Agent  -> Recall: {summary.agent_recall:.1%}, FDR: {summary.agent_fdr:.1%}, Confounder Rejection: {summary.agent_confounder_rejection_rate:.1%}")
