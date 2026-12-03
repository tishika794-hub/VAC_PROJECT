from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .schemas import (
    CausalFinding,
    ChangePoint,
    CollinearPair,
    DailyEntry,
)


def build_lagged_matrix(
    entries: list[DailyEntry],
    feature_names: list[str],
    max_lag: int = 1,
) -> tuple[pd.DataFrame, list[tuple[str, int, str]]]:
    """
    Build a strictly causal time-series design matrix.
    Each candidate is represented as (base_feature, lag, column_name).
    """
    ordered = sorted(entries, key=lambda e: e.date)
    rows: list[dict[str, float | str]] = []
    for idx, entry in enumerate(ordered):
        dt = pd.to_datetime(entry.date)
        row: dict[str, float | str] = {
            "date": entry.date,
            "target": float(entry.target_value),
            "time_idx": float(idx),
            "is_weekend": 1.0 if dt.weekday() >= 5 else 0.0,
        }
        for fname in feature_names:
            row[fname] = float(entry.features.get(fname, np.nan))
        rows.append(row)

    base_df = pd.DataFrame(rows)

    # Impute sparse missing entries with column median (or 0 if entirely empty)
    for fname in feature_names:
        if base_df[fname].isna().all():
            base_df[fname] = 0.0
        else:
            base_df[fname] = base_df[fname].fillna(base_df[fname].median())

    lag_df = pd.DataFrame(
        {
            "date": base_df["date"],
            "target": base_df["target"],
            "time_idx": base_df["time_idx"],
            "is_weekend": base_df["is_weekend"],
        }
    )

    candidates: list[tuple[str, int, str]] = []
    for fname in feature_names:
        for lag in range(0, max_lag + 1):
            col_name = f"{fname}__lag{lag}"
            shifted = base_df[fname].shift(lag)
            lag_df[col_name] = shifted
            candidates.append((fname, lag, col_name))

    lag_df = lag_df.iloc[max_lag:].reset_index(drop=True)

    # Filter out constant or near-constant columns
    valid_candidates: list[tuple[str, int, str]] = []
    for fname, lag, col_name in candidates:
        if lag_df[col_name].std(ddof=0) > 1e-6:
            valid_candidates.append((fname, lag, col_name))

    return lag_df, valid_candidates


def detect_changepoints(
    dates: list[str],
    values: list[float],
    min_segment: int = 7,
    z_threshold: float = 2.15,
    max_changepoints: int = 3,
) -> list[ChangePoint]:
    """
    Detect statistically meaningful baseline shifts using Binary Segmentation
    with Welch t-statistic / mean-shift z-score gating.
    """
    n = len(values)
    if n < 2 * min_segment:
        return []

    arr = np.asarray(values, dtype=float)
    found: list[ChangePoint] = []

    def _find_best_split(start: int, end: int) -> tuple[int, float, float, float, float] | None:
        seg_len = end - start
        if seg_len < 2 * min_segment:
            return None
        best_idx = -1
        best_z = 0.0
        best_before = 0.0
        best_after = 0.0

        for split in range(start + min_segment, end - min_segment + 1):
            left = arr[start:split]
            right = arr[split:end]
            m1, m2 = float(left.mean()), float(right.mean())
            v1 = float(left.var(ddof=1)) if len(left) > 1 else 0.0
            v2 = float(right.var(ddof=1)) if len(right) > 1 else 0.0
            se = math.sqrt(v1 / len(left) + v2 / len(right) + 1e-9)
            z = abs(m2 - m1) / se
            if z > best_z:
                best_z = z
                best_idx = split
                best_before = m1
                best_after = m2

        if best_idx != -1 and best_z >= z_threshold:
            return best_idx, best_before, best_after, best_after - best_before, best_z
        return None

    segments: list[tuple[int, int]] = [(0, n)]
    while segments and len(found) < max_changepoints:
        best_overall = None
        best_seg_idx = -1
        for i, (s, e) in enumerate(segments):
            res = _find_best_split(s, e)
            if res is not None:
                if best_overall is None or res[4] > best_overall[4]:
                    best_overall = res
                    best_seg_idx = i

        if best_overall is None:
            break

        split_idx, m1, m2, delta, z_score = best_overall
        s, e = segments.pop(best_seg_idx)
        segments.append((s, split_idx))
        segments.append((split_idx, e))
        found.append(
            ChangePoint(
                index=split_idx,
                date=dates[split_idx],
                mean_before=round(m1, 2),
                mean_after=round(m2, 2),
                delta=round(delta, 2),
                z_score=round(z_score, 2),
            )
        )

    found.sort(key=lambda cp: cp.index)
    return found


def _cross_fit_residuals(
    Z: np.ndarray,
    target_vec: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """
    Compute out-of-fold residuals using StandardScaler + RidgeCV so small-N
    confounder adjustment does not overfit.
    """
    n = len(target_vec)
    if Z.shape[1] == 0:
        return target_vec - target_vec.mean()

    splits = min(n_splits, max(2, n // 6))
    kf = KFold(n_splits=splits, shuffle=True, random_state=seed)
    preds = np.zeros(n, dtype=float)
    alphas = np.logspace(-2, 3, 20)

    for train_idx, test_idx in kf.split(Z):
        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(Z[train_idx])
        Z_te = scaler.transform(Z[test_idx])
        model = RidgeCV(alphas=alphas)
        model.fit(Z_tr, target_vec[train_idx])
        preds[test_idx] = model.predict(Z_te)

    return target_vec - preds


def estimate_causal_drivers(
    lag_df: pd.DataFrame,
    candidates: list[tuple[str, int, str]],
    feature_labels: dict[str, str],
    higher_is_better: bool = True,
    n_bootstrap: int = 250,
    n_perm: int = 500,
    seed: int = 42,
) -> list[CausalFinding]:
    """
    Run Double/Debiased ML (cross-fitted orthogonalized partial regression)
    alongside naive Pearson correlation to surface spurious vs. causal drivers.
    """
    rng = np.random.default_rng(seed)
    y = lag_df["target"].to_numpy(dtype=float)
    n = len(y)

    if n < 12:
        return []

    all_candidate_cols = {c[2]: (c[0], c[1]) for c in candidates}
    findings: list[CausalFinding] = []

    for base_feat, lag, col_name in candidates:
        x_raw = lag_df[col_name].to_numpy(dtype=float)
        x_std_val = float(x_raw.std(ddof=0))
        if x_std_val < 1e-6:
            continue

        # Standardize treatment X so partial_effect = change in target per +1 SD of habit
        x = (x_raw - x_raw.mean()) / x_std_val

        # Naive correlation (what naive dashboards show)
        naive_r, naive_p = stats.pearsonr(x_raw, y)
        if np.isnan(naive_r):
            naive_r, naive_p = 0.0, 1.0

        # Causal confounder selection:
        # Exclude the treatment's own lags; for lag=1, only control for prior-day (lag>=1)
        # covariates + deterministic calendar/trend controls to avoid mediator bias.
        confounder_cols: list[str] = ["time_idx", "is_weekend"]
        for other_col, (other_base, other_lag) in all_candidate_cols.items():
            if other_base == base_feat:
                continue
            if lag == 0:
                confounder_cols.append(other_col)
            else:
                if other_lag >= lag:
                    confounder_cols.append(other_col)

        Z = lag_df[confounder_cols].to_numpy(dtype=float)

        y_res = _cross_fit_residuals(Z, y, seed=seed)
        x_res = _cross_fit_residuals(Z, x, seed=seed + 1)

        denom = float(np.dot(x_res, x_res))
        if denom < 1e-8:
            # Treatment is almost completely collinear with confounders
            partial_effect = 0.0
            se = 0.0
            ci_low, ci_high = 0.0, 0.0
            perm_p = 1.0
        else:
            partial_effect = float(np.dot(x_res, y_res) / denom)

            # Bootstrap 95% CI on orthogonalized residuals
            boot_vals = np.empty(n_bootstrap, dtype=float)
            for b in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                xb = x_res[idx]
                yb = y_res[idx]
                db = float(np.dot(xb, xb))
                boot_vals[b] = float(np.dot(xb, yb) / db) if db > 1e-8 else 0.0

            se = float(boot_vals.std(ddof=1))
            ci_low = float(np.percentile(boot_vals, 2.5))
            ci_high = float(np.percentile(boot_vals, 97.5))

            # Freedman-Lane style residual permutation test (non-parametric p-value)
            abs_obs = abs(partial_effect)
            exceed = 0
            for _ in range(n_perm):
                x_perm = rng.permutation(x_res)
                d_perm = float(np.dot(x_perm, x_perm))
                eff_perm = float(np.dot(x_perm, y_res) / d_perm) if d_perm > 1e-8 else 0.0
                if abs(eff_perm) >= abs_obs:
                    exceed += 1
            perm_p = float((exceed + 1) / (n_perm + 1))

        label = feature_labels.get(base_feat, base_feat.replace("_", " ").title())
        findings.append(
            CausalFinding(
                feature=base_feat,
                label=label,
                lag=lag,
                naive_corr=round(float(naive_r), 3),
                naive_p_value=round(float(naive_p), 4),
                partial_effect=round(partial_effect, 3),
                std_error=round(se, 3),
                ci_low=round(ci_low, 3),
                ci_high=round(ci_high, 3),
                p_value=round(perm_p, 4),
                q_value_fdr=round(perm_p, 4),
                status="rejected_noise",
                explained_by=[],
                interpretation="",
            )
        )

    return findings


def apply_bh_fdr(findings: list[CausalFinding], alpha: float = 0.10) -> list[CausalFinding]:
    """
    Benjamini-Hochberg step-up False Discovery Rate control across all
    (feature, lag) tests. Prevents random daily noise from passing as causal.
    """
    m = len(findings)
    if m == 0:
        return []

    indexed = sorted(enumerate(findings), key=lambda pair: pair[1].p_value)
    q_values = [1.0] * m
    running_min = 1.0

    for rank_rev in range(m - 1, -1, -1):
        orig_idx, finding = indexed[rank_rev]
        rank = rank_rev + 1
        bh_val = (finding.p_value * m) / rank
        running_min = min(running_min, bh_val)
        q_values[orig_idx] = min(1.0, round(running_min, 4))

    for i, f in enumerate(findings):
        f.q_value_fdr = q_values[i]
        if f.q_value_fdr <= alpha and abs(f.partial_effect) > 0.08:
            f.status = "confirmed"
        else:
            f.status = "rejected_noise"

    return findings


def audit_confounding_and_collinearity(
    lag_df: pd.DataFrame,
    findings: list[CausalFinding],
    feature_labels: dict[str, str],
    target_name: str,
    higher_is_better: bool = True,
) -> tuple[list[CausalFinding], list[CollinearPair]]:
    """
    1. Detect habits that fooled naive correlation (|naive_r| >= 0.25, naive_p < 0.05)
       but collapsed after confounder adjustment -> mark as 'confounded' and identify
       the driving confounder(s).
    2. Detect strongly collinear pairs (|r| >= 0.62) where an N=1 crossover micro-trial
       is needed to disentangle them.
    """
    # Map finding by (feature, lag)
    y = lag_df["target"].to_numpy(dtype=float)

    # Compute correlation of every lag0/lag1 feature with y and with each other
    lag_cols = [f"{f.feature}__lag{f.lag}" for f in findings if f"{f.feature}__lag{f.lag}" in lag_df.columns]

    for f in findings:
        col_f = f"{f.feature}__lag{f.lag}"
        if f.status == "confirmed":
            direction = "increases" if f.partial_effect > 0 else "decreases"
            quality = (
                "beneficial"
                if (f.partial_effect > 0 and higher_is_better)
                or (f.partial_effect < 0 and not higher_is_better)
                else "harmful"
            )
            lag_txt = "same day" if f.lag == 0 else f"{f.lag} day later"
            f.interpretation = (
                f"Robust causal signal ({quality}): +1 SD in {f.label} {direction} "
                f"{target_name} by {abs(f.partial_effect):.2f} units ({lag_txt}), "
                f"surviving confounder control & FDR (q={f.q_value_fdr:.3f})."
            )
        elif abs(f.naive_corr) >= 0.24 and f.naive_p_value < 0.06:
            # Find which confirmed or strong covariate correlates with both this feature and Y
            explainers: list[str] = []
            if col_f in lag_df.columns:
                xf = lag_df[col_f].to_numpy(dtype=float)
                for other in findings:
                    if other.feature == f.feature:
                        continue
                    col_o = f"{other.feature}__lag{other.lag}"
                    if col_o not in lag_df.columns:
                        continue
                    xo = lag_df[col_o].to_numpy(dtype=float)
                    r_xo, _ = stats.pearsonr(xf, xo)
                    if not np.isnan(r_xo) and abs(r_xo) >= 0.35 and (
                        other.status == "confirmed" or abs(other.partial_effect) > abs(f.partial_effect) * 1.4
                    ):
                        explainers.append(other.label)

                # Also check weekend confounding
                r_wk, _ = stats.pearsonr(xf, lag_df["is_weekend"].to_numpy(dtype=float))
                r_y_wk, _ = stats.pearsonr(y, lag_df["is_weekend"].to_numpy(dtype=float))
                if not np.isnan(r_wk) and not np.isnan(r_y_wk) and abs(r_wk) >= 0.35 and abs(r_y_wk) >= 0.25:
                    explainers.append("Weekend Schedule")

            f.status = "confounded"
            f.explained_by = explainers[:2] if explainers else ["Shared Lifestyle Confounders"]
            by_str = " & ".join(f.explained_by)
            f.interpretation = (
                f"Naive trap! Raw correlation looked significant (r={f.naive_corr:+.2f}, "
                f"p={f.naive_p_value:.3f}), but partial effect vanished (β={f.partial_effect:+.2f}, "
                f"q={f.q_value_fdr:.2f}) once {by_str} was controlled."
            )
        else:
            f.status = "rejected_noise"
            f.interpretation = (
                f"No reliable causal signal after confounder adjustment and FDR gating "
                f"(β={f.partial_effect:+.2f}, q={f.q_value_fdr:.2f})."
            )

    # Collinearity check among lag-0 features
    lag0_features = sorted({f.feature for f in findings if f.lag == 0})
    collinear_pairs: list[CollinearPair] = []
    seen_pairs: set[tuple[str, str]] = set()

    for i in range(len(lag0_features)):
        for j in range(i + 1, len(lag0_features)):
            fa, fb = lag0_features[i], lag0_features[j]
            ca, cb = f"{fa}__lag0", f"{fb}__lag0"
            if ca not in lag_df.columns or cb not in lag_df.columns:
                continue
            r_ab, _ = stats.pearsonr(lag_df[ca], lag_df[cb])
            if np.isnan(r_ab) or abs(r_ab) < 0.62:
                continue

            fa_obj = next((f for f in findings if f.feature == fa and f.lag == 0), None)
            fb_obj = next((f for f in findings if f.feature == fb and f.lag == 0), None)
            if not fa_obj or not fb_obj:
                continue

            # If DML already cleanly separated a confirmed driver from a confounded decoy,
            # do not re-label the confounded trap as collinear ambiguity.
            fa_confirmed = fa_obj.status == "confirmed"
            fb_confirmed = fb_obj.status == "confirmed"
            if fa_confirmed and fb_confirmed:
                continue
            if (fa_confirmed and fb_obj.status == "confounded") or (fb_confirmed and fa_obj.status == "confounded"):
                continue
            if abs(fa_obj.naive_corr) < 0.25 or abs(fb_obj.naive_corr) < 0.25:
                continue

            pair_key = (fa, fb)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            la = feature_labels.get(fa, fa.replace("_", " ").title())
            lb = feature_labels.get(fb, fb.replace("_", " ").title())
            collinear_pairs.append(
                CollinearPair(
                    feature_a=fa,
                    label_a=la,
                    feature_b=fb,
                    label_b=lb,
                    correlation=round(float(r_ab), 3),
                    reason=(
                        f"{la} and {lb} co-occur strongly (r={r_ab:+.2f}), creating collinearity "
                        f"that observational regression cannot cleanly separate without an intervention."
                    ),
                )
            )

            # Mark ambiguous if neither reached clear confirmed separation due to collinearity
            for f in findings:
                if f.feature in (fa, fb) and f.lag == 0 and f.status != "confirmed" and abs(f.naive_corr) >= 0.30:
                    f.status = "collinear_ambiguous"
                    f.interpretation = (
                        f"Entangled with {lb if f.feature == fa else la} (r={r_ab:+.2f}). "
                        f"Run a short N=1 crossover micro-trial to isolate which one truly drives {target_name}."
                    )

    # Sort findings: confirmed first, then collinear_ambiguous, then confounded, then noise
    priority = {
        "confirmed": 0,
        "collinear_ambiguous": 1,
        "confounded": 2,
        "rejected_noise": 3,
        "insufficient_data": 4,
    }
    findings.sort(key=lambda f: (priority.get(f.status, 9), f.q_value_fdr, -abs(f.partial_effect)))
    collinear_pairs.sort(key=lambda p: -abs(p.correlation))

    return findings, collinear_pairs


def simulate_counterfactual(
    entries: list[DailyEntry],
    feature_names: list[str],
    feature_labels: dict[str, str],
    proposed_changes: dict[str, float],
    baseline_window: int = 7,
) -> dict[str, object]:
    """
    Counterfactual What-If ML simulator.
    Fits a regularized RidgeCV outcome model over all tracked habits (t and t-1)
    and estimates how the target score shifts when proposed_changes are applied
    to the user's recent baseline habits.
    """
    if len(entries) < 10 or not feature_names:
        return {
            "ok": False,
            "error": "At least 10 logged days are required for counterfactual simulation.",
        }

    lag_df, candidates = build_lagged_matrix(entries, feature_names, max_lag=1)
    if len(lag_df) < 8 or not candidates:
        return {"ok": False, "error": "Insufficient valid feature variance to simulate."}

    feature_cols = [c[2] for c in candidates]
    X = lag_df[feature_cols].to_numpy(dtype=float)
    y = lag_df["target"].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = RidgeCV(alphas=np.logspace(-2, 3, 20))
    model.fit(X_scaled, y)

    recent_slice = lag_df.tail(min(baseline_window, len(lag_df)))
    baseline_vec = recent_slice[feature_cols].mean(axis=0).to_numpy(dtype=float)
    counterfactual_vec = baseline_vec.copy()

    applied_changes: list[dict[str, object]] = []
    col_index = {col: idx for idx, col in enumerate(feature_cols)}

    for feat_key, new_val in proposed_changes.items():
        changed_any = False
        old_display = None
        for lag in (0, 1):
            col_name = f"{feat_key}__lag{lag}"
            if col_name in col_index:
                idx = col_index[col_name]
                if lag == 0:
                    old_display = float(baseline_vec[idx])
                elif old_display is None:
                    old_display = float(baseline_vec[idx])
                counterfactual_vec[idx] = float(new_val)
                changed_any = True
        if changed_any:
            applied_changes.append(
                {
                    "feature": feat_key,
                    "label": feature_labels.get(feat_key, feat_key.replace("_", " ").title()),
                    "from_baseline": round(old_display if old_display is not None else 0.0, 2),
                    "to_target": round(float(new_val), 2),
                }
            )

    base_pred = float(model.predict(scaler.transform(baseline_vec.reshape(1, -1)))[0])
    cf_pred = float(model.predict(scaler.transform(counterfactual_vec.reshape(1, -1)))[0])
    delta = cf_pred - base_pred

    return {
        "ok": True,
        "baseline_days": int(len(recent_slice)),
        "baseline_predicted": round(base_pred, 2),
        "counterfactual_predicted": round(cf_pred, 2),
        "expected_delta": round(delta, 2),
        "applied_changes": applied_changes,
        "model_r2": round(float(model.score(X_scaled, y)), 3),
    }
