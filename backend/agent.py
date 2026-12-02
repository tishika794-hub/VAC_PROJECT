from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta
from typing import AsyncGenerator

import httpx

from .ml_engine import (
    apply_bh_fdr,
    audit_confounding_and_collinearity,
    build_lagged_matrix,
    detect_changepoints,
    estimate_causal_drivers,
)
from .schemas import (
    AgentStepEvent,
    CausalFinding,
    ChangePoint,
    CollinearPair,
    DailyEntry,
    InvestigationReport,
    MicroExperiment,
    SubjectSummary,
)


def _design_crossover_trial(
    subject: SubjectSummary,
    pair: CollinearPair,
    start_date: str | None = None,
) -> MicroExperiment:
    """
    Create a 6-day randomized alternating N=1 crossover micro-trial
    to break collinearity between two entangled habits.
    """
    base_dt = datetime.strptime(start_date, "%Y-%m-%d") if start_date else datetime.now()
    # Counterbalanced ABBAAB schedule reduces time-trend bias
    arms = ["A_only", "B_only", "B_only", "A_only", "A_only", "B_only"]
    schedule: list[dict[str, str]] = []

    for offset, arm in enumerate(arms, start=1):
        day_str = (base_dt + timedelta(days=offset)).strftime("%Y-%m-%d")
        if arm == "A_only":
            instruction = f"Apply/Allow '{pair.label_a}' ONLY — keep '{pair.label_b}' at baseline/off."
            arm_label = f"{pair.label_a} Isolated"
        else:
            instruction = f"Apply/Allow '{pair.label_b}' ONLY — keep '{pair.label_a}' at baseline/off."
            arm_label = f"{pair.label_b} Isolated"
        schedule.append(
            {
                "day": f"Day {offset}",
                "date": day_str,
                "arm": arm_label,
                "instruction": instruction,
            }
        )

    return MicroExperiment(
        id=f"exp_{uuid.uuid4().hex[:8]}",
        subject_id=subject.id,
        title=f"Disentangle {pair.label_a} vs. {pair.label_b}",
        hypothesis=(
            f"Because {pair.label_a} and {pair.label_b} co-occurred (r={pair.correlation:+.2f}), "
            f"an alternating ABBAAB crossover over 6 days will reveal which one independently shifts {subject.target_name}."
        ),
        variable_a=pair.label_a,
        variable_b=pair.label_b,
        schedule=schedule,
        status="proposed",
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
    )


def _deterministic_summary(
    subject: SubjectSummary,
    n_days: int,
    power_status: str,
    findings: list[CausalFinding],
    changepoints: list[ChangePoint],
    collinear_pairs: list[CollinearPair],
    experiment: MicroExperiment | None,
) -> str:
    if power_status == "insufficient":
        return (
            f"Statistical power gate triggered: only {n_days} days logged for {subject.name}. "
            f"At least 14 days are required before running confounder-adjusted causal attribution to avoid overfitting noise."
        )

    confirmed = [f for f in findings if f.status == "confirmed"]
    confounded = [f for f in findings if f.status == "confounded"]

    parts: list[str] = []
    if confirmed:
        top = confirmed[0]
        lag_phrase = "same-day" if top.lag == 0 else f"t-{top.lag}d lagged"
        parts.append(
            f"Primary verified driver of {subject.target_name}: {top.label} ({lag_phrase}, "
            f"partial effect {top.partial_effect:+.2f}, FDR q={top.q_value_fdr:.3f})."
        )
        if len(confirmed) > 1:
            others = ", ".join(f"{f.label} ({f.partial_effect:+.2f})" for f in confirmed[1:3])
            parts.append(f"Secondary confirmed signals: {others}.")
    else:
        parts.append(
            f"No single habit passed strict Benjamini-Hochberg FDR gating (q <= 0.10) across {n_days} days yet."
        )

    if confounded:
        traps = ", ".join(
            f"{f.label} (naive r={f.naive_corr:+.2f} -> explained by {', '.join(f.explained_by)})"
            for f in confounded[:2]
        )
        parts.append(f"Confounder traps rejected: {traps}.")

    if changepoints:
        cp = changepoints[-1]
        parts.append(
            f"Regime shift detected on {cp.date}: baseline moved from {cp.mean_before} to {cp.mean_after} ({cp.delta:+.2f})."
        )

    if experiment and collinear_pairs:
        parts.append(
            f"Collinearity alert: {collinear_pairs[0].label_a} and {collinear_pairs[0].label_b} move together "
            f"(r={collinear_pairs[0].correlation:+.2f}). Proposed a 6-day ABBAAB crossover trial to separate them."
        )

    return " ".join(parts)


async def _llm_synthesize_summary(
    fallback: str,
    subject: SubjectSummary,
    findings: list[CausalFinding],
    changepoints: list[ChangePoint],
    collinear_pairs: list[CollinearPair],
    api_key: str | None = None,
) -> tuple[str, bool]:
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        return fallback, False

    compact_findings = [
        {
            "label": f.label,
            "lag": f.lag,
            "naive_corr": f.naive_corr,
            "partial_effect": f.partial_effect,
            "q_value_fdr": f.q_value_fdr,
            "status": f.status,
            "explained_by": f.explained_by,
        }
        for f in findings[:8]
    ]
    prompt = (
        "You are an expert biostatistician & N=1 causal scientist. Write a concise 3-4 sentence "
        "plain-English scientific brief summarizing ONLY the verified metrics below. "
        "Do not invent any numbers or claims outside the JSON.\n"
        f"Subject: {subject.name} | Target: {subject.target_name} (higher_is_better={subject.higher_is_better})\n"
        f"Findings: {json.dumps(compact_findings)}\n"
        f"ChangePoints: {json.dumps([cp.model_dump() for cp in changepoints])}\n"
        f"CollinearPairs: {json.dumps([p.model_dump() for p in collinear_pairs])}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.2}},
            )
            resp.raise_for_status()
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            return (text or fallback), bool(text)
    except Exception:
        return fallback, False


async def run_investigation_stream(
    subject: SubjectSummary,
    entries: list[DailyEntry],
    api_key: str | None = None,
) -> AsyncGenerator[tuple[AgentStepEvent, InvestigationReport | None], None]:
    """
    Stateful multi-step agent loop executing deterministic ML & causal tools
    while emitting observable AgentStepEvent updates.
    """
    ordered = sorted(entries, key=lambda e: e.date)
    n_days = len(ordered)
    trace: list[AgentStepEvent] = []

    # Step 1: Statistical Power & Sample Gate
    if n_days < 14:
        power_status = "insufficient"
    elif n_days < 30:
        power_status = "moderate"
    else:
        power_status = "adequate"

    step1 = AgentStepEvent(
        step=1,
        tool="check_statistical_power",
        title="Statistical Power & Sample Gate",
        status="warning" if power_status == "insufficient" else "completed",
        summary=(
            f"Inspected {n_days} chronological observations for '{subject.target_name}'. "
            f"Power status: {power_status.upper()}."
        ),
        metrics={"n_days": n_days, "power_status": power_status, "min_required": 14},
    )
    trace.append(step1)
    yield step1, None

    dates = [e.date for e in ordered]
    values = [e.target_value for e in ordered]
    changepoints = detect_changepoints(dates, values)

    step2 = AgentStepEvent(
        step=2,
        tool="detect_regime_shifts",
        title="Binary Segmentation Change-Point Scan",
        status="completed",
        summary=(
            f"Detected {len(changepoints)} statistically significant baseline shift(s) "
            + (f"(latest on {changepoints[-1].date}, Δ={changepoints[-1].delta:+.2f})." if changepoints else "(stable baseline).")
        ),
        metrics={"changepoints_found": len(changepoints)},
    )
    trace.append(step2)
    yield step2, None

    if power_status == "insufficient":
        summary = _deterministic_summary(subject, n_days, power_status, [], changepoints, [], None)
        report = InvestigationReport(
            subject_id=subject.id,
            n_days=n_days,
            power_status=power_status,
            target_name=subject.target_name,
            higher_is_better=subject.higher_is_better,
            findings=[],
            changepoints=changepoints,
            collinear_pairs=[],
            proposed_experiment=None,
            executive_summary=summary,
            agent_trace=trace,
            analysis_mode="statistical_agent",
        )
        yield step2, report
        return

    # Step 3: Build Strictly Causal Lag Matrix & Run Cross-Fitted DML
    feature_names = list(subject.feature_labels.keys())
    if not feature_names and ordered:
        feature_names = sorted({k for e in ordered for k in e.features.keys()})

    lag_df, candidates = build_lagged_matrix(ordered, feature_names, max_lag=1)
    raw_findings = estimate_causal_drivers(
        lag_df=lag_df,
        candidates=candidates,
        feature_labels=subject.feature_labels,
        higher_is_better=subject.higher_is_better,
    )

    step3 = AgentStepEvent(
        step=3,
        tool="run_dml_causal_scan",
        title="Cross-Fitted Debiased ML (Ridge Orthogonalization)",
        status="completed",
        summary=(
            f"Tested {len(raw_findings)} causal hypotheses (lags t and t-1) using 5-fold "
            f"out-of-fold Ridge residualization + 500-permutation tests."
        ),
        metrics={"hypotheses_tested": len(raw_findings), "effective_rows": len(lag_df)},
    )
    trace.append(step3)
    yield step3, None

    # Step 4: Benjamini-Hochberg FDR Guardrail
    fdr_findings = apply_bh_fdr(raw_findings, alpha=0.10)
    confirmed_cnt = sum(1 for f in fdr_findings if f.status == "confirmed")

    step4 = AgentStepEvent(
        step=4,
        tool="apply_fdr_guardrail",
        title="Benjamini-Hochberg FDR Noise Filter",
        status="completed",
        summary=(
            f"Applied BH-FDR correction (α=0.10) across {len(fdr_findings)} hypotheses: "
            f"{confirmed_cnt} survived as robust causal signals."
        ),
        metrics={"confirmed_count": confirmed_cnt, "fdr_alpha": 0.10},
    )
    trace.append(step4)
    yield step4, None

    # Step 5: Confounder & Collinearity Audit
    audited_findings, collinear_pairs = audit_confounding_and_collinearity(
        lag_df=lag_df,
        findings=fdr_findings,
        feature_labels=subject.feature_labels,
        target_name=subject.target_name,
        higher_is_better=subject.higher_is_better,
    )
    confounded_cnt = sum(1 for f in audited_findings if f.status == "confounded")

    step5 = AgentStepEvent(
        step=5,
        tool="audit_confounders_and_collinearity",
        title="Confounder Trap & VIF Collinearity Audit",
        status="completed",
        summary=(
            f"Flagged {confounded_cnt} naive correlation trap(s) explained away by confounders "
            f"and {len(collinear_pairs)} collinear habit pair(s)."
        ),
        metrics={"confounded_traps": confounded_cnt, "collinear_pairs": len(collinear_pairs)},
    )
    trace.append(step5)
    yield step5, None

    # Step 6: Active N=1 Micro-Experiment Proposal (if collinearity detected)
    proposed_exp: MicroExperiment | None = None
    if collinear_pairs:
        latest_date = ordered[-1].date if ordered else None
        proposed_exp = _design_crossover_trial(subject, collinear_pairs[0], start_date=latest_date)
        step6_summary = (
            f"Designed 6-day ABBAAB crossover trial '{proposed_exp.title}' "
            f"to isolate {collinear_pairs[0].label_a} from {collinear_pairs[0].label_b}."
        )
        step6_status = "completed"
    else:
        step6_summary = "No severe collinearity requiring an intervention trial; observational isolation is sufficient."
        step6_status = "completed"

    step6 = AgentStepEvent(
        step=6,
        tool="design_micro_experiment",
        title="Active N=1 Experiment Designer",
        status=step6_status,
        summary=step6_summary,
        metrics={"experiment_proposed": proposed_exp is not None},
    )
    trace.append(step6)
    yield step6, None

    fallback_summary = _deterministic_summary(
        subject, n_days, power_status, audited_findings, changepoints, collinear_pairs, proposed_exp
    )
    exec_summary, used_llm = await _llm_synthesize_summary(
        fallback_summary, subject, audited_findings, changepoints, collinear_pairs, api_key=api_key
    )

    report = InvestigationReport(
        subject_id=subject.id,
        n_days=n_days,
        power_status=power_status,
        target_name=subject.target_name,
        higher_is_better=subject.higher_is_better,
        findings=audited_findings,
        changepoints=changepoints,
        collinear_pairs=collinear_pairs,
        proposed_experiment=proposed_exp,
        executive_summary=exec_summary,
        agent_trace=trace,
        analysis_mode="llm_enhanced_agent" if used_llm else "statistical_agent",
    )
    yield step6, report


async def run_investigation(
    subject: SubjectSummary,
    entries: list[DailyEntry],
    api_key: str | None = None,
) -> InvestigationReport:
    final_report: InvestigationReport | None = None
    async for _, report in run_investigation_stream(subject, entries, api_key=api_key):
        if report is not None:
            final_report = report
    assert final_report is not None
    return final_report
