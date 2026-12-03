from __future__ import annotations

import json
import os
import re
from typing import Any, AsyncGenerator

import httpx
import numpy as np

from .agent import run_investigation
from .ml_engine import detect_changepoints, simulate_counterfactual
from .schemas import (
    CopilotResponse,
    CopilotStep,
    DailyEntry,
    InvestigationReport,
    SubjectSummary,
)


TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "inspect_recent_days",
        "description": "Inspect the user's recent daily logs, average target score, and the best/worst recorded days.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "n_days": {"type": "INTEGER", "description": "Number of recent days to summarize (default 7)."}
            },
        },
    },
    {
        "name": "query_causal_findings",
        "description": "Run Double/Debiased ML + Benjamini-Hochberg FDR + Confounder Audit to separate real triggers from false alarms.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "habit_filter": {
                    "type": "STRING",
                    "description": "Optional habit keyword or key to focus on (leave empty for all habits).",
                }
            },
        },
    },
    {
        "name": "simulate_what_if",
        "description": "Run a counterfactual RidgeCV prediction showing how the target outcome changes if specific habits are adjusted.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "changes": {
                    "type": "OBJECT",
                    "description": "Map of feature_key -> new numeric target value (e.g., {'screen_mins_night': 15}).",
                }
            },
            "required": ["changes"],
        },
    },
    {
        "name": "inspect_regime_shifts",
        "description": "Detect baseline change-points and inspect which habits shifted most before vs. after the change-point.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "get_or_propose_experiment",
        "description": "Check for strongly collinear habits and return a 6-day ABBAAB crossover trial to separate them.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
]


class CausalToolContext:
    """Executes deterministic ML tools on behalf of the ReAct agent."""

    def __init__(self, subject: SubjectSummary, entries: list[DailyEntry]):
        self.subject = subject
        self.entries = sorted(entries, key=lambda e: e.date)
        self._cached_report: InvestigationReport | None = None

    async def get_report(self) -> InvestigationReport:
        if self._cached_report is None:
            self._cached_report = await run_investigation(self.subject, self.entries)
        return self._cached_report

    async def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "inspect_recent_days":
            n_days = max(3, min(30, int(args.get("n_days", 7))))
            if not self.entries:
                return {"n_entries": 0, "message": "No daily logs recorded yet."}
            recent = self.entries[-n_days:]
            by_score = sorted(self.entries, key=lambda e: e.target_value)
            worst = by_score[-3:][::-1] if not self.subject.higher_is_better else by_score[:3]
            best = by_score[:3] if not self.subject.higher_is_better else by_score[-3:][::-1]
            return {
                "total_days": len(self.entries),
                "recent_mean": round(float(np.mean([e.target_value for e in recent])), 2),
                "overall_mean": round(float(np.mean([e.target_value for e in self.entries])), 2),
                "worst_days": [
                    {"date": e.date, "score": e.target_value, "note": e.raw_note, "features": e.features}
                    for e in worst
                ],
                "best_days": [
                    {"date": e.date, "score": e.target_value, "note": e.raw_note}
                    for e in best
                ],
            }

        if tool_name == "query_causal_findings":
            report = await self.get_report()
            q = str(args.get("habit_filter") or "").strip().lower()
            rows = []
            for f in report.findings:
                if q and q not in f.feature.lower() and q not in f.label.lower():
                    continue
                rows.append(
                    {
                        "feature": f.feature,
                        "label": f.label,
                        "lag": f.lag,
                        "status": f.status,
                        "naive_r": f.naive_corr,
                        "partial_beta": f.partial_effect,
                        "q_fdr": f.q_value_fdr,
                        "explained_by": f.explained_by,
                        "interpretation": f.interpretation,
                    }
                )
            return {
                "power_status": report.power_status,
                "n_days": report.n_days,
                "matched_findings": rows[:8],
            }

        if tool_name == "simulate_what_if":
            changes_raw = args.get("changes") or {}
            clean_changes = {
                str(k): float(v)
                for k, v in changes_raw.items()
                if k in self.subject.feature_labels or any(k in e.features for e in self.entries)
            }
            if not clean_changes:
                return {
                    "ok": False,
                    "error": f"No valid habit keys found. Available: {list(self.subject.feature_labels.keys())}",
                }
            feat_names = list(self.subject.feature_labels.keys()) or sorted(
                {k for e in self.entries for k in e.features.keys()}
            )
            return simulate_counterfactual(
                self.entries,
                feat_names,
                self.subject.feature_labels,
                clean_changes,
            )

        if tool_name == "inspect_regime_shifts":
            dates = [e.date for e in self.entries]
            vals = [e.target_value for e in self.entries]
            cps = detect_changepoints(dates, vals)
            if not cps:
                return {"changepoints": [], "message": "No statistically significant baseline shift detected."}
            cp = cps[-1]
            before = self.entries[: cp.index]
            after = self.entries[cp.index :]
            habit_shifts = []
            for key, label in self.subject.feature_labels.items():
                m_b = float(np.mean([e.features.get(key, 0.0) for e in before])) if before else 0.0
                m_a = float(np.mean([e.features.get(key, 0.0) for e in after])) if after else 0.0
                habit_shifts.append(
                    {
                        "feature": key,
                        "label": label,
                        "mean_before": round(m_b, 2),
                        "mean_after": round(m_a, 2),
                        "change": round(m_a - m_b, 2),
                    }
                )
            habit_shifts.sort(key=lambda x: -abs(x["change"]))
            return {
                "changepoints": [c.model_dump() for c in cps],
                "top_habit_shifts": habit_shifts[:4],
            }

        if tool_name == "get_or_propose_experiment":
            report = await self.get_report()
            return {
                "collinear_pairs": [p.model_dump() for p in report.collinear_pairs],
                "proposed_experiment": (
                    report.proposed_experiment.model_dump() if report.proposed_experiment else None
                ),
            }

        return {"error": f"Unknown tool: {tool_name}"}


def _extract_what_if_changes(question: str, subject: SubjectSummary, entries: list[DailyEntry]) -> dict[str, float]:
    """Extract target habit values from natural-language 'what if' questions."""
    q = question.lower()
    changes: dict[str, float] = {}
    labels = subject.feature_labels
    feat_means: dict[str, float] = {}
    for k in labels:
        vals = [e.features[k] for e in entries if k in e.features]
        feat_means[k] = float(np.mean(vals)) if vals else 0.0

    # Numeric target extraction near habit keywords
    m_num = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|min|mins|minutes|h|hr|hrs|hours|l|liters)?", q)
    explicit_num = float(m_num.group(1)) if m_num else None

    if any(w in q for w in ["screen", "phone", "scroll"]):
        if "screen_mins_night" in labels:
            changes["screen_mins_night"] = explicit_num if explicit_num is not None and explicit_num <= 180 else 15.0

    if any(w in q for w in ["coffee", "espresso", "caffeine"]):
        if "late_caffeine" in labels:
            changes["late_caffeine"] = 1.0 if any(w in q for w in ["add", "drink", "with", "more"]) else 0.0

    if any(w in q for w in ["stress", "calm", "relax"]):
        if "stress_level" in labels:
            changes["stress_level"] = explicit_num if explicit_num is not None and explicit_num <= 5 else 2.0

    if any(w in q for w in ["sleep", "slept"]):
        if "sleep_hours" in labels:
            changes["sleep_hours"] = explicit_num if explicit_num is not None and 3 <= explicit_num <= 12 else 8.0

    if any(w in q for w in ["water", "hydrat"]):
        if "water_liters" in labels:
            changes["water_liters"] = explicit_num if explicit_num is not None and explicit_num <= 6 else 2.8

    if any(w in q for w in ["walk", "exercise", "workout", "gym", "sunlight"]):
        for k in ("exercise_mins", "morning_sunlight_mins", "morning_walk_mins"):
            if k in labels:
                changes[k] = explicit_num if explicit_num is not None and explicit_num <= 180 else 35.0

    if any(w in q for w in ["dinner", "eat late"]):
        if "late_dinner" in labels:
            changes["late_dinner"] = 0.0 if any(w in q for w in ["stop", "early", "no", "cut"]) else 1.0

    if any(w in q for w in ["chocolate"]):
        if "dark_chocolate" in labels:
            changes["dark_chocolate"] = 0.0 if any(w in q for w in ["stop", "no", "cut"]) else 1.0

    return changes


def _match_habit_keyword(question: str, subject: SubjectSummary) -> str:
    q = question.lower()
    synonym_map = {
        "coffee": "caffeine",
        "espresso": "caffeine",
        "caffeine": "caffeine",
        "screen": "screen",
        "phone": "screen",
        "stress": "stress",
        "sleep": "sleep",
        "water": "water",
        "hydrat": "water",
        "chocolate": "chocolate",
        "dinner": "dinner",
        "exercise": "exercise",
        "workout": "exercise",
        "sunlight": "sunlight",
        "sugar": "sugar",
        "tea": "tea",
        "music": "lo_fi",
    }
    for word, target in synonym_map.items():
        if word in q:
            for k in subject.feature_labels:
                if target in k.lower():
                    return k
    return ""


async def _run_local_react_stream(
    ctx: CausalToolContext,
    question: str,
) -> AsyncGenerator[tuple[CopilotStep, CopilotResponse | None], None]:
    q = question.lower().strip()
    steps: list[CopilotStep] = []
    step_no = 1

    def _emit(kind: str, content: str, tool_name: str | None = None, tool_args: dict[str, Any] | None = None, data: dict[str, Any] | None = None) -> CopilotStep:
        nonlocal step_no
        s = CopilotStep(
            step=step_no,
            kind=kind,  # type: ignore[arg-type]
            tool_name=tool_name,
            tool_args=tool_args or {},
            content=content,
            data=data or {},
        )
        step_no += 1
        steps.append(s)
        return s

    matched_habit = _match_habit_keyword(q, ctx.subject)
    is_what_if = any(w in q for w in ["what if", "simulate", "if i ", "cut ", "reduce ", "increase ", "improve "])
    is_shift = any(w in q for w in ["shift", "change point", "changepoint", "changed", "sudden", "mid-month"])
    is_worst = any(w in q for w in ["worst", "drop", "bad day", "crash", "recent"])
    is_exp = any(w in q for w in ["experiment", "test", "challenge", "tied", "collinear"])

    # 1. Initial Thought & First Tool Selection
    if is_shift:
        yield _emit("thought", f"The user is asking about timeline shifts for {ctx.subject.target_name}. I will scan for statistical change-points and compare habits before vs. after."), None
        yield _emit("tool_call", "Calling inspect_regime_shifts()", tool_name="inspect_regime_shifts", tool_args={}), None
        shift_obs = await ctx.execute("inspect_regime_shifts", {})
        yield _emit("observation", f"Found {len(shift_obs.get('changepoints', []))} regime shift(s).", tool_name="inspect_regime_shifts", data=shift_obs), None

        yield _emit("reflection", "Now I should verify which of those shifted habits are truly causal using confounder-adjusted DML."), None
        yield _emit("tool_call", "Calling query_causal_findings()", tool_name="query_causal_findings", tool_args={}), None
        causal_obs = await ctx.execute("query_causal_findings", {})
        yield _emit("observation", f"Evaluated {len(causal_obs.get('matched_findings', []))} causal hypotheses.", tool_name="query_causal_findings", data=causal_obs), None

        cps = shift_obs.get("changepoints", [])
        if cps:
            cp = cps[-1]
            top_shift = shift_obs["top_habit_shifts"][0] if shift_obs.get("top_habit_shifts") else None
            shift_txt = (
                f" And around that date, **{top_shift['label']}** shifted from {top_shift['mean_before']} to {top_shift['mean_after']}."
                if top_shift
                else ""
            )
            answer = (
                f"A statistically significant regime shift occurred on **{cp['date']}** (z={cp['z_score']}): "
                f"{ctx.subject.target_name} moved from **{cp['mean_before']}** to **{cp['mean_after']}** ({cp['delta']:+.2f})."
                + shift_txt
            )
        else:
            answer = f"Your {ctx.subject.target_name} baseline has stayed statistically steady—no abrupt change-point was detected across {len(ctx.entries)} days."

    elif is_worst:
        yield _emit("thought", f"To explain bad days or drops, I will first inspect the worst recorded days in {ctx.subject.name}'s log."), None
        yield _emit("tool_call", "Calling inspect_recent_days(n_days=10)", tool_name="inspect_recent_days", tool_args={"n_days": 10}), None
        days_obs = await ctx.execute("inspect_recent_days", {"n_days": 10})
        yield _emit("observation", f"Recent 10-day avg is {days_obs.get('recent_mean')} vs overall avg {days_obs.get('overall_mean')}.", tool_name="inspect_recent_days", data=days_obs), None

        yield _emit("reflection", "Observing bad days alone isn't enough—I need confounder-adjusted causal weights to know which habit actually caused those drops."), None
        yield _emit("tool_call", "Calling query_causal_findings()", tool_name="query_causal_findings", tool_args={}), None
        causal_obs = await ctx.execute("query_causal_findings", {})
        yield _emit("observation", "Retrieved verified causal drivers & false alarms.", tool_name="query_causal_findings", data=causal_obs), None

        worst = (days_obs.get("worst_days") or [{}])[0]
        confirmed = [f for f in causal_obs.get("matched_findings", []) if f["status"] == "confirmed"]
        top_txt = (
            f"The strongest proven driver behind bad days is **{confirmed[0]['label']}** (partial β={confirmed[0]['partial_beta']:+.2f}, FDR q={confirmed[0]['q_fdr']:.3f})."
            if confirmed
            else "No single driver cleared strict FDR filtering yet."
        )
        answer = (
            f"Your toughest day was **{worst.get('date', 'N/A')}** (score **{worst.get('score', 'N/A')}** — \"{worst.get('note', '')}\"). "
            f"Recent 10-day average is **{days_obs.get('recent_mean')}** vs. overall **{days_obs.get('overall_mean')}**. {top_txt}"
        )

    elif is_exp:
        yield _emit("thought", "I should inspect whether any tracked habits are collinear and retrieve or design an N=1 crossover challenge."), None
        yield _emit("tool_call", "Calling get_or_propose_experiment()", tool_name="get_or_propose_experiment", tool_args={}), None
        exp_obs = await ctx.execute("get_or_propose_experiment", {})
        yield _emit("observation", f"Found {len(exp_obs.get('collinear_pairs', []))} collinear pair(s).", tool_name="get_or_propose_experiment", data=exp_obs), None

        exp = exp_obs.get("proposed_experiment")
        if exp:
            answer = (
                f"**{exp['title']}**: {exp['hypothesis']} Follow the alternating 6-day ABBAAB plan in the **6-Day Mini Experiment** card so we can break the tie cleanly."
            )
        else:
            answer = "Your tracked habits vary independently enough right now—no tie-breaker experiment is needed."

    else:
        # Default / What-If / Specific Habit / General Recommendation ReAct loop
        yield _emit(
            "thought",
            (
                f"The user asks about '{matched_habit or 'primary habits'}'. "
                "First, I will run the confounder-adjusted causal audit to distinguish true triggers from traps."
            ),
        ), None
        yield _emit(
            "tool_call",
            f"Calling query_causal_findings(habit_filter='{matched_habit}')",
            tool_name="query_causal_findings",
            tool_args={"habit_filter": matched_habit},
        ), None
        causal_obs = await ctx.execute("query_causal_findings", {"habit_filter": matched_habit})
        matched = causal_obs.get("matched_findings", [])
        yield _emit(
            "observation",
            f"Retrieved {len(matched)} causal finding(s) (power={causal_obs.get('power_status')}).",
            tool_name="query_causal_findings",
            data=causal_obs,
        ), None

        # Decide which habit change to simulate counterfactually
        proposed_changes = _extract_what_if_changes(q, ctx.subject, ctx.entries)
        if not proposed_changes and matched:
            # Pick best actionable confirmed driver (or explainer if confounded!)
            target_feat = matched[0]["feature"]
            if matched[0]["status"] == "confounded" and matched[0].get("explained_by"):
                # Try matching the true explainer feature
                expl_text = " ".join(matched[0]["explained_by"]).lower()
                for fk, fl in ctx.subject.feature_labels.items():
                    if fk.split("_")[0] in expl_text or fl.lower().split()[0] in expl_text:
                        target_feat = fk
                        break
            vals = [e.features[target_feat] for e in ctx.entries if target_feat in e.features]
            if vals:
                # Suggest a realistic 25th or 75th percentile target depending on effect sign
                eff = next((m["partial_beta"] for m in matched if m["feature"] == target_feat), 0.0)
                wants_higher = (eff > 0 and ctx.subject.higher_is_better) or (eff < 0 and not ctx.subject.higher_is_better)
                proposed_changes = {
                    target_feat: round(float(np.percentile(vals, 80 if wants_higher else 20)), 1)
                }

        sim_obs: dict[str, Any] = {}
        if proposed_changes:
            yield _emit(
                "reflection",
                f"To give an actionable prediction, I will run the counterfactual RidgeCV simulator with {proposed_changes}.",
            ), None
            yield _emit(
                "tool_call",
                f"Calling simulate_what_if(changes={json.dumps(proposed_changes)})",
                tool_name="simulate_what_if",
                tool_args={"changes": proposed_changes},
            ), None
            sim_obs = await ctx.execute("simulate_what_if", {"changes": proposed_changes})
            yield _emit(
                "observation",
                (
                    f"Predicted shift: {sim_obs.get('baseline_predicted')} → {sim_obs.get('counterfactual_predicted')} ({sim_obs.get('expected_delta'):+.2f})."
                    if sim_obs.get("ok")
                    else str(sim_obs.get("error"))
                ),
                tool_name="simulate_what_if",
                data=sim_obs,
            ), None

        # Synthesize grounded final answer
        if not matched:
            answer = f"Not enough matching causal data yet for {ctx.subject.name}. Keep logging daily notes (14+ days required)."
        else:
            top = matched[0]
            if top["status"] == "confounded":
                core = (
                    f"**{top['label']} is a false alarm (confounded trap).** "
                    f"Raw correlation looked strong (r={top['naive_r']:+.2f}), but once **{', '.join(top['explained_by'])}** "
                    f"was controlled via DML, its direct effect dropped to β={top['partial_beta']:+.2f} (q={top['q_fdr']:.2f})."
                )
            elif top["status"] == "confirmed":
                lag_note = "same day" if top["lag"] == 0 else "next day (t-1)"
                core = (
                    f"**{top['label']} is a verified causal driver** ({lag_note}, partial β={top['partial_beta']:+.2f}, FDR q={top['q_fdr']:.3f})."
                )
            elif top["status"] == "collinear_ambiguous":
                core = f"**{top['label']}** is entangled with a co-occurring habit—observational data alone cannot separate them cleanly."
            else:
                core = f"**{top['label']}** showed no statistically reliable causal effect after FDR correction (β={top['partial_beta']:+.2f}, q={top['q_fdr']:.2f})."

            if sim_obs.get("ok") and sim_obs.get("applied_changes"):
                chg = sim_obs["applied_changes"][0]
                sim_txt = (
                    f" Counterfactual simulation: adjusting **{chg['label']}** from {chg['from_baseline']} → {chg['to_target']} "
                    f"is predicted to move {ctx.subject.target_name} from **{sim_obs['baseline_predicted']}** to "
                    f"**{sim_obs['counterfactual_predicted']}** (**{sim_obs['expected_delta']:+.2f}**)."
                )
            else:
                sim_txt = ""
            answer = core + sim_txt

    followups = [
        f"Why did my worst {ctx.subject.target_name} days happen?",
        "What if I improve my #1 trigger?",
        "Are any habits tied together for a 6-day test?",
    ]
    final_step = _emit("final", answer, data={"suggested_followups": followups})
    resp = CopilotResponse(
        subject_id=ctx.subject.id,
        question=question,
        mode="local_react_agent",
        steps=steps,
        final_answer=answer,
        suggested_followups=followups,
    )
    yield final_step, resp


async def _run_gemini_tool_agent_stream(
    ctx: CausalToolContext,
    question: str,
    api_key: str,
) -> AsyncGenerator[tuple[CopilotStep, CopilotResponse | None], None]:
    """
    True multi-turn Gemini Function Calling ReAct loop.
    Falls back cleanly to local ReAct if the API call fails.
    """
    steps: list[CopilotStep] = []
    step_no = 1

    def _mk_step(kind: str, content: str, tool_name: str | None = None, tool_args: dict[str, Any] | None = None, data: dict[str, Any] | None = None) -> CopilotStep:
        nonlocal step_no
        s = CopilotStep(
            step=step_no,
            kind=kind,  # type: ignore[arg-type]
            tool_name=tool_name,
            tool_args=tool_args or {},
            content=content,
            data=data or {},
        )
        step_no += 1
        steps.append(s)
        return s

    system_instruction = (
        "You are Habit Detective, an autonomous N=1 Causal AI Scientist. "
        f"Active subject: {ctx.subject.name} | Target: {ctx.subject.target_name} (higher_is_better={ctx.subject.higher_is_better}). "
        f"Available habit keys: {json.dumps(ctx.subject.feature_labels)}. "
        "Always use tools to inspect real evidence before answering—never guess numbers. "
        "Explain findings clearly in plain English while citing exact verified metrics."
    )

    contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": question}]}]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"

    try:
        async with httpx.AsyncClient(timeout=18.0) as client:
            for _ in range(5):
                payload = {
                    "systemInstruction": {"parts": [{"text": system_instruction}]},
                    "contents": contents,
                    "tools": [{"functionDeclarations": TOOL_DECLARATIONS}],
                    "generationConfig": {"temperature": 0.2},
                }
                r = await client.post(url, json=payload)
                r.raise_for_status()
                cand = r.json()["candidates"][0]
                model_content = cand["content"]
                contents.append(model_content)

                parts = model_content.get("parts", [])
                fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                text_parts = [p["text"].strip() for p in parts if "text" in p and p["text"].strip()]

                if text_parts and fn_calls:
                    yield _mk_step("thought", " ".join(text_parts)), None

                if not fn_calls:
                    answer = " ".join(text_parts) or "Analysis complete."
                    followups = [
                        "What if I adjust my strongest causal trigger?",
                        "Which habits were false alarms?",
                    ]
                    final_step = _mk_step("final", answer, data={"suggested_followups": followups})
                    yield final_step, CopilotResponse(
                        subject_id=ctx.subject.id,
                        question=question,
                        mode="gemini_tool_agent",
                        steps=steps,
                        final_answer=answer,
                        suggested_followups=followups,
                    )
                    return

                # Execute each requested tool call and return functionResponses
                fn_responses: list[dict[str, Any]] = []
                for fc in fn_calls:
                    t_name = fc["name"]
                    t_args = fc.get("args") or {}
                    yield _mk_step("tool_call", f"Calling {t_name}({json.dumps(t_args)})", tool_name=t_name, tool_args=t_args), None
                    obs = await ctx.execute(t_name, t_args)
                    yield _mk_step("observation", f"{t_name} returned evidence.", tool_name=t_name, data=obs), None
                    fn_responses.append({"functionResponse": {"name": t_name, "response": {"result": obs}}})

                contents.append({"role": "user", "parts": fn_responses})
    except Exception:
        async for ev, resp in _run_local_react_stream(ctx, question):
            yield ev, resp
        return

    # Fallback if max tool turns reached without final text
    async for ev, resp in _run_local_react_stream(ctx, question):
        yield ev, resp


async def run_copilot_stream(
    subject: SubjectSummary,
    entries: list[DailyEntry],
    question: str,
    api_key: str | None = None,
) -> AsyncGenerator[tuple[CopilotStep, CopilotResponse | None], None]:
    ctx = CausalToolContext(subject, entries)
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if key:
        async for ev, resp in _run_gemini_tool_agent_stream(ctx, question, key):
            yield ev, resp
    else:
        async for ev, resp in _run_local_react_stream(ctx, question):
            yield ev, resp


async def run_copilot(
    subject: SubjectSummary,
    entries: list[DailyEntry],
    question: str,
    api_key: str | None = None,
) -> CopilotResponse:
    final_resp: CopilotResponse | None = None
    async for _, resp in run_copilot_stream(subject, entries, question, api_key=api_key):
        if resp is not None:
            final_resp = resp
    assert final_resp is not None
    return final_resp
