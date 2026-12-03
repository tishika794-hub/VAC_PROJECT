from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator

import httpx
import numpy as np

from .agent import run_investigation
from .database import (
    DB_PATH,
    create_subject,
    list_entries,
    list_experiments,
    save_experiment,
    upsert_entry,
)
from .ml_engine import detect_changepoints, simulate_counterfactual
from .nlp_extractor import parse_daily_note
from .schemas import (
    ChatMessage,
    CopilotResponse,
    CopilotStep,
    DailyEntry,
    DailyEntryCreate,
    InvestigationReport,
    SubjectCreate,
    SubjectSummary,
)


TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "inspect_recent_days",
        "description": "Inspect recent daily logs, average target score, and the best/worst recorded days.",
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
        "description": "Run a counterfactual RidgeCV prediction showing how the target score changes if specific habits are adjusted.",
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
        "description": "Detect baseline change-points and inspect which habits shifted most before vs. after the shift.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "get_or_propose_experiment",
        "description": "Check for collinear habits and inspect or propose a 6-day ABBAAB crossover trial.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "log_daily_checkin",
        "description": "Log or update a daily entry in the active habit tracker database from natural language or numeric values.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "raw_note": {"type": "STRING", "description": "Plain-text summary of the day."},
                "target_value": {"type": "NUMBER", "description": "Numeric outcome score for the day (e.g., 7.5)."},
                "date": {"type": "STRING", "description": "ISO date YYYY-MM-DD (defaults to today)."},
                "features": {
                    "type": "OBJECT",
                    "description": "Optional explicit map of habit_key -> numeric value.",
                },
            },
            "required": ["raw_note"],
        },
    },
    {
        "name": "start_crossover_experiment",
        "description": "Activate and save the suggested 6-day ABBAAB crossover mini-experiment in the database.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "create_habit_tracker",
        "description": "Create a brand-new habit tracker dossier and switch to it.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "name": {"type": "STRING", "description": "Short tracker name (e.g., 'Gym Recovery')."},
                "goal_title": {"type": "STRING", "description": "Question the user wants to answer."},
                "target_name": {"type": "STRING", "description": "Name of outcome score (e.g., 'Soreness' or 'Energy')."},
                "higher_is_better": {"type": "BOOLEAN", "description": "True if higher scores are better."},
                "habits": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": "List of snake_case habit keys to track.",
                },
            },
            "required": ["name", "goal_title", "target_name"],
        },
    },
]


def _to_openai_tools() -> list[dict[str, Any]]:
    def _lower_types(schema: Any) -> Any:
        if isinstance(schema, dict):
            out = {}
            for k, v in schema.items():
                if k == "type" and isinstance(v, str):
                    out[k] = v.lower()
                else:
                    out[k] = _lower_types(v)
            return out
        if isinstance(schema, list):
            return [_lower_types(x) for x in schema]
        return schema

    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": _lower_types(t["parameters"]),
            },
        }
        for t in TOOL_DECLARATIONS
    ]


FRIENDLY_TOOL_STATUS = {
    "inspect_recent_days": "Checking your recent daily logs...",
    "query_causal_findings": "Running causal ML & confounder checks...",
    "simulate_what_if": "Simulating your what-if scenario...",
    "inspect_regime_shifts": "Scanning timeline for routine shifts...",
    "get_or_propose_experiment": "Checking for tied habits & 6-day plans...",
    "log_daily_checkin": "Logging today's entry to your tracker...",
    "start_crossover_experiment": "Starting your 6-day mini experiment...",
    "create_habit_tracker": "Creating your new habit tracker...",
}


class CausalToolContext:
    """Executes ML & database mutation tools on behalf of the AI Agent."""

    def __init__(self, subject: SubjectSummary, entries: list[DailyEntry], db_path: Path = DB_PATH):
        self.subject = subject
        self.entries = sorted(entries, key=lambda e: e.date)
        self.db_path = db_path
        self._cached_report: InvestigationReport | None = None
        self.refresh_ui = False
        self.active_subject_id: str | None = None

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
                "recent_entries": [
                    {"date": e.date, "score": e.target_value, "note": e.raw_note}
                    for e in recent[-5:]
                ],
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
                "matched_findings": rows[:10],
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
            existing = list_experiments(self.subject.id, self.db_path)
            return {
                "collinear_pairs": [p.model_dump() for p in report.collinear_pairs],
                "saved_experiments": [e.model_dump() for e in existing[:2]],
                "proposed_experiment": (
                    report.proposed_experiment.model_dump() if report.proposed_experiment else None
                ),
            }

        if tool_name == "log_daily_checkin":
            raw_note = str(args.get("raw_note") or "").strip()
            parsed = await parse_daily_note(raw_note, self.subject.feature_labels, self.subject.target_name)
            feats = dict(parsed.features)
            for k, v in (args.get("features") or {}).items():
                try:
                    feats[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass

            t_val = args.get("target_value")
            if t_val is None:
                t_val = parsed.target_value
            if t_val is None:
                return {
                    "ok": False,
                    "needs_score": True,
                    "extracted_features": feats,
                    "error": f"Could not determine numeric {self.subject.target_name} score. Ask the user for today's score (e.g., 1-10).",
                }

            entry_date = str(args.get("date") or datetime.now().strftime("%Y-%m-%d"))
            saved = upsert_entry(
                self.subject.id,
                DailyEntryCreate(
                    date=entry_date,
                    raw_note=raw_note or f"Logged via AI Agent ({entry_date})",
                    target_value=float(t_val),
                    features=feats,
                ),
                db_path=self.db_path,
            )
            self.entries = list_entries(self.subject.id, self.db_path)
            self._cached_report = None
            self.refresh_ui = True
            return {"ok": True, "logged_entry": saved.model_dump(), "total_days": len(self.entries)}

        if tool_name == "start_crossover_experiment":
            report = await self.get_report()
            if not report.proposed_experiment:
                return {"ok": False, "message": "No tied/collinear habits require an experiment right now."}
            exp = report.proposed_experiment.model_copy(update={"status": "active"})
            save_experiment(exp, db_path=self.db_path)
            self.refresh_ui = True
            return {"ok": True, "activated_experiment": exp.model_dump()}

        if tool_name == "create_habit_tracker":
            name = str(args.get("name") or "Custom Tracker").strip()
            goal_title = str(args.get("goal_title") or f"Understand what drives {name}").strip()
            target_name = str(args.get("target_name") or "Daily Score").strip()
            higher = bool(args.get("higher_is_better", True))
            raw_habits = args.get("habits") or ["sleep_hours", "stress_level", "exercise_mins"]
            labels = {
                str(h).strip().lower().replace(" ", "_"): str(h).replace("_", " ").title()
                for h in raw_habits
                if str(h).strip()
            }
            created = create_subject(
                SubjectCreate(
                    name=name,
                    goal_title=goal_title,
                    target_name=target_name,
                    target_unit="/ 10",
                    higher_is_better=higher,
                    feature_labels=labels,
                ),
                db_path=self.db_path,
            )
            self.refresh_ui = True
            self.active_subject_id = created.id
            return {"ok": True, "created_tracker": created.model_dump()}

        return {"error": f"Unknown tool: {tool_name}"}


def _resolve_llm_provider(api_key: str | None, provider: str = "auto") -> tuple[str, str]:
    """
    Resolve which LLM provider + key to use:
    Supports Gemini (AIza...), Groq (gsk_...), or OpenAI (sk-...).
    """
    explicit = (api_key or "").strip()
    if explicit:
        if provider in ("gemini", "openai", "groq"):
            return provider, explicit
        if explicit.startswith("AIza"):
            return "gemini", explicit
        if explicit.startswith("gsk_"):
            return "groq", explicit
        return "openai", explicit

    if provider == "gemini" and os.getenv("GEMINI_API_KEY"):
        return "gemini", os.getenv("GEMINI_API_KEY", "").strip()
    if provider == "groq" and os.getenv("GROQ_API_KEY"):
        return "groq", os.getenv("GROQ_API_KEY", "").strip()
    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        return "openai", os.getenv("OPENAI_API_KEY", "").strip()

    if os.getenv("GEMINI_API_KEY"):
        return "gemini", os.getenv("GEMINI_API_KEY", "").strip()
    if os.getenv("GROQ_API_KEY"):
        return "groq", os.getenv("GROQ_API_KEY", "").strip()
    if os.getenv("OPENAI_API_KEY"):
        return "openai", os.getenv("OPENAI_API_KEY", "").strip()
    return "local", ""


def _extract_what_if_changes(question: str, subject: SubjectSummary) -> dict[str, float]:
    q = question.lower()
    changes: dict[str, float] = {}
    labels = subject.feature_labels
    m_num = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|min|mins|minutes|h|hr|hrs|hours|l|liters)?", q)
    explicit_num = float(m_num.group(1)) if m_num else None

    if any(w in q for w in ["screen", "phone", "scroll"]) and "screen_mins_night" in labels:
        changes["screen_mins_night"] = explicit_num if explicit_num is not None and explicit_num <= 180 else 15.0
    if any(w in q for w in ["coffee", "espresso", "caffeine"]) and "late_caffeine" in labels:
        changes["late_caffeine"] = 1.0 if any(w in q for w in ["add", "drink", "with", "more"]) else 0.0
    if any(w in q for w in ["stress", "calm", "relax"]) and "stress_level" in labels:
        changes["stress_level"] = explicit_num if explicit_num is not None and explicit_num <= 5 else 2.0
    if any(w in q for w in ["sleep", "slept"]) and "sleep_hours" in labels:
        changes["sleep_hours"] = explicit_num if explicit_num is not None and 3 <= explicit_num <= 12 else 8.0
    if any(w in q for w in ["water", "hydrat"]) and "water_liters" in labels:
        changes["water_liters"] = explicit_num if explicit_num is not None and explicit_num <= 6 else 2.8
    if any(w in q for w in ["walk", "exercise", "workout", "gym", "sunlight"]):
        for k in ("exercise_mins", "morning_sunlight_mins", "morning_walk_mins"):
            if k in labels:
                changes[k] = explicit_num if explicit_num is not None and explicit_num <= 180 else 35.0
    if any(w in q for w in ["dinner", "eat late"]) and "late_dinner" in labels:
        changes["late_dinner"] = 0.0 if any(w in q for w in ["stop", "early", "no", "cut"]) else 1.0
    if any(w in q for w in ["chocolate"]) and "dark_chocolate" in labels:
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
    is_log = any(q.startswith(p) or f" {p} " in f" {q} " for p in ["log today", "log my", "record today", "add entry", "today i ", "i slept"])
    is_start_exp = any(w in q for w in ["start the 6-day", "start experiment", "start challenge", "accept experiment", "begin trial"])
    is_shift = any(w in q for w in ["shift", "change point", "changepoint", "changed", "sudden", "mid-month"])
    is_worst = any(w in q for w in ["worst", "drop", "bad day", "crash", "recent"])
    is_exp = any(w in q for w in ["experiment", "test", "challenge", "tied", "collinear"])
    is_what_if = any(w in q for w in ["what if", "simulate", "if i ", "cut ", "reduce ", "increase ", "improve "])
    is_habit_domain = bool(
        matched_habit
        or is_log
        or is_start_exp
        or is_shift
        or is_worst
        or is_exp
        or is_what_if
        or any(w in q for w in ["habit", "trigger", "cause", "sleep", "migraine", "focus", "false alarm", "score", "summary", "recommend", "help"])
    )

    if is_log:
        yield _emit("tool_call", FRIENDLY_TOOL_STATUS["log_daily_checkin"], tool_name="log_daily_checkin", tool_args={"raw_note": question}), None
        obs = await ctx.execute("log_daily_checkin", {"raw_note": question})
        yield _emit("observation", "Processed check-in.", tool_name="log_daily_checkin", data=obs), None
        if obs.get("ok"):
            e = obs["logged_entry"]
            answer = (
                f"Done! I logged **{e['date']}** to {ctx.subject.name} with score **{e['target_value']}** "
                f"and extracted habits `{json.dumps(e['features'])}`. Your dashboard and causal charts are updated."
            )
        else:
            answer = f"I extracted your habits (`{json.dumps(obs.get('extracted_features', {}))}`), but I still need today's numeric **{ctx.subject.target_name}** score (e.g. `log today: slept 7h, score 8/10`)."

    elif is_start_exp:
        yield _emit("tool_call", FRIENDLY_TOOL_STATUS["start_crossover_experiment"], tool_name="start_crossover_experiment"), None
        obs = await ctx.execute("start_crossover_experiment", {})
        yield _emit("observation", "Updated experiment state.", tool_name="start_crossover_experiment", data=obs), None
        if obs.get("ok"):
            exp = obs["activated_experiment"]
            answer = f"Started **{exp['title']}**! I activated the 6-day alternating schedule on your tracker—check the 6-Day Mini Experiment panel for Day 1."
        else:
            answer = obs.get("message", "No tie-breaker experiment is needed right now.")

    elif not is_habit_domain:
        answer = (
            "Right now I am running in **Offline Data Mode** (no LLM API key connected), so I can analyze your habits, "
            "run what-if simulations, log daily check-ins, and manage your 6-day experiments—but open-ended general questions "
            "require connecting a free **Gemini (`AIza...`)** or **Groq (`gsk_...`)** or **OpenAI (`sk-...`)** key via **🔑 AI Key** in the header."
        )

    elif is_shift:
        yield _emit("tool_call", FRIENDLY_TOOL_STATUS["inspect_regime_shifts"], tool_name="inspect_regime_shifts"), None
        shift_obs = await ctx.execute("inspect_regime_shifts", {})
        yield _emit("observation", "Checked baseline shifts.", tool_name="inspect_regime_shifts", data=shift_obs), None
        cps = shift_obs.get("changepoints", [])
        if cps:
            cp = cps[-1]
            top_shift = shift_obs["top_habit_shifts"][0] if shift_obs.get("top_habit_shifts") else None
            shift_txt = (
                f" Around that date, **{top_shift['label']}** shifted from {top_shift['mean_before']} to {top_shift['mean_after']}."
                if top_shift
                else ""
            )
            answer = (
                f"Your {ctx.subject.target_name} shifted around **{cp['date']}** "
                f"from **{cp['mean_before']}** to **{cp['mean_after']}** ({cp['delta']:+.2f})."
                + shift_txt
            )
        else:
            answer = f"Your {ctx.subject.target_name} baseline stayed steady across {len(ctx.entries)} days—no sudden shift detected."

    elif is_worst:
        yield _emit("tool_call", FRIENDLY_TOOL_STATUS["inspect_recent_days"], tool_name="inspect_recent_days", tool_args={"n_days": 10}), None
        days_obs = await ctx.execute("inspect_recent_days", {"n_days": 10})
        yield _emit("tool_call", FRIENDLY_TOOL_STATUS["query_causal_findings"], tool_name="query_causal_findings"), None
        causal_obs = await ctx.execute("query_causal_findings", {})
        worst = (days_obs.get("worst_days") or [{}])[0]
        confirmed = [f for f in causal_obs.get("matched_findings", []) if f["status"] == "confirmed"]
        top_txt = (
            f"The top proven driver behind tough days is **{confirmed[0]['label']}** (real effect {confirmed[0]['partial_beta']:+.2f})."
            if confirmed
            else ""
        )
        answer = (
            f"Your toughest day was **{worst.get('date', 'N/A')}** (score **{worst.get('score', 'N/A')}** — \"{worst.get('note', '')}\"). "
            f"Your 10-day average is **{days_obs.get('recent_mean')}** vs overall **{days_obs.get('overall_mean')}**. {top_txt}"
        )

    elif is_exp:
        yield _emit("tool_call", FRIENDLY_TOOL_STATUS["get_or_propose_experiment"], tool_name="get_or_propose_experiment"), None
        exp_obs = await ctx.execute("get_or_propose_experiment", {})
        exp = exp_obs.get("proposed_experiment")
        if exp:
            answer = (
                f"**{exp['title']}** — {exp['hypothesis']} Say **\"start the 6-day challenge\"** and I will activate it on your tracker."
            )
        else:
            answer = "Your tracked habits vary independently enough right now—no 6-day tie-breaker test is needed."

    else:
        yield _emit("tool_call", FRIENDLY_TOOL_STATUS["query_causal_findings"], tool_name="query_causal_findings", tool_args={"habit_filter": matched_habit}), None
        causal_obs = await ctx.execute("query_causal_findings", {"habit_filter": matched_habit})
        matched = causal_obs.get("matched_findings", [])

        proposed_changes = _extract_what_if_changes(q, ctx.subject)
        if not proposed_changes and matched:
            target_feat = matched[0]["feature"]
            if matched[0]["status"] == "confounded" and matched[0].get("explained_by"):
                expl_text = " ".join(matched[0]["explained_by"]).lower()
                for fk, fl in ctx.subject.feature_labels.items():
                    if fk.split("_")[0] in expl_text or fl.lower().split()[0] in expl_text:
                        target_feat = fk
                        break
            vals = [e.features[target_feat] for e in ctx.entries if target_feat in e.features]
            if vals:
                eff = next((m["partial_beta"] for m in matched if m["feature"] == target_feat), 0.0)
                wants_higher = (eff > 0 and ctx.subject.higher_is_better) or (eff < 0 and not ctx.subject.higher_is_better)
                proposed_changes = {target_feat: round(float(np.percentile(vals, 80 if wants_higher else 20)), 1)}

        sim_obs: dict[str, Any] = {}
        if proposed_changes:
            yield _emit("tool_call", FRIENDLY_TOOL_STATUS["simulate_what_if"], tool_name="simulate_what_if", tool_args={"changes": proposed_changes}), None
            sim_obs = await ctx.execute("simulate_what_if", {"changes": proposed_changes})

        if not matched:
            answer = f"I need at least 14 days logged for {ctx.subject.name} before drawing reliable causal conclusions."
        else:
            top = matched[0]
            if top["status"] == "confounded":
                core = (
                    f"**{top['label']} is actually a false alarm.** It looked correlated at first (`r={top['naive_r']:+.2f}`), "
                    f"but once **{', '.join(top['explained_by'])}** was accounted for, its direct impact dropped near zero."
                )
            elif top["status"] == "confirmed":
                when = "the same day" if top["lag"] == 0 else "the next day"
                core = f"**{top['label']}** is a verified real driver of {ctx.subject.target_name} on {when} (effect `{top['partial_beta']:+.2f}`)."
            elif top["status"] == "collinear_ambiguous":
                core = f"**{top['label']}** always happens alongside another habit, so we need a 6-day alternating test to know which one matters more."
            else:
                core = f"**{top['label']}** didn't show a reliable effect over day-to-day noise."

            if sim_obs.get("ok") and sim_obs.get("applied_changes"):
                chg = sim_obs["applied_changes"][0]
                core += (
                    f" If you adjust **{chg['label']}** from {chg['from_baseline']} to {chg['to_target']}, "
                    f"your predicted {ctx.subject.target_name} moves from **{sim_obs['baseline_predicted']}** to "
                    f"**{sim_obs['counterfactual_predicted']}** (**{sim_obs['expected_delta']:+.2f}**)."
                )
            answer = core

    followups = [
        "Log today: slept 7h, workout 35 mins, score 8/10",
        "What if I improve my #1 trigger?",
        f"Why did my worst {ctx.subject.target_name} days happen?",
    ]
    final_step = _emit("final", answer, data={"suggested_followups": followups})
    yield final_step, CopilotResponse(
        subject_id=ctx.subject.id,
        question=question,
        mode="local_react_agent",
        steps=steps,
        final_answer=answer,
        suggested_followups=followups,
        refresh_ui=ctx.refresh_ui,
        active_subject_id=ctx.active_subject_id,
    )


async def _run_gemini_agent_stream(
    ctx: CausalToolContext,
    question: str,
    history: list[ChatMessage],
    api_key: str,
) -> AsyncGenerator[tuple[CopilotStep, CopilotResponse | None], None]:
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
        "You are Habit Detective, a warm, expert AI Habit Scientist & Personal Copilot built on top of a causal ML habit tracker. "
        f"Active tracker: {ctx.subject.name} | Goal: {ctx.subject.goal_title} | "
        f"Outcome metric: {ctx.subject.target_name} (higher_is_better={ctx.subject.higher_is_better}). "
        f"Tracked habit keys: {json.dumps(ctx.subject.feature_labels)}. Today's date is {datetime.now().strftime('%Y-%m-%d')}. "
        "You can answer ANY general question (science, wellness, productivity, general conversation) AND you have tools to inspect the user's real data, "
        "run causal/what-if simulations, log daily check-ins, start 6-day experiments, or create new trackers. "
        "When answering about their data, always invoke tools first rather than guessing numbers. "
        "Respond directly in clear, natural, encouraging language—do NOT narrate internal tool calls or raw JSON."
    )

    contents: list[dict[str, Any]] = []
    for msg in history[-10:]:
        role = "model" if msg.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg.content}]})
    contents.append({"role": "user", "parts": [{"text": question}]})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"

    try:
        async with httpx.AsyncClient(timeout=22.0) as client:
            for _ in range(6):
                payload = {
                    "systemInstruction": {"parts": [{"text": system_instruction}]},
                    "contents": contents,
                    "tools": [{"functionDeclarations": TOOL_DECLARATIONS}],
                    "generationConfig": {"temperature": 0.35},
                }
                r = await client.post(url, json=payload)
                r.raise_for_status()
                cand = r.json()["candidates"][0]
                model_content = cand["content"]
                contents.append(model_content)

                parts = model_content.get("parts", [])
                fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                text_parts = [p["text"].strip() for p in parts if "text" in p and p["text"].strip()]

                if not fn_calls:
                    answer = " ".join(text_parts) or "Done!"
                    followups = [
                        "What should I focus on changing first?",
                        "Log today's habits for me",
                    ]
                    final_step = _mk_step("final", answer, data={"suggested_followups": followups})
                    yield final_step, CopilotResponse(
                        subject_id=ctx.subject.id,
                        question=question,
                        mode="gemini_tool_agent",
                        steps=steps,
                        final_answer=answer,
                        suggested_followups=followups,
                        refresh_ui=ctx.refresh_ui,
                        active_subject_id=ctx.active_subject_id,
                    )
                    return

                fn_responses: list[dict[str, Any]] = []
                for fc in fn_calls:
                    t_name = fc["name"]
                    t_args = fc.get("args") or {}
                    status_msg = FRIENDLY_TOOL_STATUS.get(t_name, "Analyzing your data...")
                    yield _mk_step("tool_call", status_msg, tool_name=t_name, tool_args=t_args), None
                    obs = await ctx.execute(t_name, t_args)
                    _mk_step("observation", "Completed.", tool_name=t_name, data=obs)
                    fn_responses.append({"functionResponse": {"name": t_name, "response": {"result": obs}}})

                contents.append({"role": "user", "parts": fn_responses})
    except Exception:
        async for ev, resp in _run_local_react_stream(ctx, question):
            yield ev, resp
        return

    async for ev, resp in _run_local_react_stream(ctx, question):
        yield ev, resp


async def _run_openai_compat_agent_stream(
    ctx: CausalToolContext,
    question: str,
    history: list[ChatMessage],
    api_key: str,
    provider: str,
) -> AsyncGenerator[tuple[CopilotStep, CopilotResponse | None], None]:
    """Supports OpenAI, Groq, OpenRouter, or any OpenAI-compatible chat/tools endpoint."""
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

    if provider == "groq":
        base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    else:
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    system_msg = (
        "You are Habit Detective, a warm, expert AI Habit Scientist & Personal Copilot built on top of a causal ML habit tracker. "
        f"Active tracker: {ctx.subject.name} | Goal: {ctx.subject.goal_title} | "
        f"Outcome metric: {ctx.subject.target_name} (higher_is_better={ctx.subject.higher_is_better}). "
        f"Tracked habit keys: {json.dumps(ctx.subject.feature_labels)}. Today's date is {datetime.now().strftime('%Y-%m-%d')}. "
        "You can answer ANY general question AND use your tools to inspect data, run causal/what-if simulations, log daily check-ins, "
        "start 6-day experiments, or create new trackers. Always explain clearly in plain English."
    )

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_msg}]
    for msg in history[-10:]:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": question})

    tools = _to_openai_tools()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    endpoint = f"{base_url.rstrip('/')}/chat/completions"

    try:
        async with httpx.AsyncClient(timeout=22.0) as client:
            for _ in range(6):
                r = await client.post(
                    endpoint,
                    headers=headers,
                    json={"model": model, "messages": messages, "tools": tools, "temperature": 0.35},
                )
                r.raise_for_status()
                choice = r.json()["choices"][0]["message"]
                messages.append(choice)
                tool_calls = choice.get("tool_calls") or []

                if not tool_calls:
                    answer = (choice.get("content") or "").strip() or "Done!"
                    followups = ["What should I change first?", "Log today's habits for me"]
                    final_step = _mk_step("final", answer, data={"suggested_followups": followups})
                    yield final_step, CopilotResponse(
                        subject_id=ctx.subject.id,
                        question=question,
                        mode="openai_tool_agent",
                        steps=steps,
                        final_answer=answer,
                        suggested_followups=followups,
                        refresh_ui=ctx.refresh_ui,
                        active_subject_id=ctx.active_subject_id,
                    )
                    return

                for tc in tool_calls:
                    fn = tc["function"]
                    t_name = fn["name"]
                    t_args = json.loads(fn.get("arguments") or "{}")
                    yield _mk_step("tool_call", FRIENDLY_TOOL_STATUS.get(t_name, "Analyzing..."), tool_name=t_name, tool_args=t_args), None
                    obs = await ctx.execute(t_name, t_args)
                    _mk_step("observation", "Completed.", tool_name=t_name, data=obs)
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(obs)})
    except Exception:
        async for ev, resp in _run_local_react_stream(ctx, question):
            yield ev, resp
        return

    async for ev, resp in _run_local_react_stream(ctx, question):
        yield ev, resp


async def run_copilot_stream(
    subject: SubjectSummary,
    entries: list[DailyEntry],
    question: str,
    history: list[ChatMessage] | None = None,
    api_key: str | None = None,
    provider: str = "auto",
    db_path: Path = DB_PATH,
) -> AsyncGenerator[tuple[CopilotStep, CopilotResponse | None], None]:
    ctx = CausalToolContext(subject, entries, db_path=db_path)
    hist = history or []
    resolved_provider, resolved_key = _resolve_llm_provider(api_key, provider)

    if resolved_provider == "gemini" and resolved_key:
        async for ev, resp in _run_gemini_agent_stream(ctx, question, hist, resolved_key):
            yield ev, resp
    elif resolved_provider in ("openai", "groq") and resolved_key:
        async for ev, resp in _run_openai_compat_agent_stream(ctx, question, hist, resolved_key, resolved_provider):
            yield ev, resp
    else:
        async for ev, resp in _run_local_react_stream(ctx, question):
            yield ev, resp


async def run_copilot(
    subject: SubjectSummary,
    entries: list[DailyEntry],
    question: str,
    history: list[ChatMessage] | None = None,
    api_key: str | None = None,
    provider: str = "auto",
    db_path: Path = DB_PATH,
) -> CopilotResponse:
    final_resp: CopilotResponse | None = None
    async for _, resp in run_copilot_stream(
        subject, entries, question, history=history, api_key=api_key, provider=provider, db_path=db_path
    ):
        if resp is not None:
            final_resp = resp
    assert final_resp is not None
    return final_resp
