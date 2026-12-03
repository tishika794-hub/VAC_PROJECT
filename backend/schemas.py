from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


FindingStatus = Literal[
    "confirmed",
    "confounded",
    "collinear_ambiguous",
    "rejected_noise",
    "insufficient_data",
]


class DailyEntryCreate(BaseModel):
    date: str = Field(..., description="ISO date YYYY-MM-DD")
    raw_note: str = Field("", description="Plain-text daily log")
    target_value: float = Field(..., description="Outcome score for the day")
    features: dict[str, float] = Field(default_factory=dict)


class DailyEntry(DailyEntryCreate):
    id: int | None = None


class ParseNoteRequest(BaseModel):
    raw_note: str
    subject_id: str | None = None
    api_key: str | None = None


class ParseNoteResponse(BaseModel):
    target_value: float | None = None
    features: dict[str, float]
    extracted_tags: list[str]
    parser_mode: Literal["deterministic_nlp", "llm_structured"]
    confidence: float


class SubjectSummary(BaseModel):
    id: str
    name: str
    goal_title: str
    target_name: str
    target_unit: str
    higher_is_better: bool
    feature_labels: dict[str, str]
    n_days: int
    last_updated: str | None = None


class SubjectCreate(BaseModel):
    name: str
    goal_title: str
    target_name: str
    target_unit: str = "score (1-10)"
    higher_is_better: bool = True
    feature_labels: dict[str, str] = Field(default_factory=dict)


class CausalFinding(BaseModel):
    feature: str
    label: str
    lag: int
    naive_corr: float
    naive_p_value: float
    partial_effect: float
    std_error: float
    ci_low: float
    ci_high: float
    p_value: float
    q_value_fdr: float
    status: FindingStatus
    explained_by: list[str] = Field(default_factory=list)
    interpretation: str


class ChangePoint(BaseModel):
    index: int
    date: str
    mean_before: float
    mean_after: float
    delta: float
    z_score: float


class CollinearPair(BaseModel):
    feature_a: str
    label_a: str
    feature_b: str
    label_b: str
    correlation: float
    reason: str


class MicroExperiment(BaseModel):
    id: str
    subject_id: str
    title: str
    hypothesis: str
    variable_a: str
    variable_b: str
    schedule: list[dict[str, str]]
    status: Literal["proposed", "active", "completed"] = "proposed"
    created_at: str


class AgentStepEvent(BaseModel):
    step: int
    tool: str
    title: str
    status: Literal["running", "completed", "warning"]
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class InvestigationReport(BaseModel):
    subject_id: str
    n_days: int
    power_status: Literal["insufficient", "moderate", "adequate"]
    target_name: str
    higher_is_better: bool
    findings: list[CausalFinding]
    changepoints: list[ChangePoint]
    collinear_pairs: list[CollinearPair]
    proposed_experiment: MicroExperiment | None = None
    executive_summary: str
    agent_trace: list[AgentStepEvent]
    analysis_mode: Literal["statistical_agent", "llm_enhanced_agent"]


class BenchmarkTrialResult(BaseModel):
    trial_id: int
    n_days: int
    true_causes: list[str]
    confounders: list[str]
    naive_detected: list[str]
    agent_detected: list[str]
    naive_false_positives: int
    agent_false_positives: int
    confounder_fooled_naive: bool
    confounder_rejected_agent: bool


class BenchmarkSummary(BaseModel):
    n_trials: int
    naive_recall: float
    naive_fdr: float
    naive_confounder_trap_rate: float
    agent_recall: float
    agent_fdr: float
    agent_confounder_rejection_rate: float
    trials: list[BenchmarkTrialResult]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class CopilotRequest(BaseModel):
    question: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    api_key: str | None = None
    provider: Literal["auto", "gemini", "openai", "groq"] = "auto"


class CopilotStep(BaseModel):
    step: int
    kind: Literal["thought", "tool_call", "observation", "reflection", "final"]
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    content: str
    data: dict[str, Any] = Field(default_factory=dict)


class CopilotResponse(BaseModel):
    subject_id: str
    question: str
    mode: Literal["gemini_tool_agent", "openai_tool_agent", "local_react_agent"]
    steps: list[CopilotStep] = Field(default_factory=list)
    final_answer: str
    suggested_followups: list[str] = Field(default_factory=list)
    refresh_ui: bool = False
    active_subject_id: str | None = None
