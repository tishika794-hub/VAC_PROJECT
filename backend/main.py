from __future__ import annotations

import asyncio
import csv
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from eval_causal import run_synthetic_benchmark

from .agent import run_investigation, run_investigation_stream
from .copilot import run_copilot, run_copilot_stream
from .database import (
    create_subject,
    get_subject,
    list_entries,
    list_experiments,
    list_subjects,
    save_experiment,
    update_experiment_status,
    upsert_entry,
)
from .schemas import (
    CopilotRequest,
    CopilotResponse,
    DailyEntry,
    DailyEntryCreate,
    MicroExperiment,
    ParseNoteRequest,
    ParseNoteResponse,
    SubjectCreate,
    SubjectSummary,
)
from .nlp_extractor import parse_daily_note
from .seed_data import seed_if_empty


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    seed_if_empty()
    yield
seed_if_empty()

app = FastAPI(
    title="N=1 Causal Fieldbook",
    description="Personal Causal Discovery & Active Micro-Experimentation Agent",
    version="1.0.0",
    lifespan=lifespan,
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/subjects", response_model=list[SubjectSummary])
async def api_list_subjects() -> list[SubjectSummary]:
    return list_subjects()


@app.post("/api/subjects", response_model=SubjectSummary)
async def api_create_subject(payload: SubjectCreate) -> SubjectSummary:
    return create_subject(payload)


@app.get("/api/subjects/{subject_id}/entries", response_model=list[DailyEntry])
async def api_list_entries(subject_id: str) -> list[DailyEntry]:
    if not get_subject(subject_id):
        raise HTTPException(status_code=404, detail="Subject not found")
    return list_entries(subject_id)


@app.post("/api/subjects/{subject_id}/parse-note", response_model=ParseNoteResponse)
async def api_parse_note(subject_id: str, payload: ParseNoteRequest) -> ParseNoteResponse:
    subject = get_subject(subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")
    return await parse_daily_note(
        raw_note=payload.raw_note,
        known_features=subject.feature_labels,
        target_name=subject.target_name,
        api_key=payload.api_key,
    )


@app.post("/api/subjects/{subject_id}/entries", response_model=DailyEntry)
async def api_upsert_entry(subject_id: str, payload: DailyEntryCreate) -> DailyEntry:
    if not get_subject(subject_id):
        raise HTTPException(status_code=404, detail="Subject not found")
    return upsert_entry(subject_id, payload)


@app.post("/api/subjects/{subject_id}/import-csv")
async def api_import_csv(
    subject_id: str,
    file: UploadFile = File(...),
    date_col: str = Form("date"),
    target_col: str = Form("target"),
) -> dict[str, Any]:
    subject = get_subject(subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")

    raw_bytes = await file.read()
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV appears empty or lacks headers")

    if date_col not in reader.fieldnames or target_col not in reader.fieldnames:
        raise HTTPException(
            status_code=400,
            detail=f"CSV must contain '{date_col}' and '{target_col}'. Found: {reader.fieldnames}",
        )

    imported = 0
    for row in reader:
        d_val = (row.get(date_col) or "").strip()
        t_raw = (row.get(target_col) or "").strip()
        if not d_val or not t_raw:
            continue
        try:
            t_num = float(t_raw)
        except ValueError:
            continue

        feats: dict[str, float] = {}
        for col in reader.fieldnames:
            if col in (date_col, target_col, "raw_note"):
                continue
            raw_v = (row.get(col) or "").strip()
            if not raw_v:
                continue
            try:
                feats[col] = float(raw_v)
            except ValueError:
                if raw_v.lower() in ("true", "yes", "y"):
                    feats[col] = 1.0
                elif raw_v.lower() in ("false", "no", "n"):
                    feats[col] = 0.0

        upsert_entry(
            subject_id,
            DailyEntryCreate(
                date=d_val,
                raw_note=(row.get("raw_note") or f"Imported CSV row ({d_val})"),
                target_value=t_num,
                features=feats,
            ),
        )
        imported += 1

    return {"imported_rows": imported, "subject_id": subject_id}


@app.post("/api/subjects/{subject_id}/investigate")
async def api_investigate(subject_id: str, api_key: str | None = Query(None)):
    subject = get_subject(subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")
    entries = list_entries(subject_id)
    return await run_investigation(subject, entries, api_key=api_key)


@app.get("/api/subjects/{subject_id}/investigate/stream")
async def api_investigate_stream(subject_id: str, api_key: str | None = Query(None)) -> StreamingResponse:
    subject = get_subject(subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")
    entries = list_entries(subject_id)

    async def event_generator():
        async for step_event, report in run_investigation_stream(subject, entries, api_key=api_key):
            if report is None:
                payload = json.dumps({"type": "step", "step": step_event.model_dump()})
                yield f"data: {payload}\n\n"
                await asyncio.sleep(0.08)
            else:
                payload = json.dumps({"type": "report", "report": report.model_dump()})
                yield f"data: {payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/subjects/{subject_id}/experiments", response_model=list[MicroExperiment])
async def api_list_experiments(subject_id: str) -> list[MicroExperiment]:
    if not get_subject(subject_id):
        raise HTTPException(status_code=404, detail="Subject not found")
    return list_experiments(subject_id)


@app.post("/api/subjects/{subject_id}/experiments", response_model=MicroExperiment)
async def api_save_experiment(subject_id: str, exp: MicroExperiment) -> MicroExperiment:
    if not get_subject(subject_id):
        raise HTTPException(status_code=404, detail="Subject not found")
    return save_experiment(exp)


@app.patch("/api/experiments/{exp_id}")
async def api_update_experiment(exp_id: str, status: str = Query(...)) -> dict[str, str]:
    if status not in ("proposed", "active", "completed"):
        raise HTTPException(status_code=400, detail="Invalid experiment status")
    update_experiment_status(exp_id, status)
    return {"id": exp_id, "status": status}


@app.get("/api/benchmark")
async def api_benchmark(n_trials: int = Query(12, ge=5, le=30), n_days: int = Query(50, ge=30, le=90)):
    return await asyncio.to_thread(run_synthetic_benchmark, n_trials=n_trials, n_days=n_days)


@app.get("/api/llm-status")
async def api_llm_status() -> dict[str, Any]:
    from .copilot import _resolve_llm_provider

    provider, key = _resolve_llm_provider(None, "auto")
    return {"configured": bool(key), "provider": provider}


@app.post("/api/subjects/{subject_id}/ask", response_model=CopilotResponse)
async def api_ask_copilot(subject_id: str, payload: CopilotRequest) -> CopilotResponse:
    subject = get_subject(subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")
    entries = list_entries(subject_id)
    return await run_copilot(
        subject,
        entries,
        payload.question,
        history=payload.history,
        api_key=payload.api_key,
        provider=payload.provider,
    )


@app.post("/api/subjects/{subject_id}/ask/stream")
async def api_ask_copilot_stream_post(subject_id: str, payload: CopilotRequest) -> StreamingResponse:
    subject = get_subject(subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")
    entries = list_entries(subject_id)

    async def event_generator():
        async for step, resp in run_copilot_stream(
            subject,
            entries,
            payload.question,
            history=payload.history,
            api_key=payload.api_key,
            provider=payload.provider,
        ):
            if resp is None:
                if step.kind == "tool_call":
                    msg = json.dumps({"type": "status", "message": step.content})
                    yield f"data: {msg}\n\n"
                    await asyncio.sleep(0.05)
            else:
                msg = json.dumps({"type": "final", "response": resp.model_dump()})
                yield f"data: {msg}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/subjects/{subject_id}/ask/stream")
async def api_ask_copilot_stream(
    subject_id: str,
    question: str = Query(..., min_length=1),
    api_key: str | None = Query(None),
) -> StreamingResponse:
    subject = get_subject(subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")
    entries = list_entries(subject_id)

    async def event_generator():
        async for step, resp in run_copilot_stream(subject, entries, question, api_key=api_key):
            if resp is None:
                if step.kind == "tool_call":
                    payload = json.dumps({"type": "status", "message": step.content})
                    yield f"data: {payload}\n\n"
                    await asyncio.sleep(0.05)
            else:
                payload = json.dumps({"type": "final", "response": resp.model_dump()})
                yield f"data: {payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
