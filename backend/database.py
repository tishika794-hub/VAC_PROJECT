from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path

from .schemas import DailyEntry, DailyEntryCreate, MicroExperiment, SubjectCreate, SubjectSummary
import os
DB_PATH = (
    Path("/tmp/fieldbook.db")
    if os.getenv("VERCEL")
    else Path(__file__).resolve().parent.parent / "data" / "fieldbook.db"
)

def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS subjects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                goal_title TEXT NOT NULL,
                target_name TEXT NOT NULL,
                target_unit TEXT NOT NULL,
                higher_is_better INTEGER NOT NULL,
                feature_labels_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_id TEXT NOT NULL,
                date TEXT NOT NULL,
                raw_note TEXT NOT NULL,
                target_value REAL NOT NULL,
                features_json TEXT NOT NULL,
                UNIQUE(subject_id, date),
                FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                subject_id TEXT NOT NULL,
                title TEXT NOT NULL,
                hypothesis TEXT NOT NULL,
                variable_a TEXT NOT NULL,
                variable_b TEXT NOT NULL,
                schedule_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def list_subjects(db_path: Path = DB_PATH) -> list[SubjectSummary]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT s.*, COUNT(e.id) AS n_days, MAX(e.date) AS last_updated
            FROM subjects s
            LEFT JOIN entries e ON s.id = e.subject_id
            GROUP BY s.id
            ORDER BY s.rowid ASC
            """
        ).fetchall()
        return [
            SubjectSummary(
                id=r["id"],
                name=r["name"],
                goal_title=r["goal_title"],
                target_name=r["target_name"],
                target_unit=r["target_unit"],
                higher_is_better=bool(r["higher_is_better"]),
                feature_labels=json.loads(r["feature_labels_json"]),
                n_days=int(r["n_days"]),
                last_updated=r["last_updated"],
            )
            for r in rows
        ]
    finally:
        conn.close()


def get_subject(subject_id: str, db_path: Path = DB_PATH) -> SubjectSummary | None:
    conn = get_connection(db_path)
    try:
        r = conn.execute(
            """
            SELECT s.*, COUNT(e.id) AS n_days, MAX(e.date) AS last_updated
            FROM subjects s
            LEFT JOIN entries e ON s.id = e.subject_id
            WHERE s.id = ?
            GROUP BY s.id
            """,
            (subject_id,),
        ).fetchone()
        if not r:
            return None
        return SubjectSummary(
            id=r["id"],
            name=r["name"],
            goal_title=r["goal_title"],
            target_name=r["target_name"],
            target_unit=r["target_unit"],
            higher_is_better=bool(r["higher_is_better"]),
            feature_labels=json.loads(r["feature_labels_json"]),
            n_days=int(r["n_days"]),
            last_updated=r["last_updated"],
        )
    finally:
        conn.close()


def create_subject(payload: SubjectCreate, subject_id: str | None = None, db_path: Path = DB_PATH) -> SubjectSummary:
    sid = subject_id or f"subj_{uuid.uuid4().hex[:8]}"
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO subjects (id, name, goal_title, target_name, target_unit, higher_is_better, feature_labels_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sid,
                payload.name,
                payload.goal_title,
                payload.target_name,
                payload.target_unit,
                1 if payload.higher_is_better else 0,
                json.dumps(payload.feature_labels),
            ),
        )
        conn.commit()
    finally:
        conn.close()
    subj = get_subject(sid, db_path)
    assert subj is not None
    return subj


def list_entries(subject_id: str, db_path: Path = DB_PATH) -> list[DailyEntry]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM entries WHERE subject_id = ? ORDER BY date ASC",
            (subject_id,),
        ).fetchall()
        return [
            DailyEntry(
                id=r["id"],
                date=r["date"],
                raw_note=r["raw_note"],
                target_value=float(r["target_value"]),
                features=json.loads(r["features_json"]),
            )
            for r in rows
        ]
    finally:
        conn.close()


def upsert_entry(subject_id: str, entry: DailyEntryCreate, db_path: Path = DB_PATH) -> DailyEntry:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO entries (subject_id, date, raw_note, target_value, features_json)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(subject_id, date) DO UPDATE SET
                raw_note = excluded.raw_note,
                target_value = excluded.target_value,
                features_json = excluded.features_json
            """,
            (
                subject_id,
                entry.date,
                entry.raw_note,
                float(entry.target_value),
                json.dumps(entry.features),
            ),
        )
        # Also ensure any newly introduced feature keys are registered on subject
        subj = conn.execute("SELECT feature_labels_json FROM subjects WHERE id = ?", (subject_id,)).fetchone()
        if subj:
            labels = json.loads(subj["feature_labels_json"])
            updated = False
            for k in entry.features:
                if k not in labels:
                    labels[k] = k.replace("_", " ").title()
                    updated = True
            if updated:
                conn.execute(
                    "UPDATE subjects SET feature_labels_json = ? WHERE id = ?",
                    (json.dumps(labels), subject_id),
                )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM entries WHERE subject_id = ? AND date = ?",
            (subject_id, entry.date),
        ).fetchone()
        return DailyEntry(
            id=row["id"],
            date=row["date"],
            raw_note=row["raw_note"],
            target_value=float(row["target_value"]),
            features=json.loads(row["features_json"]),
        )
    finally:
        conn.close()


def list_experiments(subject_id: str, db_path: Path = DB_PATH) -> list[MicroExperiment]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM experiments WHERE subject_id = ? ORDER BY created_at DESC",
            (subject_id,),
        ).fetchall()
        return [
            MicroExperiment(
                id=r["id"],
                subject_id=r["subject_id"],
                title=r["title"],
                hypothesis=r["hypothesis"],
                variable_a=r["variable_a"],
                variable_b=r["variable_b"],
                schedule=json.loads(r["schedule_json"]),
                status=r["status"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
    finally:
        conn.close()


def save_experiment(exp: MicroExperiment, db_path: Path = DB_PATH) -> MicroExperiment:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO experiments
            (id, subject_id, title, hypothesis, variable_a, variable_b, schedule_json, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                exp.id,
                exp.subject_id,
                exp.title,
                exp.hypothesis,
                exp.variable_a,
                exp.variable_b,
                json.dumps(exp.schedule),
                exp.status,
                exp.created_at,
            ),
        )
        conn.commit()
        return exp
    finally:
        conn.close()


def update_experiment_status(exp_id: str, status: str, db_path: Path = DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("UPDATE experiments SET status = ? WHERE id = ?", (status, exp_id))
        conn.commit()
    finally:
        conn.close()
