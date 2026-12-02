from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .database import DB_PATH, create_subject, init_db, list_subjects, upsert_entry
from .schemas import DailyEntryCreate, SubjectCreate


def seed_if_empty(db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    if list_subjects(db_path):
        return

    _seed_maya_sleep(db_path)
    _seed_arjun_migraine(db_path)
    _seed_elena_focus(db_path)


def _seed_maya_sleep(db_path: Path) -> None:
    """
    45-day sleep log with:
    - True driver: stress_level (harmful), exercise_mins (beneficial)
    - Confounder trap: late_caffeine happens on high-stress deadline days -> looks harmful naively,
      but partial effect disappears once stress_level is controlled.
    - Collinear pair: screen_mins_night & late_dinner move together (r ~ 0.78) and affect sleep ->
      prompts an N=1 crossover micro-trial.
    - Pure noise: herbal_tea -> rejected by BH-FDR.
    """
    create_subject(
        SubjectCreate(
            name="Maya L. — Sleep & Recovery",
            goal_title="Find why deep sleep crashes mid-week",
            target_name="Sleep Quality",
            target_unit="/ 10",
            higher_is_better=True,
            feature_labels={
                "stress_level": "Work Stress (1-5)",
                "late_caffeine": "Caffeine After 3pm",
                "screen_mins_night": "Screen Time After 10pm (m)",
                "late_dinner": "Dinner After 9:30pm",
                "exercise_mins": "Daytime Exercise (m)",
                "herbal_tea": "Chamomile Tea",
            },
        ),
        subject_id="maya_sleep",
        db_path=db_path,
    )

    rng = np.random.default_rng(101)
    start = datetime(2026, 10, 18)

    for i in range(45):
        dt = start + timedelta(days=i)
        is_wknd = dt.weekday() >= 5

        stress = float(np.clip(rng.normal(2.2 if is_wknd else 3.4, 1.05), 1.0, 5.0))
        # Confounder trap: caffeine driven heavily by stress
        caff_prob = 1.0 / (1.0 + np.exp(-(1.9 * (stress - 3.0))))
        late_caffeine = float(rng.random() < caff_prob)

        # Collinear pair: shared evening habit bundle (r > 0.90) where Maya
        # almost always has late dinner and high late screen time on the same nights
        late_night_bundle = float(rng.random() < 0.45)
        screen_mins = float(
            np.clip(
                (76 if late_night_bundle else 18) + rng.normal(0, 5),
                5,
                110,
            )
        )
        late_dinner = late_night_bundle if rng.random() > 0.04 else (1.0 - late_night_bundle)

        exercise = float(np.clip(rng.normal(38 if is_wknd else 24, 15), 0, 75))
        herbal_tea = float(rng.random() < 0.45)

        # True structural equation: stress (-), exercise (+), screen_mins (-)
        sleep_q = (
            8.3
            - 0.85 * (stress - 2.5)
            + 0.032 * exercise
            - 0.020 * screen_mins
            - 0.08 * late_caffeine  # tiny direct effect, mostly confounded by stress
            + rng.normal(0, 0.42)
        )
        sleep_q = round(float(np.clip(sleep_q, 1.5, 9.8)), 1)

        note_parts = [f"sleep quality {sleep_q}/10", f"stress {round(stress, 1)}/5"]
        if late_caffeine:
            note_parts.append("espresso at 4pm")
        if screen_mins > 55:
            note_parts.append(f"scrolled phone {int(screen_mins)} mins late")
        if late_dinner:
            note_parts.append("late dinner")
        if exercise >= 25:
            note_parts.append(f"workout {int(exercise)} mins")
        if herbal_tea:
            note_parts.append("chamomile tea")

        upsert_entry(
            "maya_sleep",
            DailyEntryCreate(
                date=dt.strftime("%Y-%m-%d"),
                raw_note=", ".join(note_parts).capitalize() + ".",
                target_value=sleep_q,
                features={
                    "stress_level": round(stress, 2),
                    "late_caffeine": late_caffeine,
                    "screen_mins_night": round(screen_mins, 0),
                    "late_dinner": late_dinner,
                    "exercise_mins": round(exercise, 0),
                    "herbal_tea": herbal_tea,
                },
            ),
            db_path=db_path,
        )


def _seed_arjun_migraine(db_path: Path) -> None:
    """
    45-day migraine log with:
    - Lag-1 causal trigger: prior night's short sleep_hours (t-1) triggers next-day migraine!
    - Same-day causal trigger: low water_liters (dehydration) + high stress_level.
    - Confounder trap: dark_chocolate eaten on stressful days -> looks correlated naively,
      but disappears when stress_level is controlled.
    """
    create_subject(
        SubjectCreate(
            name="Arjun P. — Migraine Triggers",
            goal_title="Isolate true migraine triggers vs. food myths",
            target_name="Migraine Severity",
            target_unit="/ 10",
            higher_is_better=False,
            feature_labels={
                "sleep_hours": "Sleep Duration (hrs)",
                "water_liters": "Water Intake (L)",
                "stress_level": "Work Stress (1-5)",
                "skipped_meal": "Skipped Lunch",
                "dark_chocolate": "Ate Dark Chocolate",
            },
        ),
        subject_id="arjun_migraine",
        db_path=db_path,
    )

    rng = np.random.default_rng(202)
    start = datetime(2026, 10, 18)

    prev_sleep = 7.4
    for i in range(45):
        dt = start + timedelta(days=i)
        sleep_hrs = float(np.clip(rng.normal(7.0, 1.05), 4.5, 9.2))
        water = float(np.clip(rng.normal(2.1, 0.65), 0.7, 3.6))
        stress = float(np.clip(rng.normal(2.9, 1.15), 1.0, 5.0))
        skipped_meal = float(rng.random() < 0.25)

        # Confounder trap: stress drives comfort dark chocolate
        choc_prob = 1.0 / (1.0 + np.exp(-(1.8 * (stress - 3.1))))
        dark_choc = float(rng.random() < choc_prob)

        # True causal model: yesterday's sleep_hours (lag 1!) + today's dehydration + stress
        migraine = (
            6.2
            - 1.35 * (prev_sleep - 7.0)
            - 1.60 * (water - 2.0)
            + 0.85 * (stress - 2.8)
            + 0.8 * skipped_meal
            + rng.normal(0, 0.55)
        )
        migraine = round(float(np.clip(migraine, 0.0, 10.0)), 1)

        note = (
            f"Migraine {migraine}/10, slept {sleep_hrs:.1f}h, "
            f"{water:.1f}L water, stress {stress:.1f}/5"
            + (", skipped lunch" if skipped_meal else "")
            + (", ate dark chocolate" if dark_choc else "")
            + "."
        )

        upsert_entry(
            "arjun_migraine",
            DailyEntryCreate(
                date=dt.strftime("%Y-%m-%d"),
                raw_note=note,
                target_value=migraine,
                features={
                    "sleep_hours": round(sleep_hrs, 2),
                    "water_liters": round(water, 2),
                    "stress_level": round(stress, 2),
                    "skipped_meal": skipped_meal,
                    "dark_chocolate": dark_choc,
                },
            ),
            db_path=db_path,
        )
        prev_sleep = sleep_hrs


def _seed_elena_focus(db_path: Path) -> None:
    """
    45-day deep focus log with:
    - Clear mid-month Change-Point on Day 23 when Elena adopted morning sunlight walks.
    - True drivers: morning_sunlight_mins + sleep_hours.
    - Noise habit: lo_fi_music (no real effect).
    """
    create_subject(
        SubjectCreate(
            name="Elena R. — Deep Focus",
            goal_title="Measure what actually boosted afternoon focus",
            target_name="Deep Focus Score",
            target_unit="/ 10",
            higher_is_better=True,
            feature_labels={
                "morning_sunlight_mins": "Morning Sunlight Walk (m)",
                "sleep_hours": "Sleep Duration (hrs)",
                "afternoon_sugar": "Sugary Snack (3pm)",
                "lo_fi_music": "Lo-Fi Playlist",
            },
        ),
        subject_id="elena_focus",
        db_path=db_path,
    )

    rng = np.random.default_rng(303)
    start = datetime(2026, 10, 18)

    for i in range(45):
        dt = start + timedelta(days=i)
        # Regime shift starting Day 23
        sunlight = (
            float(np.clip(rng.normal(28, 6), 10, 45))
            if i >= 22
            else float(np.clip(rng.normal(6, 4), 0, 15))
        )
        sleep_hrs = float(np.clip(rng.normal(7.1, 0.85), 5.0, 9.0))
        sugar = float(rng.random() < 0.35)
        lofi = float(rng.random() < 0.50)

        focus = (
            4.6
            + 0.085 * sunlight
            + 0.72 * (sleep_hrs - 6.5)
            - 0.95 * sugar
            + rng.normal(0, 0.45)
        )
        focus = round(float(np.clip(focus, 1.0, 9.9)), 1)

        note = (
            f"Focus {focus}/10, slept {sleep_hrs:.1f}h, "
            f"morning sunlight {int(sunlight)} mins"
            + (", sugary snack at 3pm" if sugar else "")
            + (", lo-fi music" if lofi else "")
            + "."
        )

        upsert_entry(
            "elena_focus",
            DailyEntryCreate(
                date=dt.strftime("%Y-%m-%d"),
                raw_note=note,
                target_value=focus,
                features={
                    "morning_sunlight_mins": round(sunlight, 0),
                    "sleep_hours": round(sleep_hrs, 2),
                    "afternoon_sugar": sugar,
                    "lo_fi_music": lofi,
                },
            ),
            db_path=db_path,
        )
