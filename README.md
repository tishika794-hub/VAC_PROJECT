# N=1 Causal Fieldbook — Personal Causal Discovery & Micro-Experiment Agent

An **Agentic AI + Causal Machine Learning** application that helps everyday people discover what *actually* drives their sleep, migraines, energy, or focus—without getting fooled by **confounders, delayed (`t-1`) effects, or random noise**.

Built with a **Swiss Editorial Lab Notebook** UI (zero generic AI templates, zero external chart libraries—custom SVG trajectories and forest plots).

---

## Why This Is Different From a Standard Chatbot or Naive Correlation App

| Problem in Personal Tracking | Naive Apps / LLM Wrappers | N=1 Causal Fieldbook |
|---|---|---|
| **Confounder Traps** | *"You drank coffee on bad sleep days -> coffee ruined your sleep"* | **Cross-Fitted Double/Debiased ML (RidgeCV)** controls for stress, weekend schedule, and prior-day covariates (`t-1`) |
| **Multiple-Testing Noise** | Checking 12 habits across 45 days creates false positives by chance | **Benjamini-Hochberg FDR Control** (`q <= 0.10`) + **500-iteration permutation tests** |
| **Delayed Causes** | Only checks same-day (`t`) habits | Strictly causal lag matrix (`t` and `t-1`) catches next-day effects without future leakage |
| **Entangled Habits** | Guesses between two habits that always happen together | Detects high collinearity and designs a **6-day ABBAAB crossover N=1 micro-trial** |
| **Routine Shifts** | Averages everything together | **Binary Segmentation Change-Point Detection** spots baseline regime shifts |

---

## Architecture

```mermaid
flowchart TD
    A["Plain-Text Field Note / CSV"] --> B["Hybrid NLP Extractor (Deterministic + Optional Gemini)"]
    B --> C["SQLite Chronological Ledger"]
    C --> D["Step 1: Statistical Power Gate (N >= 14)"]
    D --> E["Step 2: Binary Segmentation Change-Point Scan"]
    E --> F["Step 3: Cross-Fitted DML (5-Fold RidgeCV + Permutation Test)"]
    F --> G["Step 4: Benjamini-Hochberg FDR Filter"]
    G --> H["Step 5: Confounder & Collinearity Audit"]
    H -->|Collinear Pair Found| I["Step 6: ABBAAB Crossover Micro-Trial Designer"]
    H --> J["SSE Live Trace + Custom SVG Forest Plot"]
    I --> J
```

---

## Synthetic Ground-Truth Benchmark (`eval_causal.py`)

Evaluated across **15 synthetic 50-day trials** with a planted direct cause, a `t-1` lagged cause, a hidden confounder driving a spurious decoy habit, and two pure Gaussian noise variables:

| Method | True Cause Recall | False Discovery Rate (Lower is Better) | Confounder Trap vs. Rejection |
|---|---|---|---|
| **Naive Pearson (`p < 0.05`)** | 100.0% | 33.8% | Fooled in **100.0%** of trials |
| **Debiased Causal Agent (DML + BH-FDR)** | **97.8%** | **8.3%** | Rejected confounder in **100.0%** of trials |

---

## Quickstart

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

* **Zero API key required:** The entire ML causal engine, change-point detector, and deterministic NLP extractor run locally out of the box with 3 pre-seeded 45-day dossiers (*Maya — Sleep & Recovery*, *Arjun — Migraine Triggers*, *Elena — Deep Focus*).
* **Optional Gemini Enhancement:** Click **API Key** in the top bar (or set `GEMINI_API_KEY`) to enable LLM-assisted note extraction and narrative briefs.

### Run Tests & Benchmark

```bash
python -m unittest discover -s tests -v
python eval_causal.py
```
