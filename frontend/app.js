const state = {
  subjects: [],
  currentSubject: null,
  entries: [],
  report: null,
  experiments: [],
  parsedFeatures: {},
  apiKey: sessionStorage.getItem("gemini_api_key") || "",
  activeEventSource: null,
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(errText || `HTTP ${resp.status}`);
  }
  return resp.json();
}

/* -------------------- INIT & NAVIGATION -------------------- */

async function init() {
  bindEvents();
  el("entryDate").value = new Date().toISOString().slice(0, 10);
  await loadSubjects();
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      el(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  el("subjectSelect").addEventListener("change", async (e) => {
    await selectSubject(e.target.value);
  });

  el("runAgentBtn").addEventListener("click", () => runStreamingInvestigation());
  el("parseNoteBtn").addEventListener("click", () => handleParseNote());
  el("saveEntryBtn").addEventListener("click", () => handleSaveEntry());

  el("newSubjectBtn").addEventListener("click", () => el("newSubjectModal").showModal());
  el("closeSubjectModal").addEventListener("click", () => el("newSubjectModal").close());
  el("newSubjectForm").addEventListener("submit", handleCreateSubject);

  el("apiSettingsBtn").addEventListener("click", () => {
    el("geminiApiKeyInput").value = state.apiKey;
    el("apiModal").showModal();
  });
  el("closeApiModal").addEventListener("click", () => el("apiModal").close());
  el("clearApiKeyBtn").addEventListener("click", () => {
    state.apiKey = "";
    sessionStorage.removeItem("gemini_api_key");
    el("geminiApiKeyInput").value = "";
    el("apiModal").close();
  });
  el("apiKeyForm").addEventListener("submit", (e) => {
    e.preventDefault();
    state.apiKey = el("geminiApiKeyInput").value.trim();
    if (state.apiKey) {
      sessionStorage.setItem("gemini_api_key", state.apiKey);
    } else {
      sessionStorage.removeItem("gemini_api_key");
    }
    el("apiModal").close();
  });

  el("csvUploadForm").addEventListener("submit", handleCsvImport);
  el("runBenchmarkBtn").addEventListener("click", () => runBenchmark());
}

/* -------------------- SUBJECTS & ENTRIES -------------------- */

async function loadSubjects(preferredId = null) {
  state.subjects = await apiJson("/api/subjects");
  const sel = el("subjectSelect");
  sel.innerHTML = state.subjects
    .map((s) => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name)} (${s.n_days}d)</option>`)
    .join("");

  const targetId =
    preferredId ||
    (state.currentSubject && state.subjects.some((s) => s.id === state.currentSubject.id)
      ? state.currentSubject.id
      : state.subjects[0]?.id);

  if (targetId) {
    sel.value = targetId;
    await selectSubject(targetId);
  }
}

async function selectSubject(subjectId) {
  state.currentSubject = state.subjects.find((s) => s.id === subjectId) || null;
  if (!state.currentSubject) return;

  el("subjectGoal").textContent = state.currentSubject.goal_title;
  el("subjectTarget").textContent = `${state.currentSubject.target_name} (${state.currentSubject.target_unit})`;
  el("targetInputLabel").textContent = state.currentSubject.target_name.toUpperCase().slice(0, 14);

  const [entries, experiments] = await Promise.all([
    apiJson(`/api/subjects/${subjectId}/entries`),
    apiJson(`/api/subjects/${subjectId}/experiments`),
  ]);
  state.entries = entries;
  state.experiments = experiments;

  updatePowerBadge(entries.length);
  initEmptyFeatureChips();
  renderLedger();
  renderTimelineSVG(entries, []);
  await runStreamingInvestigation();
}

function updatePowerBadge(nDays) {
  const badge = el("powerBadge");
  if (nDays < 14) {
    badge.textContent = `N = ${nDays}d · INSUFFICIENT (<14)`;
    badge.style.color = "var(--amber)";
  } else if (nDays < 30) {
    badge.textContent = `N = ${nDays}d · MODERATE POWER`;
    badge.style.color = "var(--cobalt)";
  } else {
    badge.textContent = `N = ${nDays}d · ADEQUATE POWER`;
    badge.style.color = "var(--teal)";
  }
}

function initEmptyFeatureChips() {
  state.parsedFeatures = {};
  const labels = state.currentSubject?.feature_labels || {};
  for (const key of Object.keys(labels)) {
    state.parsedFeatures[key] = 0;
  }
  renderFeatureChips();
}

function renderFeatureChips() {
  const labels = state.currentSubject?.feature_labels || {};
  const wrap = el("extractedChips");
  wrap.innerHTML = Object.keys(labels)
    .map((key) => {
      const val = state.parsedFeatures[key] ?? 0;
      return `
        <label class="habit-chip" title="${escapeHtml(labels[key])}">
          <span>${escapeHtml(key)}</span>
          <input type="number" step="0.1" data-feat="${escapeHtml(key)}" value="${val}" />
        </label>
      `;
    })
    .join("");

  wrap.querySelectorAll("input[data-feat]").forEach((inp) => {
    inp.addEventListener("change", (e) => {
      state.parsedFeatures[e.target.dataset.feat] = parseFloat(e.target.value || "0");
    });
  });
}

async function handleParseNote() {
  if (!state.currentSubject) return;
  const rawNote = el("rawNoteInput").value.trim();
  if (!rawNote) return;

  el("parserModeBadge").textContent = "PARSING...";
  try {
    const res = await apiJson(`/api/subjects/${state.currentSubject.id}/parse-note`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_note: rawNote, api_key: state.apiKey || null }),
    });
    if (res.target_value !== null && res.target_value !== undefined) {
      el("entryTarget").value = res.target_value;
    }
    for (const [k, v] of Object.entries(res.features || {})) {
      state.parsedFeatures[k] = v;
    }
    renderFeatureChips();
    el("parserModeBadge").textContent = res.parser_mode === "llm_structured" ? "GEMINI PARSED" : "NLP EXTRACTED";
  } catch (err) {
    el("parserModeBadge").textContent = "PARSE ERR";
    console.error(err);
  }
}

async function handleSaveEntry() {
  if (!state.currentSubject) return;
  const dateVal = el("entryDate").value;
  const rawNote = el("rawNoteInput").value.trim();
  let targetVal = parseFloat(el("entryTarget").value);

  if (Number.isNaN(targetVal) && rawNote) {
    await handleParseNote();
    targetVal = parseFloat(el("entryTarget").value);
  }
  if (!dateVal || Number.isNaN(targetVal)) {
    alert("Please enter both a date and a numeric outcome score (or include it in the note).");
    return;
  }

  // Gather latest chip inputs
  document.querySelectorAll("#extractedChips input[data-feat]").forEach((inp) => {
    state.parsedFeatures[inp.dataset.feat] = parseFloat(inp.value || "0");
  });

  await apiJson(`/api/subjects/${state.currentSubject.id}/entries`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      date: dateVal,
      raw_note: rawNote || `Manual entry (${dateVal})`,
      target_value: targetVal,
      features: state.parsedFeatures,
    }),
  });

  el("rawNoteInput").value = "";
  await loadSubjects(state.currentSubject.id);
}

/* -------------------- STREAMING AGENT INVESTIGATION -------------------- */

function runStreamingInvestigation() {
  if (!state.currentSubject) return Promise.resolve();

  if (state.activeEventSource) {
    state.activeEventSource.close();
    state.activeEventSource = null;
  }

  const traceList = el("agentTraceList");
  traceList.innerHTML = "";
  el("agentStatusIndicator").textContent = "INVESTIGATING...";
  el("agentStatusIndicator").className = "mono-pill collinear_ambiguous";

  const qs = state.apiKey ? `?api_key=${encodeURIComponent(state.apiKey)}` : "";
  const url = `/api/subjects/${state.currentSubject.id}/investigate/stream${qs}`;

  return new Promise((resolve) => {
    const es = new EventSource(url);
    state.activeEventSource = es;

    es.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "step") {
        appendTraceStep(msg.step);
      } else if (msg.type === "report") {
        state.report = msg.report;
        renderReport(msg.report);
        el("agentStatusIndicator").textContent = "VERIFIED";
        el("agentStatusIndicator").className = "mono-pill confirmed";
        es.close();
        state.activeEventSource = null;
        resolve();
      }
    };

    es.onerror = () => {
      es.close();
      state.activeEventSource = null;
      el("agentStatusIndicator").textContent = "ERROR";
      resolve();
    };
  });
}

function appendTraceStep(step) {
  const li = document.createElement("li");
  li.className = `trace-item ${step.status}`;
  li.innerHTML = `
    <div class="trace-head">
      <span>0${step.step} · ${escapeHtml(step.title)}</span>
      <span>${escapeHtml(step.tool)}</span>
    </div>
    <div class="trace-summary">${escapeHtml(step.summary)}</div>
  `;
  el("agentTraceList").appendChild(li);
}

/* -------------------- REPORT RENDERING (CUSTOM SVG) -------------------- */

function renderReport(report) {
  el("executiveSummary").textContent = report.executive_summary;
  el("analysisModeTag").textContent =
    report.analysis_mode === "llm_enhanced_agent" ? "DML + BH-FDR + GEMINI" : "DML + BH-FDR (LOCAL)";

  renderTimelineSVG(state.entries, report.changepoints || []);
  renderFindingsForest(report.findings || []);
  renderExperimentPanel(report.proposed_experiment);
}

function renderTimelineSVG(entries, changepoints) {
  const wrap = el("timelineChartWrap");
  const legend = el("timelineLegend");
  if (!entries.length) {
    wrap.innerHTML = `<div class="muted-copy" style="padding:18px;">No observations recorded yet.</div>`;
    return;
  }

  const w = 780;
  const h = 210;
  const padL = 38;
  const padR = 16;
  const padT = 22;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const vals = entries.map((e) => e.target_value);
  const minV = Math.min(...vals, 0);
  const maxV = Math.max(...vals, 10);
  const spanV = Math.max(1e-6, maxV - minV);

  const xAt = (i) => (entries.length === 1 ? padL + plotW / 2 : padL + (i / (entries.length - 1)) * plotW);
  const yAt = (v) => padT + plotH - ((v - minV) / spanV) * plotH;

  // Build regime baseline segments from changepoints
  const breaks = [0, ...changepoints.map((cp) => cp.index), entries.length];
  let regimeLines = "";
  for (let b = 0; b < breaks.length - 1; b++) {
    const s = breaks[b];
    const e = breaks[b + 1];
    const segVals = vals.slice(s, e);
    if (!segVals.length) continue;
    const mean = segVals.reduce((a, c) => a + c, 0) / segVals.length;
    const yMean = yAt(mean);
    regimeLines += `<line x1="${xAt(s)}" y1="${yMean}" x2="${xAt(e - 1)}" y2="${yMean}" stroke="#136F52" stroke-width="1.5" stroke-dasharray="4,3" opacity="0.65" />`;
  }

  let cpMarkers = "";
  changepoints.forEach((cp) => {
    const cx = xAt(cp.index);
    cpMarkers += `
      <line x1="${cx}" y1="${padT - 6}" x2="${cx}" y2="${h - padB}" stroke="#B91C1C" stroke-width="1.4" stroke-dasharray="3,3" />
      <rect x="${Math.min(cx + 4, w - 125)}" y="${padT - 4}" width="116" height="16" fill="#FCEAEA" stroke="#B91C1C" stroke-width="0.8" />
      <text x="${Math.min(cx + 8, w - 121)}" y="${padT + 7}" font-family="IBM Plex Mono, monospace" font-size="9" fill="#B91C1C">SHIFT ${cp.delta > 0 ? "+" : ""}${cp.delta} (z=${cp.z_score})</text>
    `;
  });

  // Grid ticks
  const yTicks = [minV, (minV + maxV) / 2, maxV];
  const gridSvg = yTicks
    .map((tv) => {
      const y = yAt(tv);
      return `
        <line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#D7D0C3" stroke-width="0.8" />
        <text x="${padL - 6}" y="${y + 3}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="9" fill="#625D54">${tv.toFixed(1)}</text>
      `;
    })
    .join("");

  const pathD = entries
    .map((e, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(e.target_value).toFixed(1)}`)
    .join(" ");

  const dotsSvg = entries
    .map((e, i) => {
      return `<circle class="day-node" data-idx="${i}" cx="${xAt(i).toFixed(1)}" cy="${yAt(e.target_value).toFixed(1)}" r="3.6" fill="#181715" stroke="#FCFAF5" stroke-width="1.2" style="cursor:pointer;" />`;
    })
    .join("");

  const startDate = entries[0].date;
  const endDate = entries[entries.length - 1].date;

  wrap.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="auto" aria-label="Outcome Timeline">
      ${gridSvg}
      ${regimeLines}
      <path d="${pathD}" fill="none" stroke="#181715" stroke-width="1.7" />
      ${cpMarkers}
      ${dotsSvg}
      <text x="${padL}" y="${h - 8}" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="#625D54">${startDate}</text>
      <text x="${w - padR}" y="${h - 8}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="#625D54">${endDate}</text>
    </svg>
  `;

  legend.innerHTML = `
    <span class="legend-item">Regime Mean (- -)</span>
    ${changepoints.length ? `<span class="legend-item" style="color:var(--red);">● ${changepoints.length} Shift(s)</span>` : ""}
  `;

  wrap.querySelectorAll(".day-node").forEach((node) => {
    node.addEventListener("mouseenter", () => {
      const idx = parseInt(node.dataset.idx, 10);
      const entry = entries[idx];
      el("timelineHoverReadout").textContent = `${entry.date} | Outcome: ${entry.target_value} | Note: ${entry.raw_note}`;
    });
  });
}

function renderFindingsForest(findings) {
  const container = el("findingsList");
  if (!findings.length) {
    container.innerHTML = `<p class="muted-copy">At least 14 chronological days are required to compute confounder-adjusted partial effects.</p>`;
    return;
  }

  // Scale forest axis cleanly across all effects & CIs
  const maxAbs = Math.max(
    1.2,
    ...findings.flatMap((f) => [Math.abs(f.naive_corr), Math.abs(f.ci_low), Math.abs(f.ci_high), Math.abs(f.partial_effect)])
  );

  const svgW = 280;
  const svgH = 26;
  const midX = svgW / 2;
  const scale = (val) => midX + (val / maxAbs) * (svgW / 2 - 14);

  const statusLabels = {
    confirmed: "CONFIRMED CAUSAL",
    confounded: "CONFOUNDER TRAP",
    collinear_ambiguous: "COLLINEAR · TEST",
    rejected_noise: "NOISE (FDR REJECTED)",
  };

  container.innerHTML = findings
    .map((f) => {
      const xZero = scale(0);
      const xNaive = scale(f.naive_corr);
      const xEff = scale(f.partial_effect);
      const xLow = scale(f.ci_low);
      const xHigh = scale(f.ci_high);

      const dotColor =
        f.status === "confirmed"
          ? "#136F52"
          : f.status === "confounded"
          ? "#B45309"
          : f.status === "collinear_ambiguous"
          ? "#1E40AF"
          : "#625D54";

      const lagLabel = f.lag === 0 ? "Same Day (t)" : `Prior Day (t-${f.lag})`;

      return `
        <article class="finding-row status-${f.status}">
          <div class="finding-top">
            <div>
              <span class="finding-name">${escapeHtml(f.label)}</span>
              <span class="lag-tag">${lagLabel}</span>
            </div>
            <span class="mono-pill ${f.status}">${statusLabels[f.status] || f.status}</span>
          </div>
          <div class="finding-metrics">
            <div class="metric-nums">
              Naive r: <strong>${f.naive_corr >= 0 ? "+" : ""}${f.naive_corr.toFixed(2)}</strong> (p=${f.naive_p_value.toFixed(3)})<br/>
              Partial β: <strong>${f.partial_effect >= 0 ? "+" : ""}${f.partial_effect.toFixed(2)}</strong> (q=${f.q_value_fdr.toFixed(3)})
            </div>
            <svg viewBox="0 0 ${svgW} ${svgH}" width="100%" height="${svgH}">
              <line x1="8" y1="${svgH / 2}" x2="${svgW - 8}" y2="${svgH / 2}" stroke="#D7D0C3" stroke-width="1" />
              <line x1="${xZero}" y1="3" x2="${xZero}" y2="${svgH - 3}" stroke="#181715" stroke-width="1" stroke-dasharray="2,2" />
              <line x1="${xLow}" y1="${svgH / 2}" x2="${xHigh}" y2="${svgH / 2}" stroke="${dotColor}" stroke-width="2.2" />
              <circle cx="${xNaive}" cy="${svgH / 2}" r="4.2" fill="none" stroke="#B45309" stroke-width="1.6" />
              <circle cx="${xEff}" cy="${svgH / 2}" r="4.5" fill="${dotColor}" />
            </svg>
          </div>
          <p class="finding-note">${escapeHtml(f.interpretation)}</p>
        </article>
      `;
    })
    .join("");
}

function renderExperimentPanel(proposed) {
  const saved = state.experiments[0] || null;
  const activeExp = saved || proposed;
  const body = el("experimentBody");
  const badge = el("experimentBadge");

  if (!activeExp) {
    badge.textContent = "NOT NEEDED";
    badge.className = "mono-pill muted";
    body.innerHTML = `<p class="muted-copy">Current habits are sufficiently independent—no crossover intervention required.</p>`;
    return;
  }

  const isSaved = Boolean(saved);
  badge.textContent = activeExp.status.toUpperCase();
  badge.className = `mono-pill ${activeExp.status === "active" ? "confirmed" : "collinear_ambiguous"}`;

  const rowsHtml = (activeExp.schedule || [])
    .map(
      (s) => `
      <div class="schedule-row">
        <span class="schedule-day">${escapeHtml(s.day)}</span>
        <span class="mono" style="font-size:11px; color:var(--ink-muted);">${escapeHtml(s.date)}</span>
        <span><strong>${escapeHtml(s.arm)}:</strong> ${escapeHtml(s.instruction)}</span>
      </div>
    `
    )
    .join("");

  body.innerHTML = `
    <h3 class="experiment-title">${escapeHtml(activeExp.title)}</h3>
    <p class="muted-copy">${escapeHtml(activeExp.hypothesis)}</p>
    <div class="schedule-grid">${rowsHtml}</div>
    <div class="checkin-actions">
      ${
        !isSaved
          ? `<button id="activateExpBtn" class="btn-primary small" type="button">Accept & Start 6-Day Trial</button>`
          : activeExp.status !== "completed"
          ? `<button id="completeExpBtn" class="btn-outline small" type="button">Mark Trial Completed</button>`
          : `<span class="mono-pill confirmed">TRIAL LOGGED</span>`
      }
    </div>
  `;

  if (!isSaved) {
    el("activateExpBtn").addEventListener("click", async () => {
      const toSave = { ...activeExp, status: "active" };
      await apiJson(`/api/subjects/${state.currentSubject.id}/experiments`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(toSave),
      });
      state.experiments = await apiJson(`/api/subjects/${state.currentSubject.id}/experiments`);
      renderExperimentPanel(proposed);
    });
  } else if (activeExp.status !== "completed") {
    el("completeExpBtn").addEventListener("click", async () => {
      await apiJson(`/api/experiments/${activeExp.id}?status=completed`, { method: "PATCH" });
      state.experiments = await apiJson(`/api/subjects/${state.currentSubject.id}/experiments`);
      renderExperimentPanel(proposed);
    });
  }
}

/* -------------------- LEDGER, CSV & CREATE SUBJECT -------------------- */

function renderLedger() {
  const rows = [...state.entries].reverse();
  el("ledgerCount").textContent = `${rows.length} ROWS`;
  el("ledgerBody").innerHTML = rows
    .map((e) => {
      const featText = Object.entries(e.features || {})
        .map(([k, v]) => `${k}:${v}`)
        .join(" · ");
      return `
        <tr>
          <td class="mono">${escapeHtml(e.date)}</td>
          <td class="mono"><strong>${e.target_value}</strong></td>
          <td class="mono" style="font-size:11px;">${escapeHtml(featText)}</td>
          <td>${escapeHtml(e.raw_note)}</td>
        </tr>
      `;
    })
    .join("");
}

async function handleCsvImport(e) {
  e.preventDefault();
  if (!state.currentSubject) return;
  const fileInput = el("csvFile");
  if (!fileInput.files.length) return;

  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("date_col", el("csvDateCol").value.trim());
  fd.append("target_col", el("csvTargetCol").value.trim());

  const resp = await fetch(`/api/subjects/${state.currentSubject.id}/import-csv`, {
    method: "POST",
    body: fd,
  });
  const data = await resp.json();
  if (!resp.ok) {
    el("csvImportStatus").textContent = `Error: ${data.detail}`;
    el("csvImportStatus").style.color = "var(--red)";
    return;
  }
  el("csvImportStatus").textContent = `Imported ${data.imported_rows} rows into ${state.currentSubject.name}.`;
  el("csvImportStatus").style.color = "var(--teal)";
  await loadSubjects(state.currentSubject.id);
}

async function handleCreateSubject(e) {
  e.preventDefault();
  const feats = el("newSubjFeatures")
    .value.split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const featureLabels = {};
  for (const f of feats) {
    featureLabels[f] = f.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }

  const created = await apiJson("/api/subjects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: el("newSubjName").value.trim(),
      goal_title: el("newSubjGoal").value.trim(),
      target_name: el("newSubjTarget").value.trim(),
      target_unit: "/ 10",
      higher_is_better: el("newSubjHigher").value === "true",
      feature_labels: featureLabels,
    }),
  });
  el("newSubjectModal").close();
  await loadSubjects(created.id);
}

/* -------------------- SYNTHETIC BENCHMARK -------------------- */

async function runBenchmark() {
  const btn = el("runBenchmarkBtn");
  btn.textContent = "Running 15 Trials...";
  btn.disabled = true;

  try {
    const res = await apiJson("/api/benchmark?n_trials=15&n_days=50");
    el("benchmarkSummaryGrid").innerHTML = `
      <div class="bench-stat">
        <span class="micro-label">CAUSAL AGENT RECALL</span>
        <div class="bench-val" style="color:var(--teal);">${(res.agent_recall * 100).toFixed(1)}%</div>
        <div class="bench-sub">Naive Pearson: ${(res.naive_recall * 100).toFixed(1)}%</div>
      </div>
      <div class="bench-stat">
        <span class="micro-label">FALSE DISCOVERY RATE (LOWER BETTER)</span>
        <div class="bench-val" style="color:var(--teal);">${(res.agent_fdr * 100).toFixed(1)}%</div>
        <div class="bench-sub">Naive Pearson: ${(res.naive_fdr * 100).toFixed(1)}%</div>
      </div>
      <div class="bench-stat">
        <span class="micro-label">CONFOUNDER REJECTION RATE</span>
        <div class="bench-val" style="color:var(--teal);">${(res.agent_confounder_rejection_rate * 100).toFixed(1)}%</div>
        <div class="bench-sub">Naive trapped: ${(res.naive_confounder_trap_rate * 100).toFixed(1)}%</div>
      </div>
      <div class="bench-stat">
        <span class="micro-label">TRIALS EVALUATED</span>
        <div class="bench-val">${res.n_trials}</div>
        <div class="bench-sub">50 days each · lag-0 & lag-1</div>
      </div>
    `;

    el("benchmarkTableBody").innerHTML = res.trials
      .map(
        (t) => `
        <tr>
          <td class="mono">#${t.trial_id}</td>
          <td class="mono" style="font-size:11px;">${escapeHtml(t.naive_detected.join(", "))}</td>
          <td class="mono" style="font-size:11px; color:var(--teal);">${escapeHtml(t.agent_detected.join(", "))}</td>
          <td><span class="mono-pill ${t.confounder_fooled_naive ? "confounded" : "confirmed"}">${t.confounder_fooled_naive ? "YES · FOOLED" : "NO"}</span></td>
          <td><span class="mono-pill ${t.confounder_rejected_agent ? "confirmed" : "confounded"}">${t.confounder_rejected_agent ? "YES · REJECTED" : "MISSED"}</span></td>
        </tr>
      `
      )
      .join("");
  } finally {
    btn.textContent = "Run 15 Synthetic Trials";
    btn.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", init);
