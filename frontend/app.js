const state = {
  subjects: [],
  currentSubject: null,
  entries: [],
  report: null,
  experiments: [],
  parsedFeatures: {},
  apiKey: sessionStorage.getItem("gemini_api_key") || "",
  activeEventSource: null,
  copilotEventSource: null,
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function personaEmoji(id, target) {
  if (id.includes("sleep") || target.toLowerCase().includes("sleep")) return "😴";
  if (id.includes("migraine") || target.toLowerCase().includes("migraine")) return "🤕";
  if (id.includes("focus") || target.toLowerCase().includes("focus")) return "⚡";
  return "✨";
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(errText || `HTTP ${resp.status}`);
  }
  return resp.json();
}

/* -------------------- INIT & EVENTS -------------------- */

async function init() {
  bindEvents();
  el("entryDate").value = new Date().toISOString().slice(0, 10);
  await loadSubjects();
}

function bindEvents() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      el(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  el("mathModeToggle").addEventListener("change", (e) => {
    document.body.classList.toggle("show-math", e.target.checked);
  });

  el("runAgentBtn").addEventListener("click", () => runStreamingInvestigation());
  el("parseNoteBtn").addEventListener("click", () => handleParseNote());
  el("saveEntryBtn").addEventListener("click", () => handleSaveEntry());

  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => applyPresetNote(btn.dataset.preset));
  });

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
  el("copilotForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = el("copilotQuestion").value.trim();
    if (q) askCopilotStream(q);
  });
}

/* -------------------- SUBJECTS & ENTRIES -------------------- */

async function loadSubjects(preferredId = null) {
  state.subjects = await apiJson("/api/subjects");
  const targetId =
    preferredId ||
    (state.currentSubject && state.subjects.some((s) => s.id === state.currentSubject.id)
      ? state.currentSubject.id
      : state.subjects[0]?.id);

  renderPersonaPills(targetId);
  if (targetId) {
    await selectSubject(targetId);
  }
}

function renderPersonaPills(activeId) {
  const wrap = el("personaPills");
  wrap.innerHTML = state.subjects
    .map((s) => {
      const emoji = personaEmoji(s.id, s.target_name);
      const shortName = s.name.split("—")[0].trim();
      const activeClass = s.id === activeId ? "active" : "";
      return `
        <button type="button" class="persona-pill ${activeClass}" data-id="${escapeHtml(s.id)}">
          <span>${emoji} ${escapeHtml(shortName)}</span>
          <span class="persona-days">${s.n_days}d</span>
        </button>
      `;
    })
    .join("");

  wrap.querySelectorAll(".persona-pill").forEach((pill) => {
    pill.addEventListener("click", async () => {
      renderPersonaPills(pill.dataset.id);
      await selectSubject(pill.dataset.id);
    });
  });
}

async function selectSubject(subjectId) {
  state.currentSubject = state.subjects.find((s) => s.id === subjectId) || null;
  if (!state.currentSubject) return;

  el("subjectGoal").textContent = state.currentSubject.goal_title;
  el("subjectTarget").textContent = state.currentSubject.target_name;
  el("targetInputLabel").textContent = `${state.currentSubject.target_name} (${state.currentSubject.target_unit})`;

  const [entries, experiments] = await Promise.all([
    apiJson(`/api/subjects/${subjectId}/entries`),
    apiJson(`/api/subjects/${subjectId}/experiments`),
  ]);
  state.entries = entries;
  state.experiments = experiments;

  const avg = entries.length
    ? (entries.reduce((sum, e) => sum + e.target_value, 0) / entries.length).toFixed(1)
    : "—";
  el("avgScoreValue").textContent = entries.length ? `${avg}` : "—";
  el("avgScoreNote").textContent = entries.length
    ? `${entries.length}-day avg (${state.currentSubject.target_unit})`
    : "No days logged yet";

  updatePowerBadge(entries.length);
  initEmptyFeatureChips();
  renderCopilotChips(state.currentSubject);
  resetCopilotView();
  renderLedger();
  renderTimelineSVG(entries, []);
  await runStreamingInvestigation();
}

function updatePowerBadge(nDays) {
  const badge = el("powerBadge");
  if (nDays < 14) {
    badge.textContent = `${nDays} Days Logged · Need 14+`;
    badge.className = "badge badge-amber";
  } else if (nDays < 30) {
    badge.textContent = `${nDays} Days Logged · Moderate Data`;
    badge.className = "badge badge-indigo";
  } else {
    badge.textContent = `${nDays} Days Logged · Strong Data`;
    badge.className = "badge badge-mint";
  }
}

function applyPresetNote(kind) {
  const subj = state.currentSubject;
  if (!subj) return;
  const id = subj.id;
  if (kind === "bad") {
    if (id === "arjun_migraine") {
      el("rawNoteInput").value = "Migraine 8/10, slept 5h, 0.9L water, super stressed, skipped lunch, ate dark chocolate.";
    } else if (id === "elena_focus") {
      el("rawNoteInput").value = "Focus 4/10, slept 5.5h, morning sunlight 5 mins, sugary snack at 3pm.";
    } else {
      el("rawNoteInput").value = "Sleep quality 4.5/10, espresso at 4pm, high stress deadline, scrolled phone 75 mins, late dinner.";
    }
  } else {
    if (id === "arjun_migraine") {
      el("rawNoteInput").value = "Migraine 1.5/10, slept 8h, 2.8L water, calm day.";
    } else if (id === "elena_focus") {
      el("rawNoteInput").value = "Focus 8.8/10, slept 8h, morning sunlight 30 mins.";
    } else {
      el("rawNoteInput").value = "Sleep quality 8.5/10, calm day, no coffee, workout 45 mins, no screen.";
    }
  }
  handleParseNote();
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
      const friendly = labels[key];
      return `
        <label class="tag-pill" title="${escapeHtml(key)}">
          <span>${escapeHtml(friendly)}</span>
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

  el("parserModeBadge").textContent = "Reading note...";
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
    el("parserModeBadge").textContent = res.parser_mode === "llm_structured" ? "Gemini Extracted" : "Auto-Extracted";
    el("parserModeBadge").className = "badge badge-mint";
  } catch (err) {
    el("parserModeBadge").textContent = "Parse Error";
    el("parserModeBadge").className = "badge badge-rose";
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
    alert("Please enter a date and a numeric score (or type it in your note, like '7.5/10').");
    return;
  }

  document.querySelectorAll("#extractedChips input[data-feat]").forEach((inp) => {
    state.parsedFeatures[inp.dataset.feat] = parseFloat(inp.value || "0");
  });

  await apiJson(`/api/subjects/${state.currentSubject.id}/entries`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      date: dateVal,
      raw_note: rawNote || `Logged manually (${dateVal})`,
      target_value: targetVal,
      features: state.parsedFeatures,
    }),
  });

  el("rawNoteInput").value = "";
  await loadSubjects(state.currentSubject.id);
}

/* -------------------- STREAMING AI PIPELINE -------------------- */

function runStreamingInvestigation() {
  if (!state.currentSubject) return Promise.resolve();

  if (state.activeEventSource) {
    state.activeEventSource.close();
    state.activeEventSource = null;
  }

  const traceList = el("agentTraceList");
  traceList.innerHTML = "";
  el("agentStatusIndicator").textContent = "Checking...";
  el("agentStatusIndicator").className = "badge badge-indigo";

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
        el("agentStatusIndicator").textContent = "Complete ✓";
        el("agentStatusIndicator").className = "badge badge-mint";
        es.close();
        state.activeEventSource = null;
        resolve();
      }
    };

    es.onerror = () => {
      es.close();
      state.activeEventSource = null;
      el("agentStatusIndicator").textContent = "Error";
      el("agentStatusIndicator").className = "badge badge-rose";
      resolve();
    };
  });
}

function appendTraceStep(step) {
  const friendlyNames = {
    check_statistical_power: "Checked if enough days exist",
    detect_regime_shifts: "Scanned for sudden routine shifts",
    run_dml_causal_scan: "Removed overlap from other habits",
    apply_fdr_guardrail: "Filtered out random coincidences",
    audit_confounders_and_collinearity: "Caught false alarms & tied habits",
    design_micro_experiment: "Built 6-day tie-breaker plan",
  };

  const li = document.createElement("li");
  li.className = `step-item ${step.status}`;
  li.innerHTML = `
    <div class="step-num">${step.status === "warning" ? "!" : "✓"}</div>
    <div>
      <div class="step-title">${escapeHtml(friendlyNames[step.tool] || step.title)}</div>
      <div class="step-desc">${escapeHtml(step.summary)}</div>
    </div>
  `;
  el("agentTraceList").appendChild(li);
}

/* -------------------- REPORT RENDERING -------------------- */

function renderReport(report) {
  el("executiveSummary").textContent = buildFriendlyExecutiveText(report);
  el("analysisModeTag").textContent =
    report.analysis_mode === "llm_enhanced_agent" ? "Causal AI + Gemini" : "Causal AI (Local)";

  renderVerdictBuckets(report);
  renderTimelineSVG(state.entries, report.changepoints || []);
  renderFindingsCards(report.findings || [], report.higher_is_better);
  renderExperimentPanel(report.proposed_experiment);
}

function buildFriendlyExecutiveText(report) {
  if (report.power_status === "insufficient") {
    return `You have logged ${report.n_days} days so far. Log at least 14 days so the AI has enough evidence to separate real causes from random luck.`;
  }

  const confirmed = (report.findings || []).filter((f) => f.status === "confirmed");
  const confounded = (report.findings || []).filter((f) => f.status === "confounded");

  const lines = [];
  if (confirmed.length) {
    const top = confirmed[0];
    const helps =
      (top.partial_effect > 0 && report.higher_is_better) ||
      (top.partial_effect < 0 && !report.higher_is_better);
    const when = top.lag === 0 ? "the same day" : "the next day";
    lines.push(
      `Biggest real driver: ${top.label} (${helps ? "improves" : "worsens"} ${report.target_name} on ${when}).`
    );
  } else {
    lines.push(`No single habit stood out strongly enough yet over random daily ups and downs.`);
  }

  if (confounded.length) {
    const trap = confounded[0];
    lines.push(
      `Watch out for a false alarm: ${trap.label} looked suspicious at first, but it was actually explained by ${trap.explained_by.join(" & ")}.`
    );
  }

  if (report.changepoints?.length) {
    const cp = report.changepoints[report.changepoints.length - 1];
    lines.push(`A major routine shift happened around ${cp.date} (${cp.mean_before} → ${cp.mean_after}).`);
  }

  return lines.join(" ");
}

function renderVerdictBuckets(report) {
  const findings = report.findings || [];
  const confirmed = findings.filter((f) => f.status === "confirmed");
  const confounded = findings.filter((f) => f.status === "confounded");
  const collinear = findings.filter((f) => f.status === "collinear_ambiguous");

  el("bucketConfirmed").innerHTML = confirmed.length
    ? confirmed
        .map((f) => {
          const helps =
            (f.partial_effect > 0 && report.higher_is_better) ||
            (f.partial_effect < 0 && !report.higher_is_better);
          const tag = helps ? "👍 Helps" : "⚠️ Hurts";
          const lagTxt = f.lag === 0 ? "Same day" : "Next day";
          return `<div class="verdict-pill-item"><strong>${tag} · ${escapeHtml(f.label)}</strong><br><span style="color:var(--muted);">${lagTxt} · Real shift: ${f.partial_effect >= 0 ? "+" : ""}${f.partial_effect.toFixed(2)}</span></div>`;
        })
        .join("")
    : `<div class="verdict-empty">No strong triggers confirmed yet.</div>`;

  el("bucketConfounded").innerHTML = confounded.length
    ? confounded
        .map(
          (f) =>
            `<div class="verdict-pill-item"><strong>${escapeHtml(f.label)}</strong><br><span style="color:var(--muted);">Actually caused by ${escapeHtml(f.explained_by.join(" & "))}</span></div>`
        )
        .join("")
    : `<div class="verdict-empty">No misleading traps detected in this dataset.</div>`;

  el("bucketExperiment").innerHTML = collinear.length
    ? collinear
        .map(
          (f) =>
            `<div class="verdict-pill-item"><strong>${escapeHtml(f.label)}</strong><br><span style="color:var(--muted);">Happens alongside another habit — see 6-day test →</span></div>`
        )
        .join("")
    : `<div class="verdict-empty">All habits are independent enough—no test needed!</div>`;
}

function renderTimelineSVG(entries, changepoints) {
  const wrap = el("timelineChartWrap");
  const legend = el("timelineLegend");
  if (!entries.length) {
    wrap.innerHTML = `<div class="verdict-empty" style="padding:18px;">No days logged yet.</div>`;
    return;
  }

  const w = 780;
  const h = 220;
  const padL = 40;
  const padR = 18;
  const padT = 28;
  const padB = 30;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const vals = entries.map((e) => e.target_value);
  const minV = Math.min(...vals, 0);
  const maxV = Math.max(...vals, 10);
  const spanV = Math.max(1e-6, maxV - minV);
  const meanV = vals.reduce((a, b) => a + b, 0) / vals.length;

  const xAt = (i) => (entries.length === 1 ? padL + plotW / 2 : padL + (i / (entries.length - 1)) * plotW);
  const yAt = (v) => padT + plotH - ((v - minV) / spanV) * plotH;

  const linePts = entries.map((e, i) => `${xAt(i).toFixed(1)},${yAt(e.target_value).toFixed(1)}`);
  const pathD = linePts.map((pt, i) => `${i === 0 ? "M" : "L"}${pt}`).join(" ");
  const areaD = `${pathD} L${xAt(entries.length - 1).toFixed(1)},${(h - padB).toFixed(1)} L${xAt(0).toFixed(1)},${(h - padB).toFixed(1)} Z`;

  const yTicks = [minV, (minV + maxV) / 2, maxV];
  const gridSvg = yTicks
    .map((tv) => {
      const y = yAt(tv);
      return `
        <line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#e4ebf5" stroke-width="1" />
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-family="Plus Jakarta Sans, sans-serif" font-size="10.5" fill="#5b667a">${tv.toFixed(0)}</text>
      `;
    })
    .join("");

  let cpMarkers = "";
  changepoints.forEach((cp) => {
    const cx = xAt(cp.index);
    const up = cp.delta > 0;
    const color = up ? "#0CA678" : "#E03131";
    const bg = up ? "#E6FCF5" : "#FFF5F5";
    cpMarkers += `
      <line x1="${cx}" y1="${padT - 8}" x2="${cx}" y2="${h - padB}" stroke="${color}" stroke-width="2" stroke-dasharray="4,3" />
      <rect x="${Math.min(cx - 48, w - 134)}" y="4" width="124" height="19" rx="9" fill="${bg}" stroke="${color}" stroke-width="1" />
      <text x="${Math.min(cx + 14, w - 72)}" y="16.5" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="10" font-weight="700" fill="${color}">Shift ${cp.delta > 0 ? "+" : ""}${cp.delta}</text>
    `;
  });

  const higherGood = state.currentSubject?.higher_is_better ?? true;
  const dotsSvg = entries
    .map((e, i) => {
      const good = higherGood ? e.target_value >= meanV : e.target_value <= meanV;
      const dotColor = good ? "#0CA678" : "#E8590C";
      return `<circle class="day-node" data-idx="${i}" cx="${xAt(i).toFixed(1)}" cy="${yAt(e.target_value).toFixed(1)}" r="4.3" fill="${dotColor}" stroke="#ffffff" stroke-width="1.6" style="cursor:pointer;" />`;
    })
    .join("");

  wrap.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="auto" aria-label="Score Timeline">
      <defs>
        <linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#3B5BDB" stop-opacity="0.22" />
          <stop offset="100%" stop-color="#0CA678" stop-opacity="0.02" />
        </linearGradient>
      </defs>
      ${gridSvg}
      <path d="${areaD}" fill="url(#areaGrad)" />
      <path d="${pathD}" fill="none" stroke="#3B5BDB" stroke-width="2.4" stroke-linejoin="round" />
      ${cpMarkers}
      ${dotsSvg}
      <text x="${padL}" y="${h - 8}" font-family="Plus Jakarta Sans, sans-serif" font-size="10.5" fill="#5b667a">${entries[0].date}</text>
      <text x="${w - padR}" y="${h - 8}" text-anchor="end" font-family="Plus Jakarta Sans, sans-serif" font-size="10.5" fill="#5b667a">${entries[entries.length - 1].date}</text>
    </svg>
  `;

  legend.innerHTML = `
    <span class="legend-chip"><span style="width:9px;height:9px;border-radius:50%;background:#0CA678;display:inline-block;"></span> Better Day</span>
    <span class="legend-chip"><span style="width:9px;height:9px;border-radius:50%;background:#E8590C;display:inline-block;"></span> Tougher Day</span>
  `;

  wrap.querySelectorAll(".day-node").forEach((node) => {
    node.addEventListener("mouseenter", () => {
      const idx = parseInt(node.dataset.idx, 10);
      const entry = entries[idx];
      el("timelineHoverReadout").textContent = `📅 ${entry.date} — Score: ${entry.target_value} | "${entry.raw_note}"`;
    });
  });
}

function renderFindingsCards(findings, higherIsBetter) {
  const container = el("findingsList");
  if (!findings.length) {
    container.innerHTML = `<p class="card-desc">Log at least 14 days to unlock habit-by-habit causal impact bars.</p>`;
    return;
  }

  const maxScale = Math.max(1.0, ...findings.map((f) => Math.max(Math.abs(f.naive_corr), Math.abs(f.partial_effect))));

  const badgeMap = {
    confirmed: ["badge-mint", "✅ Real Trigger"],
    confounded: ["badge-amber", "🎭 False Alarm"],
    collinear_ambiguous: ["badge-violet", "🧪 Tied Habit"],
    rejected_noise: ["badge-soft", "💨 Random Noise"],
  };

  container.innerHTML = findings
    .map((f) => {
      const [bClass, bText] = badgeMap[f.status] || ["badge-soft", f.status];
      const when = f.lag === 0 ? "Same day" : "Next day";
      const naivePct = Math.min(100, (Math.abs(f.naive_corr) / maxScale) * 100);
      const realPct = Math.min(100, (Math.abs(f.partial_effect) / maxScale) * 100);

      const helps =
        (f.partial_effect > 0 && higherIsBetter) || (f.partial_effect < 0 && !higherIsBetter);
      const realColor =
        f.status === "confirmed"
          ? helps
            ? "#0CA678"
            : "#E03131"
          : f.status === "collinear_ambiguous"
          ? "#7048E8"
          : "#ADB5BD";

      let plainExplain = f.interpretation;
      if (f.status === "confirmed") {
        plainExplain = `${f.label} genuinely ${helps ? "improves" : "worsens"} ${
          state.currentSubject?.target_name || "your score"
        } (${when.toLowerCase()}) even after removing overlap from stress, sleep, and weekends.`;
      } else if (f.status === "confounded") {
        plainExplain = `At first glance ${f.label} looked linked, but once we accounted for ${f.explained_by.join(
          " & "
        )}, its real effect vanished.`;
      } else if (f.status === "rejected_noise") {
        plainExplain = `Too weak or inconsistent—likely just normal day-to-day noise.`;
      }

      return `
        <article class="habit-card status-${f.status}">
          <div class="habit-top">
            <div>
              <span class="habit-name">${escapeHtml(f.label)}</span>
              <span class="timing-tag">${when}</span>
            </div>
            <span class="badge ${bClass}">${bText}</span>
          </div>

          <div class="bar-compare">
            <span style="color:var(--muted);">Naive Guess</span>
            <div class="bar-track"><div class="bar-fill" style="width:${naivePct.toFixed(1)}%; background:#FFA94D;"></div></div>
            <span class="mono" style="text-align:right;">${f.naive_corr >= 0 ? "+" : ""}${f.naive_corr.toFixed(2)}</span>
          </div>

          <div class="bar-compare">
            <span style="font-weight:700;">True Effect</span>
            <div class="bar-track"><div class="bar-fill" style="width:${realPct.toFixed(1)}%; background:${realColor};"></div></div>
            <span class="mono" style="text-align:right; font-weight:700;">${f.partial_effect >= 0 ? "+" : ""}${f.partial_effect.toFixed(2)}</span>
          </div>

          <p class="habit-explain">${escapeHtml(plainExplain)}</p>
          ${
            f.status === "confirmed"
              ? `<button type="button" class="simulate-btn" data-habit-label="${escapeHtml(f.label)}">🔮 Simulate What-If for ${escapeHtml(f.label)}</button>`
              : ""
          }
          <div class="math-drawer">
            Naive Pearson r = ${f.naive_corr.toFixed(3)} (p=${f.naive_p_value.toFixed(4)}) · DML Partial β = ${f.partial_effect.toFixed(3)} [95% CI: ${f.ci_low.toFixed(2)}, ${f.ci_high.toFixed(2)}] · Perm p=${f.p_value.toFixed(4)} · BH-FDR q=${f.q_value_fdr.toFixed(4)}
          </div>
        </article>
      `;
    })
    .join("");

  container.querySelectorAll(".simulate-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const lbl = btn.dataset.habitLabel;
      const q = `What if I improve ${lbl}?`;
      el("copilotQuestion").value = q;
      el("copilotQuestion").scrollIntoView({ behavior: "smooth", block: "center" });
      askCopilotStream(q);
    });
  });
}

function renderExperimentPanel(proposed) {
  const saved = state.experiments[0] || null;
  const activeExp = saved || proposed;
  const body = el("experimentBody");
  const badge = el("experimentBadge");

  if (!activeExp) {
    badge.textContent = "Not Needed";
    badge.className = "badge badge-mint";
    body.innerHTML = `<p class="card-desc">All tracked habits vary independently enough—no tie-breaker challenge is needed right now.</p>`;
    return;
  }

  const isSaved = Boolean(saved);
  badge.textContent = activeExp.status === "active" ? "In Progress" : activeExp.status === "completed" ? "Completed" : "Suggested";
  badge.className = `badge ${activeExp.status === "active" ? "badge-mint" : "badge-violet"}`;

  const rowsHtml = (activeExp.schedule || [])
    .map(
      (s) => `
      <div class="exp-row">
        <span class="exp-day">${escapeHtml(s.day)}</span>
        <span><strong>${escapeHtml(s.arm)}:</strong> ${escapeHtml(s.instruction)}</span>
      </div>
    `
    )
    .join("");

  body.innerHTML = `
    <div style="font-weight:700; font-size:14.5px; margin-bottom:4px;">${escapeHtml(activeExp.title)}</div>
    <p class="card-desc" style="margin-bottom:10px;">${escapeHtml(activeExp.hypothesis)}</p>
    <div class="exp-schedule">${rowsHtml}</div>
    <div class="btn-row">
      ${
        !isSaved
          ? `<button id="activateExpBtn" class="btn btn-primary small" type="button">Start 6-Day Challenge</button>`
          : activeExp.status !== "completed"
          ? `<button id="completeExpBtn" class="btn btn-soft small" type="button">Mark Challenge Done</button>`
          : `<span class="badge badge-mint">Challenge Logged ✓</span>`
      }
    </div>
  `;

  if (!isSaved) {
    el("activateExpBtn").addEventListener("click", async () => {
      await apiJson(`/api/subjects/${state.currentSubject.id}/experiments`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...activeExp, status: "active" }),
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

/* -------------------- LEDGER, CSV & NEW TRACKER -------------------- */

function renderLedger() {
  const rows = [...state.entries].reverse();
  el("ledgerCount").textContent = `${rows.length} Days`;
  el("ledgerBody").innerHTML = rows
    .map((e) => {
      const chips = Object.entries(e.features || {})
        .map(([k, v]) => `<span class="badge badge-soft" style="margin:2px;">${escapeHtml(k)}: ${v}</span>`)
        .join("");
      return `
        <tr>
          <td class="mono">${escapeHtml(e.date)}</td>
          <td><span class="badge badge-indigo">${e.target_value}</span></td>
          <td>${chips}</td>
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
    el("csvImportStatus").textContent = `❌ ${data.detail}`;
    el("csvImportStatus").style.color = "var(--rose)";
    return;
  }
  el("csvImportStatus").textContent = `✅ Imported ${data.imported_rows} days into ${state.currentSubject.name}!`;
  el("csvImportStatus").style.color = "var(--mint)";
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

/* -------------------- BENCHMARK -------------------- */

async function runBenchmark() {
  const btn = el("runBenchmarkBtn");
  btn.textContent = "Running 15 Trials...";
  btn.disabled = true;

  try {
    const res = await apiJson("/api/benchmark?n_trials=15&n_days=50");
    el("benchmarkSummaryGrid").innerHTML = `
      <div class="bench-box">
        <div class="metric-label">TRUE CAUSES FOUND</div>
        <div class="bench-num">${(res.agent_recall * 100).toFixed(1)}%</div>
        <div class="card-desc">Naive guess: ${(res.naive_recall * 100).toFixed(1)}%</div>
      </div>
      <div class="bench-box">
        <div class="metric-label">FALSE ALARMS (LOWER = BETTER)</div>
        <div class="bench-num">${(res.agent_fdr * 100).toFixed(1)}%</div>
        <div class="card-desc">Naive guess: ${(res.naive_fdr * 100).toFixed(1)}%</div>
      </div>
      <div class="bench-box">
        <div class="metric-label">TRAPS CAUGHT & REJECTED</div>
        <div class="bench-num">${(res.agent_confounder_rejection_rate * 100).toFixed(1)}%</div>
        <div class="card-desc">Naive fooled: ${(res.naive_confounder_trap_rate * 100).toFixed(1)}%</div>
      </div>
      <div class="bench-box">
        <div class="metric-label">SIMULATIONS RUN</div>
        <div class="bench-num" style="color:var(--indigo);">${res.n_trials}</div>
        <div class="card-desc">50 days each · with lag &amp; noise</div>
      </div>
    `;

    el("benchmarkTableBody").innerHTML = res.trials
      .map(
        (t) => `
        <tr>
          <td class="mono">#${t.trial_id}</td>
          <td class="mono" style="font-size:11.5px;">${escapeHtml(t.naive_detected.join(", "))}</td>
          <td class="mono" style="font-size:11.5px; color:#087f5b;">${escapeHtml(t.agent_detected.join(", "))}</td>
          <td><span class="badge ${t.confounder_fooled_naive ? "badge-amber" : "badge-mint"}">${t.confounder_fooled_naive ? "Fooled!" : "Safe"}</span></td>
          <td><span class="badge ${t.confounder_rejected_agent ? "badge-mint" : "badge-rose"}">${t.confounder_rejected_agent ? "Caught & Rejected ✓" : "Missed"}</span></td>
        </tr>
      `
      )
      .join("");
  } finally {
    btn.textContent = "▶ Run 15-Trial Test";
    btn.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", init);

/* -------------------- REACT AGENT COPILOT -------------------- */

function formatInlineMd(text) {
  return escapeHtml(text).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
}

function renderCopilotChips(subject) {
  if (!subject) return;
  let prompts = [
    `Why did my worst ${subject.target_name} days happen?`,
    "What if I improve my #1 trigger?",
    "Did my routine shift at any point?",
    "Are any habits tied together for a 6-day test?",
  ];
  if (subject.id === "maya_sleep") {
    prompts = [
      "🎭 Is coffee really hurting my sleep, or is it stress?",
      "🔮 What if I cut screen time to 15 mins and lower stress to 2?",
      "🧪 Why are screen time and late dinner tied together?",
      "📉 Why did my worst sleep days happen?",
    ];
  } else if (subject.id === "arjun_migraine") {
    prompts = [
      "🍫 Is dark chocolate causing my migraines or is it a false alarm?",
      "🔮 What if I sleep 8 hours and drink 2.8L water?",
      "📉 Why did my worst migraine days happen?",
    ];
  } else if (subject.id === "elena_focus") {
    prompts = [
      "📈 What changed at my mid-month routine shift?",
      "🔮 What if I get 35 mins of morning sunlight?",
      "📉 Why did my focus drop on low days?",
    ];
  }

  const wrap = el("copilotPromptChips");
  wrap.innerHTML = prompts
    .map((p) => `<button type="button" class="copilot-chip" data-q="${escapeHtml(p)}">${escapeHtml(p)}</button>`)
    .join("");

  wrap.querySelectorAll(".copilot-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cleanQ = btn.dataset.q.replace(/^[^\w]+/, "").trim();
      el("copilotQuestion").value = cleanQ;
      askCopilotStream(cleanQ);
    });
  });
}

function resetCopilotView() {
  if (state.copilotEventSource) {
    state.copilotEventSource.close();
    state.copilotEventSource = null;
  }
  el("copilotQuestion").value = "";
  el("copilotStreamBox").style.display = "none";
  el("copilotSteps").innerHTML = "";
  el("copilotFinalAnswer").style.display = "none";
  el("copilotFinalAnswer").innerHTML = "";
  el("copilotFollowups").innerHTML = "";
  el("copilotModeBadge").textContent = "ReAct Agent Ready";
  el("copilotModeBadge").className = "badge badge-indigo";
}

function askCopilotStream(question) {
  if (!state.currentSubject) return;
  if (state.copilotEventSource) {
    state.copilotEventSource.close();
    state.copilotEventSource = null;
  }

  el("copilotStreamBox").style.display = "block";
  el("copilotSteps").innerHTML = "";
  el("copilotFinalAnswer").style.display = "none";
  el("copilotFollowups").innerHTML = "";
  el("copilotModeBadge").textContent = "Agent Thinking...";
  el("copilotModeBadge").className = "badge badge-amber";
  el("copilotAskBtn").disabled = true;

  const qs = new URLSearchParams({ question });
  if (state.apiKey) qs.set("api_key", state.apiKey);
  const url = `/api/subjects/${state.currentSubject.id}/ask/stream?${qs.toString()}`;

  const es = new EventSource(url);
  state.copilotEventSource = es;

  es.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "step") {
      renderCopilotStep(msg.step);
    } else if (msg.type === "final") {
      const resp = msg.response;
      el("copilotFinalAnswer").innerHTML = `<strong>🤖 Agent Verdict:</strong> ${formatInlineMd(resp.final_answer)}`;
      el("copilotFinalAnswer").style.display = "block";
      el("copilotModeBadge").textContent =
        resp.mode === "gemini_tool_agent" ? "Gemini Tool Agent ✓" : "Local ReAct Agent ✓";
      el("copilotModeBadge").className = "badge badge-mint";

      const fWrap = el("copilotFollowups");
      fWrap.innerHTML = (resp.suggested_followups || [])
        .map((fq) => `<button type="button" class="copilot-chip" data-q="${escapeHtml(fq)}">↪ ${escapeHtml(fq)}</button>`)
        .join("");
      fWrap.querySelectorAll(".copilot-chip").forEach((b) => {
        b.addEventListener("click", () => {
          el("copilotQuestion").value = b.dataset.q;
          askCopilotStream(b.dataset.q);
        });
      });

      el("copilotAskBtn").disabled = false;
      es.close();
      state.copilotEventSource = null;
    }
  };

  es.onerror = () => {
    el("copilotModeBadge").textContent = "Agent Error";
    el("copilotModeBadge").className = "badge badge-rose";
    el("copilotAskBtn").disabled = false;
    es.close();
    state.copilotEventSource = null;
  };
}

function renderCopilotStep(step) {
  const labels = {
    thought: "💭 THOUGHT",
    tool_call: "🛠️ TOOL CALL",
    observation: "📊 OBSERVATION",
    reflection: "🔄 REFLECTION",
  };
  const tagText = labels[step.kind] || step.kind.toUpperCase();

  let extraJson = "";
  if (step.kind === "tool_call" && step.tool_args && Object.keys(step.tool_args).length) {
    extraJson = `<div class="react-json">args: ${escapeHtml(JSON.stringify(step.tool_args))}</div>`;
  } else if (step.kind === "observation" && step.data && Object.keys(step.data).length) {
    const compact = JSON.stringify(step.data).slice(0, 220);
    extraJson = `<div class="react-json">${escapeHtml(compact)}${compact.length >= 220 ? "..." : ""}</div>`;
  }

  const div = document.createElement("div");
  div.className = `react-step kind-${step.kind}`;
  div.innerHTML = `
    <span class="react-tag">${tagText}</span>
    <div style="flex:1; min-width:0;">
      <div>${formatInlineMd(step.content)}</div>
      ${extraJson}
    </div>
  `;
  el("copilotSteps").appendChild(div);
}
