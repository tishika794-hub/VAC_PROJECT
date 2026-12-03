const state = {
  subjects: [],
  currentSubject: null,
  entries: [],
  report: null,
  experiments: [],
  parsedFeatures: {},
  chatHistory: [],
  apiKey: sessionStorage.getItem("llm_api_key") || "",
  provider: sessionStorage.getItem("llm_provider") || "auto",
  serverLlm: { configured: false, provider: "local" },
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

function formatRichText(text) {
  return escapeHtml(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\n/g, "<br>");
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
  await refreshLlmStatus();
  await loadSubjects();
}

async function refreshLlmStatus() {
  try {
    state.serverLlm = await apiJson("/api/llm-status");
  } catch {
    state.serverLlm = { configured: false, provider: "local" };
  }
  updateLlmPill();
}

function updateLlmPill() {
  const pill = el("llmStatusPill");
  const hasLocalKey = Boolean(state.apiKey);
  if (hasLocalKey || state.serverLlm.configured) {
    const prov = hasLocalKey
      ? state.provider !== "auto"
        ? state.provider
        : state.apiKey.startsWith("AIza")
        ? "Gemini"
        : state.apiKey.startsWith("gsk_")
        ? "Groq"
        : "OpenAI"
      : state.serverLlm.provider;
    pill.textContent = `✦ ${String(prov).toUpperCase()} LLM Active`;
    pill.className = "badge badge-mint";
  } else {
    pill.textContent = "Offline Data Mode";
    pill.className = "badge badge-indigo";
  }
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

  el("parseNoteBtn").addEventListener("click", () => handleParseNote());
  el("saveEntryBtn").addEventListener("click", () => handleSaveEntry());

  el("clearChatBtn").addEventListener("click", () => {
    state.chatHistory = [];
    renderWelcomeMessage();
  });

  el("copilotForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = el("copilotQuestion").value.trim();
    if (q) sendChatMessage(q);
  });

  el("newSubjectBtn").addEventListener("click", () => el("newSubjectModal").showModal());
  el("closeSubjectModal").addEventListener("click", () => el("newSubjectModal").close());
  el("newSubjectForm").addEventListener("submit", handleCreateSubject);

  el("apiSettingsBtn").addEventListener("click", () => {
    el("geminiApiKeyInput").value = state.apiKey;
    el("llmProviderSelect").value = state.provider;
    el("apiModal").showModal();
  });
  el("closeApiModal").addEventListener("click", () => el("apiModal").close());
  el("clearApiKeyBtn").addEventListener("click", () => {
    state.apiKey = "";
    state.provider = "auto";
    sessionStorage.removeItem("llm_api_key");
    sessionStorage.removeItem("llm_provider");
    el("geminiApiKeyInput").value = "";
    updateLlmPill();
    el("apiModal").close();
  });
  el("apiKeyForm").addEventListener("submit", (e) => {
    e.preventDefault();
    state.apiKey = el("geminiApiKeyInput").value.trim();
    state.provider = el("llmProviderSelect").value;
    if (state.apiKey) {
      sessionStorage.setItem("llm_api_key", state.apiKey);
      sessionStorage.setItem("llm_provider", state.provider);
    } else {
      sessionStorage.removeItem("llm_api_key");
      sessionStorage.removeItem("llm_provider");
    }
    updateLlmPill();
    el("apiModal").close();
  });

  el("csvUploadForm").addEventListener("submit", handleCsvImport);
  el("runBenchmarkBtn").addEventListener("click", () => runBenchmark());
}

/* -------------------- SUBJECTS & ENTRIES -------------------- */

async function loadSubjects(preferredId = null, resetChat = true) {
  state.subjects = await apiJson("/api/subjects");
  const targetId =
    preferredId ||
    (state.currentSubject && state.subjects.some((s) => s.id === state.currentSubject.id)
      ? state.currentSubject.id
      : state.subjects[0]?.id);

  renderPersonaPills(targetId);
  if (targetId) {
    await selectSubject(targetId, resetChat);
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
      await selectSubject(pill.dataset.id, true);
    });
  });
}

async function selectSubject(subjectId, resetChat = true) {
  state.currentSubject = state.subjects.find((s) => s.id === subjectId) || null;
  if (!state.currentSubject) return;

  el("subjectGoal").textContent = state.currentSubject.goal_title;
  el("subjectTargetBadge").textContent = `Tracking: ${state.currentSubject.target_name}`;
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
  el("avgScoreLine").textContent = entries.length
    ? `${entries.length}-day avg: ${avg} ${state.currentSubject.target_unit} · Hover any dot for details`
    : "No days logged yet";

  updatePowerBadge(entries.length);
  initEmptyFeatureChips();
  renderCopilotChips(state.currentSubject);
  renderLedger();
  renderTimelineSVG(entries, []);

  if (resetChat) {
    state.chatHistory = [];
    el("chatMessages").innerHTML = "";
  }

  await runSilentInvestigation(resetChat);
}

function updatePowerBadge(nDays) {
  const badge = el("powerBadge");
  if (nDays < 14) {
    badge.textContent = `${nDays} Days · Need 14+`;
    badge.className = "badge badge-amber";
  } else if (nDays < 30) {
    badge.textContent = `${nDays} Days · Moderate`;
    badge.className = "badge badge-indigo";
  } else {
    badge.textContent = `${nDays} Days · Strong Data`;
    badge.className = "badge badge-mint";
  }
}

/* -------------------- SILENT BACKGROUND ANALYSIS -------------------- */

function runSilentInvestigation(showWelcome = true) {
  if (!state.currentSubject) return Promise.resolve();

  if (state.activeEventSource) {
    state.activeEventSource.close();
    state.activeEventSource = null;
  }

  const qs = state.apiKey ? `?api_key=${encodeURIComponent(state.apiKey)}` : "";
  const url = `/api/subjects/${state.currentSubject.id}/investigate/stream${qs}`;

  return new Promise((resolve) => {
    const es = new EventSource(url);
    state.activeEventSource = es;

    es.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "report") {
        state.report = msg.report;
        renderReport(msg.report);
        if (showWelcome && state.chatHistory.length === 0) {
          renderWelcomeMessage();
        }
        es.close();
        state.activeEventSource = null;
        resolve();
      }
    };

    es.onerror = () => {
      es.close();
      state.activeEventSource = null;
      resolve();
    };
  });
}

function renderReport(report) {
  renderVerdictBuckets(report);
  renderTimelineSVG(state.entries, report.changepoints || []);
  renderFindingsCards(report.findings || [], report.higher_is_better);
  renderExperimentPanel(report.proposed_experiment);
}

/* -------------------- CONVERSATIONAL AI AGENT -------------------- */

function renderWelcomeMessage() {
  const box = el("chatMessages");
  box.innerHTML = "";
  const subj = state.currentSubject;
  const report = state.report;
  if (!subj) return;

  let intro = `Hi! I'm your **Habit Detective AI** for **${subj.name}**.`;
  if (report && report.power_status === "insufficient") {
    intro += ` You have **${report.n_days} day(s)** logged so far—tell me about your day in chat (e.g., \`log today: slept 7h, score 8/10\`) and I'll track it until we reach 14+ days for causal discovery.`;
  } else if (report) {
    const confirmed = (report.findings || []).filter((f) => f.status === "confirmed");
    const confounded = (report.findings || []).filter((f) => f.status === "confounded");
    if (confirmed.length) {
      const top = confirmed[0];
      const helps =
        (top.partial_effect > 0 && report.higher_is_better) ||
        (top.partial_effect < 0 && !report.higher_is_better);
      intro += ` Across ${report.n_days} days, your #1 proven driver is **${top.label}** (${helps ? "improves" : "worsens"} ${subj.target_name}).`;
    }
    if (confounded.length) {
      intro += ` I also caught a false alarm: **${confounded[0].label}** looked suspicious at first, but was actually explained by **${confounded[0].explained_by.join(" & ")}**.`;
    }
    intro += `\n\nAsk me anything, ask for a **what-if prediction**, or tell me to **log today's habits** or **start a 6-day test**!`;
  }

  appendChatBubble("assistant", intro);
}

function appendChatBubble(role, text) {
  const box = el("chatMessages");
  const div = document.createElement("div");
  div.className = `chat-bubble ${role}`;
  div.innerHTML = formatRichText(text);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

function renderCopilotChips(subject) {
  if (!subject) return;
  let prompts = [
    `Why did my worst ${subject.target_name} days happen?`,
    "What if I improve my #1 trigger?",
    "Log today: slept 7h, workout 35m, score 8/10",
  ];
  if (subject.id === "maya_sleep") {
    prompts = [
      "Is coffee hurting my sleep, or is it stress?",
      "What if I cut screen time to 15 mins?",
      "Log today: slept 7.5h, calm day, no screen, score 8.5/10",
      "Start the 6-day challenge",
    ];
  } else if (subject.id === "arjun_migraine") {
    prompts = [
      "Is dark chocolate causing my migraines?",
      "What if I sleep 8 hours and drink 2.8L water?",
      "Why did my worst migraine days happen?",
    ];
  } else if (subject.id === "elena_focus") {
    prompts = [
      "What changed at my mid-month routine shift?",
      "What if I get 35 mins of morning sunlight?",
      "Why did my focus drop on low days?",
    ];
  }

  const wrap = el("copilotPromptChips");
  wrap.innerHTML = prompts
    .map((p) => `<button type="button" class="copilot-chip" data-q="${escapeHtml(p)}">${escapeHtml(p)}</button>`)
    .join("");

  wrap.querySelectorAll(".copilot-chip").forEach((btn) => {
    btn.addEventListener("click", () => sendChatMessage(btn.dataset.q));
  });
}

async function sendChatMessage(question) {
  if (!state.currentSubject) return;
  const cleanQ = question.trim();
  if (!cleanQ) return;

  el("copilotQuestion").value = "";
  el("copilotAskBtn").disabled = true;

  appendChatBubble("user", cleanQ);
  const historyToSend = [...state.chatHistory];
  state.chatHistory.push({ role: "user", content: cleanQ });

  // Friendly status indicator ONLY (never raw THOUGHT/TOOL CALL/OBSERVATION)
  const box = el("chatMessages");
  const statusPill = document.createElement("div");
  statusPill.className = "typing-pill";
  statusPill.innerHTML = `<span class="pulse-dot"></span><span class="typing-text">Thinking...</span>`;
  box.appendChild(statusPill);
  box.scrollTop = box.scrollHeight;

  try {
    const resp = await fetch(`/api/subjects/${state.currentSubject.id}/ask/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: cleanQ,
        history: historyToSend,
        api_key: state.apiKey || null,
        provider: state.provider || "auto",
      }),
    });

    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalPayload = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n\n");
      buffer = lines.pop() || "";

      for (const block of lines) {
        const dataLine = block
          .split("\n")
          .find((l) => l.startsWith("data: "));
        if (!dataLine) continue;
        const msg = JSON.parse(dataLine.slice(6));
        if (msg.type === "status") {
          statusPill.querySelector(".typing-text").textContent = msg.message;
        } else if (msg.type === "final") {
          finalPayload = msg.response;
        }
      }
    }

    statusPill.remove();

    if (finalPayload) {
      appendChatBubble("assistant", finalPayload.final_answer);
      state.chatHistory.push({ role: "assistant", content: finalPayload.final_answer });

      if (finalPayload.refresh_ui) {
        const nextSubject = finalPayload.active_subject_id || state.currentSubject.id;
        await loadSubjects(nextSubject, false);
      }
    } else {
      appendChatBubble("assistant", "I finished checking, but didn't receive a response. Please try again.");
    }
  } catch (err) {
    statusPill.remove();
    appendChatBubble("assistant", "Sorry—something went wrong connecting to the AI service. Please try again.");
    console.error(err);
  } finally {
    el("copilotAskBtn").disabled = false;
  }
}

/* -------------------- TRACKER VISUALS -------------------- */

function renderVerdictBuckets(report) {
  const findings = report.findings || [];
  const confirmed = findings.filter((f) => f.status === "confirmed");
  const confounded = findings.filter((f) => f.status === "confounded");

  el("bucketConfirmed").innerHTML = confirmed.length
    ? confirmed
        .map((f) => {
          const helps =
            (f.partial_effect > 0 && report.higher_is_better) ||
            (f.partial_effect < 0 && !report.higher_is_better);
          const tag = helps ? "👍 Helps" : "⚠️ Hurts";
          const lagTxt = f.lag === 0 ? "Same day" : "Next day";
          return `<div class="verdict-pill-item"><strong>${tag} · ${escapeHtml(f.label)}</strong><br><span style="color:var(--muted);">${lagTxt} · Impact: ${f.partial_effect >= 0 ? "+" : ""}${f.partial_effect.toFixed(2)}</span></div>`;
        })
        .join("")
    : `<div class="verdict-empty">No strong triggers confirmed yet.</div>`;

  el("bucketConfounded").innerHTML = confounded.length
    ? confounded
        .map(
          (f) =>
            `<div class="verdict-pill-item"><strong>${escapeHtml(f.label)}</strong><br><span style="color:var(--muted);">Caused by ${escapeHtml(f.explained_by.join(" & "))}</span></div>`
        )
        .join("")
    : `<div class="verdict-empty">No false alarms detected.</div>`;
}

function renderTimelineSVG(entries, changepoints) {
  const wrap = el("timelineChartWrap");
  const legend = el("timelineLegend");
  if (!entries.length) {
    wrap.innerHTML = `<div class="verdict-empty" style="padding:18px;">No days logged yet. Tell the AI agent to log your first day!</div>`;
    return;
  }

  const w = 680;
  const h = 195;
  const padL = 34;
  const padR = 14;
  const padT = 26;
  const padB = 26;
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
        <text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-family="Plus Jakarta Sans, sans-serif" font-size="10" fill="#5b667a">${tv.toFixed(0)}</text>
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
      <line x1="${cx}" y1="${padT - 6}" x2="${cx}" y2="${h - padB}" stroke="${color}" stroke-width="2" stroke-dasharray="4,3" />
      <rect x="${Math.min(cx - 44, w - 122)}" y="3" width="114" height="18" rx="9" fill="${bg}" stroke="${color}" stroke-width="1" />
      <text x="${Math.min(cx + 13, w - 65)}" y="15" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="9.5" font-weight="700" fill="${color}">Shift ${cp.delta > 0 ? "+" : ""}${cp.delta}</text>
    `;
  });

  const higherGood = state.currentSubject?.higher_is_better ?? true;
  const dotsSvg = entries
    .map((e, i) => {
      const good = higherGood ? e.target_value >= meanV : e.target_value <= meanV;
      const dotColor = good ? "#0CA678" : "#E8590C";
      return `<circle class="day-node" data-idx="${i}" cx="${xAt(i).toFixed(1)}" cy="${yAt(e.target_value).toFixed(1)}" r="4.1" fill="${dotColor}" stroke="#ffffff" stroke-width="1.5" style="cursor:pointer;" />`;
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
      <path d="${pathD}" fill="none" stroke="#3B5BDB" stroke-width="2.2" stroke-linejoin="round" />
      ${cpMarkers}
      ${dotsSvg}
      <text x="${padL}" y="${h - 6}" font-family="Plus Jakarta Sans, sans-serif" font-size="10" fill="#5b667a">${entries[0].date}</text>
      <text x="${w - padR}" y="${h - 6}" text-anchor="end" font-family="Plus Jakarta Sans, sans-serif" font-size="10" fill="#5b667a">${entries[entries.length - 1].date}</text>
    </svg>
  `;

  legend.innerHTML = `
    <span class="legend-chip"><span style="width:8px;height:8px;border-radius:50%;background:#0CA678;display:inline-block;"></span> Good</span>
    <span class="legend-chip"><span style="width:8px;height:8px;border-radius:50%;background:#E8590C;display:inline-block;"></span> Low</span>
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
    rejected_noise: ["badge-soft", "💨 Noise"],
  };

  container.innerHTML = findings
    .slice(0, 6)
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
          ${
            f.status === "confirmed"
              ? `<button type="button" class="simulate-btn" data-habit-label="${escapeHtml(f.label)}">🔮 Ask AI: What if I improve ${escapeHtml(f.label)}?</button>`
              : ""
          }
          <div class="math-drawer">
            r=${f.naive_corr.toFixed(3)} · DML β=${f.partial_effect.toFixed(3)} [${f.ci_low.toFixed(2)}, ${f.ci_high.toFixed(2)}] · q=${f.q_value_fdr.toFixed(4)}
          </div>
        </article>
      `;
    })
    .join("");

  container.querySelectorAll(".simulate-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      sendChatMessage(`What if I improve ${btn.dataset.habitLabel}?`);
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
    body.innerHTML = `<p class="card-desc">All tracked habits vary independently—no tie-breaker test needed.</p>`;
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
    <div style="font-weight:700; font-size:14px; margin-bottom:4px;">${escapeHtml(activeExp.title)}</div>
    <p class="card-desc" style="margin-bottom:8px;">${escapeHtml(activeExp.hypothesis)}</p>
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

/* -------------------- MANUAL LOG, LEDGER & CSV -------------------- */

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
        <label class="tag-pill" title="${escapeHtml(key)}">
          <span>${escapeHtml(labels[key])}</span>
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

  el("parserModeBadge").textContent = "Reading...";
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
    el("parserModeBadge").textContent = "Extracted ✓";
    el("parserModeBadge").className = "badge badge-mint";
  } catch {
    el("parserModeBadge").textContent = "Error";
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
    alert("Please enter a date and a numeric score.");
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
  await loadSubjects(state.currentSubject.id, false);
}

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
  await loadSubjects(state.currentSubject.id, false);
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
  await loadSubjects(created.id, true);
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
