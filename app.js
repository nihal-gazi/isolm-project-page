import { IsoLMWebEngine } from "./isolm-engine.js?v=4";

const engine = new IsoLMWebEngine();
const MEMORY_CAL_STORAGE_KEY = "isolm_mem_cal_v1";
let abortController = null;
let isGenerating = false;
let isCalibrating = false;

// =========================================================================
// 1. Interactive Geometry Canvas (Raw Contrastive Cone vs ZCA Hypersphere)
// =========================================================================
function initGeometryVisualizer() {
  const canvas = document.getElementById("geoCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const clusters = [
    {
      name: "Tech / Cloud",
      color: "#223ea8",
      sphereAngle: -0.95,
      coneAngle: -0.22,
      words: [
        { label: "server", dr: -0.02, da: -0.14, oov: false },
        { label: "software", dr: 0.01, da: -0.04, oov: false },
        { label: "network", dr: -0.01, da: 0.07, oov: false },
        { label: "+Kubernetes", dr: 0.03, da: 0.16, oov: true },
      ],
    },
    {
      name: "Cafe / Drinks",
      color: "#0d7a74",
      sphereAngle: 1.15,
      coneAngle: -0.02,
      words: [
        { label: "coffee", dr: -0.02, da: -0.12, oov: false },
        { label: "tea", dr: 0.01, da: -0.02, oov: false },
        { label: "latte", dr: -0.01, da: 0.08, oov: false },
        { label: "+matcha", dr: 0.03, da: 0.17, oov: true },
      ],
    },
    {
      name: "Coast / Sea",
      color: "#b45309",
      sphereAngle: 2.75,
      coneAngle: 0.16,
      words: [
        { label: "ship", dr: -0.02, da: -0.12, oov: false },
        { label: "harbor", dr: 0.01, da: -0.01, oov: false },
        { label: "coast", dr: -0.01, da: 0.10, oov: false },
        { label: "+lighthouse", dr: 0.03, da: 0.19, oov: true },
      ],
    },
  ];

  // Background filler points showing global density
  const bgPoints = [];
  for (let i = 0; i < 42; i++) {
    const u = (i + 0.5) / 42;
    bgPoints.push({
      sphereAngle: u * Math.PI * 2 - Math.PI,
      coneAngle: (u - 0.5) * 0.52,
      radiusJitter: 0.88 + ((i * 37) % 10) * 0.014,
    });
  }

  let mode = "sphere"; // Start on isotropic ZCA view
  let animT = 1.0; // 0 = cone, 1 = sphere
  let targetT = 1.0;

  const btnCone = document.getElementById("btnGeoCone");
  const btnSphere = document.getElementById("btnGeoSphere");
  const statCos = document.getElementById("geoStatCos");
  const statNote = document.getElementById("geoStatNote");

  function setMode(nextMode) {
    mode = nextMode;
    targetT = mode === "sphere" ? 1.0 : 0.0;
    btnCone.classList.toggle("active", mode === "cone");
    btnSphere.classList.toggle("active", mode === "sphere");
    if (mode === "cone") {
      statCos.textContent = "mean |cos| = 0.614 (anisotropic cone)";
      statNote.textContent = "All tokens collapse into one narrow sector; cosine logits saturate and confuse unrelated words.";
    } else {
      statCos.textContent = "mean |cos| = 0.036 (isotropic hypersphere)";
      statNote.textContent = "ZCA whitening spreads classes evenly while keeping zero-shot OOV words (+teal) beside their neighbors.";
    }
  }

  btnCone?.addEventListener("click", () => setMode("cone"));
  btnSphere?.addEventListener("click", () => setMode("sphere"));
  setMode("sphere");

  function draw() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.round(rect.width));
    const h = 290;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Smooth ease
    animT += (targetT - animT) * 0.12;
    const t = Math.abs(targetT - animT) < 0.002 ? targetT : animT;

    const cx = w * 0.5;
    const cy = h * 0.52;
    const R = Math.min(w * 0.36, h * 0.39);

    // Draw unit hypersphere circle
    ctx.strokeStyle = "#d9d6ca";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw cone sector highlight when near cone mode
    if (t < 0.92) {
      ctx.save();
      ctx.globalAlpha = (1 - t) * 0.14;
      ctx.fillStyle = "#b91c1c";
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, R + 8, -0.34, 0.34);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    // Center origin dot
    ctx.fillStyle = "#94a3b8";
    ctx.beginPath();
    ctx.arc(cx, cy, 3, 0, Math.PI * 2);
    ctx.fill();

    // Draw background vocabulary manifold points
    ctx.fillStyle = "rgba(110, 117, 133, 0.32)";
    for (const p of bgPoints) {
      const ang = p.coneAngle * (1 - t) + p.sphereAngle * t;
      const rr = R * (0.96 + (1 - t) * 0.02) * p.radiusJitter;
      const px = cx + Math.cos(ang) * rr;
      const py = cy + Math.sin(ang) * rr;
      ctx.beginPath();
      ctx.arc(px, py, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Draw semantic clusters & zero-shot OOV insertions
    ctx.font = '600 11.5px "JetBrains Mono", monospace';
    for (const c of clusters) {
      for (const wordObj of c.words) {
        const angCone = c.coneAngle + wordObj.da * 0.22;
        const angSphere = c.sphereAngle + wordObj.da;
        const ang = angCone * (1 - t) + angSphere * t;
        const rr = R * (1 + wordObj.dr);
        const px = cx + Math.cos(ang) * rr;
        const py = cy + Math.sin(ang) * rr;

        // Direction ray from origin for OOV words
        if (wordObj.oov) {
          ctx.strokeStyle = c.color;
          ctx.globalAlpha = 0.28;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(px, py);
          ctx.stroke();
          ctx.globalAlpha = 1.0;
        }

        // Point
        ctx.beginPath();
        ctx.arc(px, py, wordObj.oov ? 5.8 : 4.2, 0, Math.PI * 2);
        ctx.fillStyle = wordObj.oov ? "#ffffff" : c.color;
        ctx.fill();
        ctx.lineWidth = wordObj.oov ? 2.4 : 1.0;
        ctx.strokeStyle = c.color;
        ctx.stroke();

        // Label placement
        const lx = px + Math.cos(ang) * 12;
        const ly = py + Math.sin(ang) * 12 + 4;
        ctx.textAlign = Math.cos(ang) >= 0 ? "left" : "right";
        ctx.fillStyle = wordObj.oov ? c.color : "#334155";
        ctx.fillText(wordObj.label, lx, ly);
      }
    }

    // Subtle legend top-left
    ctx.textAlign = "left";
    ctx.font = '500 11px "Inter", sans-serif';
    ctx.fillStyle = "#6e7585";
    ctx.fillText("● Base vocab   ◎ Zero-shot OOV insertion (+0 params)", 12, 20);

    requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);
}

// =========================================================================
// 2. Demo UI Wiring & Helpers
// =========================================================================
const els = {
  statusPill: document.getElementById("modelStatusPill"),
  statusText: document.getElementById("modelStatusText"),
  btnLoad: document.getElementById("btnLoadModel"),
  btnClearCache: document.getElementById("btnClearCache"),
  progressWrap: document.getElementById("progressWrap"),
  progressStage: document.getElementById("progressStage"),
  progressBytes: document.getElementById("progressBytes"),
  progressFill: document.getElementById("progressFill"),

  statVocab: document.getElementById("statVocab"),
  statAdapted: document.getElementById("statAdapted"),
  statMemory: document.getElementById("statMemory"),
  statSpeed: document.getElementById("statSpeed"),
  statCache: document.getElementById("statCache"),

  ctrlCapMemory: document.getElementById("ctrlCapMemory"),
  ctrlMemoryCap: document.getElementById("ctrlMemoryCap"),
  valMemoryCap: document.getElementById("valMemoryCap"),
  memoryCapSliderWrap: document.getElementById("memoryCapSliderWrap"),
  btnAutoCalibrate: document.getElementById("btnAutoCalibrate"),
  calStatus: document.getElementById("calStatus"),

  chatMessages: document.getElementById("chatMessages"),
  chatEmpty: document.getElementById("chatEmpty"),
  chatForm: document.getElementById("chatForm"),
  chatInput: document.getElementById("chatInput"),
  btnSend: document.getElementById("btnSendChat"),
  btnStop: document.getElementById("btnStopChat"),
  btnResetChat: document.getElementById("btnResetChat"),

  ctrlTemp: document.getElementById("ctrlTemp"),
  valTemp: document.getElementById("valTemp"),
  ctrlTopP: document.getElementById("ctrlTopP"),
  valTopP: document.getElementById("valTopP"),
  ctrlRepPen: document.getElementById("ctrlRepPen"),
  valRepPen: document.getElementById("valRepPen"),
  ctrlMaxToks: document.getElementById("ctrlMaxToks"),
  valMaxToks: document.getElementById("valMaxToks"),
  ctrlOovBoost: document.getElementById("ctrlOovBoost"),
  valOovBoost: document.getElementById("valOovBoost"),
  ctrlAutoAdapt: document.getElementById("ctrlAutoAdapt"),

  probList: document.getElementById("probList"),
  sessionOovChips: document.getElementById("sessionOovChips"),
  btnResetVocab: document.getElementById("btnResetVocab"),

  probePrompt: document.getElementById("probePrompt"),
  probeWord: document.getElementById("probeWord"),
  btnRunProbe: document.getElementById("btnRunProbe"),
  probeResult: document.getElementById("probeResult"),

  oovSearch: document.getElementById("oovSearch"),
  oovBankGrid: document.getElementById("oovBankGrid"),
  composeWord: document.getElementById("composeWord"),
  composeAnchors: document.getElementById("composeAnchors"),
  btnComposeWord: document.getElementById("btnComposeWord"),
  composeFeedback: document.getElementById("composeFeedback"),

  btnLoadFullEG2: document.getElementById("btnLoadFullEG2"),
  eg2Status: document.getElementById("eg2Status"),
  eg2WordInput: document.getElementById("eg2WordInput"),
  btnEncodeEG2: document.getElementById("btnEncodeEG2"),
};

function fmtMB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function setStatus(state, text) {
  els.statusPill.className = `status-pill ${state}`;
  els.statusText.textContent = text;
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getDecodeConfig() {
  return {
    temperature: parseFloat(els.ctrlTemp.value),
    topP: parseFloat(els.ctrlTopP.value),
    repetitionPenalty: parseFloat(els.ctrlRepPen.value),
    maxNewTokens: parseInt(els.ctrlMaxToks.value, 10),
    oovBoost: parseFloat(els.ctrlOovBoost.value),
    autoAdapt: els.ctrlAutoAdapt.checked,
    capMemory: els.ctrlCapMemory.checked,
    memoryCap: parseInt(els.ctrlMemoryCap.value, 10),
  };
}

function readSavedCalibration() {
  try {
    const raw = localStorage.getItem(MEMORY_CAL_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed.cap === "number" && parsed.cap >= 1 && parsed.cap <= 12) {
      return parsed;
    }
  } catch (_) {
    // Ignore private-mode storage errors
  }
  return null;
}

function saveCalibration(data) {
  try {
    localStorage.setItem(MEMORY_CAL_STORAGE_KEY, JSON.stringify(data));
  } catch (_) {
    // Ignore storage quota / private-mode errors
  }
}

function syncMemoryCapUI() {
  const capped = els.ctrlCapMemory.checked;
  const k = parseInt(els.ctrlMemoryCap.value, 10);
  els.ctrlMemoryCap.disabled = !capped;
  els.memoryCapSliderWrap.classList.toggle("is-disabled", !capped);
  const msgLabel = k === 1 ? "1 msg" : `${k} msgs`;
  els.valMemoryCap.textContent = capped ? msgLabel : `Off (${msgLabel})`;
  if (els.statMemory) {
    els.statMemory.textContent = capped ? `Last ${msgLabel}` : "Uncapped";
  }
}

async function runAutoCalibrate({ forceEnableCap = false, autoTriggered = false } = {}) {
  if (isCalibrating) return;
  if (!engine.ready) {
    const ok = await ensureModelLoaded({ skipAutoCalibrate: true });
    if (!ok) return;
  }

  isCalibrating = true;
  els.btnAutoCalibrate.disabled = true;
  els.btnAutoCalibrate.textContent = "Calibrating...";
  els.calStatus.textContent = autoTriggered
    ? "First load detected — calibrating memory cap for your device..."
    : "Running short on-device benchmark...";

  try {
    if (forceEnableCap && !els.ctrlCapMemory.checked) {
      els.ctrlCapMemory.checked = true;
    }
    const res = await engine.calibrateMemoryCap((msg) => {
      els.calStatus.textContent = msg;
    });
    els.ctrlMemoryCap.value = String(res.recommendedCap);
    syncMemoryCapUI();
    saveCalibration({
      cap: res.recommendedCap,
      tokS: res.estimatedTokS,
      ms: res.estimatedMs,
      ts: Date.now(),
    });
    const label = res.recommendedCap === 1 ? "1 msg" : `${res.recommendedCap} msgs`;
    els.calStatus.textContent = `Calibrated for this device: last ${label} (~${res.estimatedTokS} tok/s)`;
  } catch (err) {
    console.error(err);
    els.calStatus.textContent = `Calibration failed: ${err.message}`;
  } finally {
    isCalibrating = false;
    els.btnAutoCalibrate.disabled = false;
    els.btnAutoCalibrate.textContent = "Auto-Calibrate";
  }
}

function updateTelemetry(speedStr = null) {
  els.statVocab.textContent = engine.ready ? engine.vocab.length.toLocaleString() : "21,264";
  els.statAdapted.textContent = String(engine.extraMeta.length);
  if (speedStr) els.statSpeed.textContent = speedStr;
  renderSessionOovChips();
  if (engine.ready) renderOovBankGrid(els.oovSearch.value);
}

function renderSessionOovChips() {
  if (engine.extraMeta.length === 0) {
    els.sessionOovChips.innerHTML = `<span style="font-size:0.78rem;color:var(--ink-muted)">No OOV words inserted yet. Type e.g. <code>Kubernetes</code> or <code>matcha</code> in chat, or run a Zero-Shot Probe!</span>`;
    return;
  }
  els.sessionOovChips.innerHTML = engine.extraMeta
    .map((m) => `<span class="oov-badge" title="${escapeHtml(m.source)} | bias=${m.bias.toFixed(2)}">+${escapeHtml(m.word)}</span>`)
    .join("");
}

function renderTopProbs(top5) {
  if (!top5 || top5.length === 0) return;
  els.probList.innerHTML = top5
    .map((item) => {
      const pct = Math.min(100, item.prob * 100);
      const cls = item.isOov ? "oov" : "";
      const tag = item.isOov ? " [OOV]" : "";
      return `
        <div class="prob-item">
          <div class="prob-item-head">
            <span class="prob-word ${cls}">${escapeHtml(item.word)}${tag}</span>
            <span>${pct.toFixed(1)}%</span>
          </div>
          <div class="prob-bar-bg">
            <div class="prob-bar-fg ${cls}" style="width:${Math.max(2, pct).toFixed(1)}%"></div>
          </div>
        </div>`;
    })
    .join("");
}

function appendChatBubble(role, text, metaText = "") {
  if (els.chatEmpty) els.chatEmpty.style.display = "none";
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  if (metaText) {
    const m = document.createElement("div");
    m.className = "msg-meta";
    m.textContent = metaText;
    div.appendChild(m);
  }
  els.chatMessages.appendChild(div);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  return div;
}

function renderOovBankGrid(filterText = "") {
  if (!engine.ready) return;
  const q = filterText.trim().toLowerCase();
  const list = engine.oovPackWords.filter((w) => !q || w.toLowerCase().includes(q));
  els.oovBankGrid.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const w of list) {
    const btn = document.createElement("button");
    const inserted = engine.stoi.has(w);
    btn.type = "button";
    btn.className = `oov-bank-btn${inserted ? " inserted" : ""}`;
    btn.textContent = inserted ? `✓ ${w}` : `+ ${w}`;
    btn.disabled = inserted;
    btn.addEventListener("click", async () => {
      if (!engine.ready) return;
      const res = await engine.insertFromOovPack(w);
      updateTelemetry();
      if (res && !res.alreadyExisted && res.meta) {
        const nbrs = res.meta.neighbors.slice(0, 4).map((n) => n.word).join(", ");
        els.composeFeedback.textContent = `Zero-shot inserted "${res.word}" (id #${res.id}, bias=${res.meta.bias.toFixed(2)}). Nearest manifold neighbors: ${nbrs}`;
      }
    });
    frag.appendChild(btn);
  }
  els.oovBankGrid.appendChild(frag);
}

// =========================================================================
// 3. Model Loading
// =========================================================================
async function ensureModelLoaded({ skipAutoCalibrate = false } = {}) {
  if (engine.ready) return true;
  if (engine.loading) return false;

  els.btnLoad.disabled = true;
  els.progressWrap.classList.add("visible");
  setStatus("loading", "Loading from HF...");

  try {
    await engine.load(({ stage, loadedBytes, totalBytes, pct }) => {
      els.progressStage.textContent = stage;
      els.progressBytes.textContent = `${fmtMB(loadedBytes)} / ${fmtMB(totalBytes)} (${pct}%)`;
      els.progressFill.style.width = `${pct}%`;
    });

    setStatus("ready", "Ready · On-Device WASM");
    els.btnLoad.textContent = "Loaded from Hugging Face";
    els.statCache.textContent = engine.fromCacheCount > 0 ? "Cache Hit" : "Cached Locally";
    els.btnSend.disabled = false;
    els.btnRunProbe.disabled = false;
    els.btnComposeWord.disabled = false;
    els.btnLoadFullEG2.disabled = false;
    updateTelemetry("ready");

    // Hide progress bar shortly after completion
    setTimeout(() => {
      els.progressWrap.classList.remove("visible");
    }, 1200);

    // Run short device memory-cap calibration automatically ONCE on first model load
    if (!skipAutoCalibrate && !readSavedCalibration()) {
      await runAutoCalibrate({ forceEnableCap: false, autoTriggered: true });
    }
    return true;
  } catch (err) {
    console.error(err);
    setStatus("error", "Load failed");
    els.progressStage.textContent = `Error: ${err.message}`;
    els.btnLoad.disabled = false;
    els.btnLoad.textContent = "Retry Load from Hugging Face";
    return false;
  }
}

els.btnLoad.addEventListener("click", () => ensureModelLoaded());
els.btnAutoCalibrate.addEventListener("click", () => runAutoCalibrate({ forceEnableCap: true, autoTriggered: false }));
els.ctrlCapMemory.addEventListener("change", syncMemoryCapUI);
els.ctrlMemoryCap.addEventListener("input", syncMemoryCapUI);

els.btnClearCache.addEventListener("click", async () => {
  await engine.clearCache();
  els.statCache.textContent = "Cache Cleared";
  els.btnClearCache.textContent = "Cache Cleared";
  setTimeout(() => {
    els.btnClearCache.textContent = "Clear Cache";
  }, 1800);
});

// =========================================================================
// 4. Multi-Turn Chat Interaction
// =========================================================================
async function handleSendMessage(text) {
  const clean = text.trim();
  if (!clean || isGenerating) return;
  if (!engine.ready) {
    const ok = await ensureModelLoaded();
    if (!ok) return;
  }

  isGenerating = true;
  abortController = new AbortController();
  els.btnSend.disabled = true;
  els.btnStop.disabled = false;
  els.chatInput.value = "";

  appendChatBubble("user", clean);
  const replyBubble = appendChatBubble("assistant", "…");
  const cfg = getDecodeConfig();

  try {
    const result = await engine.generateReply(
      clean,
      { ...cfg, signal: abortController.signal },
      {
        onAdapted: (words) => {
          const note = document.createElement("div");
          note.className = "msg system-note";
          note.textContent = `+ Zero-shot adapted ${words.length} OOV word(s) via ZCA + word_adapter.onnx: ${words.join(", ")} (vocab = ${engine.vocab.length.toLocaleString()}, +0 params)`;
          els.chatMessages.insertBefore(note, replyBubble);
          updateTelemetry();
        },
        onToken: ({ text: partial, top5, tokensGenerated, elapsedMs }) => {
          replyBubble.textContent = partial || "…";
          renderTopProbs(top5);
          if (tokensGenerated > 0 && elapsedMs > 0) {
            const tps = (tokensGenerated / (elapsedMs / 1000)).toFixed(1);
            els.statSpeed.textContent = `${tps} tok/s`;
          }
          els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
        },
      }
    );

    const tps = result.elapsedMs > 0 ? (result.tokensGenerated / (result.elapsedMs / 1000)).toFixed(1) : "0.0";
    replyBubble.textContent = result.text;
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    const ctxNote = cfg.capMemory
      ? `ctx ${result.messagesSent} msg${result.messagesSent === 1 ? "" : "s"} (cap ${cfg.memoryCap})`
      : `ctx ${result.messagesSent} msg${result.messagesSent === 1 ? "" : "s"} (uncapped)`;
    meta.textContent = `${result.tokensGenerated} tokens · ${(result.elapsedMs / 1000).toFixed(2)}s (${tps} tok/s) · ${ctxNote}`;
    replyBubble.appendChild(meta);
    updateTelemetry(`${tps} tok/s`);
  } catch (err) {
    console.error(err);
    replyBubble.textContent = `Generation error: ${err.message}`;
  } finally {
    isGenerating = false;
    abortController = null;
    els.btnSend.disabled = false;
    els.btnStop.disabled = true;
    els.chatInput.focus();
  }
}

els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  handleSendMessage(els.chatInput.value);
});

els.btnStop.addEventListener("click", () => {
  if (abortController) abortController.abort();
});

els.btnResetChat.addEventListener("click", () => {
  engine.resetConversation();
  els.chatMessages.innerHTML = "";
  if (els.chatEmpty) {
    els.chatEmpty.style.display = "block";
    els.chatMessages.appendChild(els.chatEmpty);
  }
});

document.querySelectorAll(".preset-chip[data-prompt]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const prompt = btn.getAttribute("data-prompt");
    els.chatInput.value = prompt;
    handleSendMessage(prompt);
  });
});

// =========================================================================
// 5. Zero-Shot OOV Rank Probe Tab
// =========================================================================
async function runProbeUI() {
  if (!engine.ready) {
    const ok = await ensureModelLoaded();
    if (!ok) return;
  }
  const prompt = els.probePrompt.value.trim();
  const word = els.probeWord.value.trim();
  if (!prompt || !word) return;

  els.btnRunProbe.disabled = true;
  els.probeResult.innerHTML = `<div class="msg system-note">Running on-device ONNX backbone + ZCA whitening + word_adapter.onnx probe...</div>`;

  try {
    const cfg = getDecodeConfig();
    const res = await engine.runRankProbe(prompt, word, cfg.oovBoost);
    updateTelemetry();

    const pctUnboosted = (res.unboosted.prob * 100).toFixed(2);
    const pctBoosted = (res.boosted.prob * 100).toFixed(2);
    const rankLine =
      res.oovBoost > 0
        ? `Rank <strong>#${res.unboosted.rank.toLocaleString()}</strong> unboosted (${pctUnboosted}%) · <strong>#${res.boosted.rank.toLocaleString()}</strong> with +${res.oovBoost.toFixed(1)} boost (${pctBoosted}%)`
        : `Rank <strong>#${res.unboosted.rank.toLocaleString()}</strong> / ${res.vocabSize.toLocaleString()} tokens (${pctUnboosted}% prob, unboosted)`;

    const neighborsHtml = res.neighbors
      .map((n) => `<span class="neighbor-pill">${escapeHtml(n.word)} (${n.sim.toFixed(2)})</span>`)
      .join("");

    const activeTop = res.oovBoost > 0 ? res.boosted.top10 : res.unboosted.top10;
    const top10Html = activeTop
      .map((item, idx) => {
        const pct = Math.min(100, item.prob * 100);
        const cls = item.isTarget || item.isOov ? "oov" : "";
        return `
          <div class="prob-item">
            <div class="prob-item-head">
              <span class="prob-word ${cls}">${idx + 1}. ${escapeHtml(item.word)}${item.isTarget ? " ★ TARGET OOV" : item.isOov ? " [OOV]" : ""}</span>
              <span>${pct.toFixed(2)}%</span>
            </div>
            <div class="prob-bar-bg">
              <div class="prob-bar-fg ${cls}" style="width:${Math.max(1.5, pct).toFixed(1)}%"></div>
            </div>
          </div>`;
      })
      .join("");

    els.probeResult.innerHTML = `
      <div class="probe-compare">
        <div class="probe-card">
          <h5>Standard Transformer / Before Insertion</h5>
          <div class="probe-big" style="color:var(--danger)">&lt;UNK&gt; (0.00%)</div>
          <div class="probe-sub">
            <code>${escapeHtml(res.word)}</code> was absent from DailyDialog's 21,264-word vocabulary. A closed-vocabulary Transformer assigns zero probability and requires retraining or subword fragmentation.
          </div>
        </div>
        <div class="probe-card after">
          <h5>IsoLM After Live Zero-Shot Insertion (+0 Params)</h5>
          <div class="probe-big" style="color:var(--teal)">#${(res.oovBoost > 0 ? res.boosted.rank : res.unboosted.rank).toLocaleString()} <span style="font-size:0.95rem;font-weight:500">/ ${res.vocabSize.toLocaleString()}</span></div>
          <div class="probe-sub">
            ${rankLine}<br/>
            <code>cos(u_t, bank) = ${res.cosSim.toFixed(4)}</code> · <code>bias_mlp = ${res.priorBias.toFixed(3)}</code> · Source: ${escapeHtml(res.source)}
          </div>
        </div>
      </div>
      <div class="sub-panel" style="margin-bottom:0.9rem">
        <h4>Nearest Manifold Neighbors of "${escapeHtml(res.word)}" in Base DailyDialog ZCA Space</h4>
        <p style="margin-bottom:0.4rem">Computed live on-device via cosine similarity on the whitened 768d hypersphere:</p>
        <div class="neighbor-list">${neighborsHtml}</div>
      </div>
      <div class="sub-panel">
        <h4>Top-10 Next-Token Distribution for: <code>"${escapeHtml(prompt)} ___"</code></h4>
        <div class="prob-list" style="margin-top:0.55rem">${top10Html}</div>
      </div>
    `;
  } catch (err) {
    console.error(err);
    els.probeResult.innerHTML = `<div class="callout-honest">${escapeHtml(err.message)}</div>`;
  } finally {
    els.btnRunProbe.disabled = false;
  }
}

els.btnRunProbe.addEventListener("click", runProbeUI);

document.querySelectorAll(".probe-preset").forEach((btn) => {
  btn.addEventListener("click", () => {
    els.probePrompt.value = btn.getAttribute("data-prompt");
    els.probeWord.value = btn.getAttribute("data-word");
    runProbeUI();
  });
});

// =========================================================================
// 6. Vocabulary Manager, Concept Composer & Optional Full EG2 ONNX
// =========================================================================
els.oovSearch.addEventListener("input", () => renderOovBankGrid(els.oovSearch.value));

els.btnComposeWord.addEventListener("click", async () => {
  if (!engine.ready) {
    const ok = await ensureModelLoaded();
    if (!ok) return;
  }
  const newWord = els.composeWord.value.trim();
  const anchors = els.composeAnchors.value
    .split(/[,+]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (!newWord || anchors.length === 0) {
    els.composeFeedback.textContent = "Enter both a new word name and at least one anchor word (e.g. ocean, tower, light).";
    return;
  }
  try {
    const res = await engine.insertFromAnchors(newWord, anchors);
    updateTelemetry();
    const nbrs = (res.meta?.neighbors || []).slice(0, 5).map((n) => n.word).join(", ");
    els.composeFeedback.textContent = res.alreadyExisted
      ? `"${res.word}" is already in the active vocabulary (id #${res.id}).`
      : `Inserted "${res.word}" (id #${res.id}, bias=${res.meta.bias.toFixed(2)}) via ${res.meta.source}. Nearest words: ${nbrs}`;
    els.composeWord.value = "";
  } catch (err) {
    els.composeFeedback.textContent = `Error: ${err.message}`;
  }
});

els.btnResetVocab.addEventListener("click", () => {
  if (!engine.ready) return;
  engine.resetVocabulary();
  engine.resetConversation();
  updateTelemetry();
});

els.btnLoadFullEG2.addEventListener("click", async () => {
  if (!engine.ready) {
    const ok = await ensureModelLoaded();
    if (!ok) return;
  }
  els.btnLoadFullEG2.disabled = true;
  try {
    await engine.loadFullEG2Encoder((msg) => {
      els.eg2Status.textContent = msg;
    });
    els.eg2WordInput.disabled = false;
    els.btnEncodeEG2.disabled = false;
    els.btnLoadFullEG2.textContent = "EmbeddingGemma-2 ONNX Loaded";
  } catch (err) {
    console.error(err);
    els.eg2Status.textContent = `Failed to load full EG2 ONNX: ${err?.message || String(err)}`;
    els.btnLoadFullEG2.disabled = false;
  }
});

els.btnEncodeEG2.addEventListener("click", async () => {
  const w = els.eg2WordInput.value.trim();
  if (!w) return;
  els.btnEncodeEG2.disabled = true;
  els.eg2Status.textContent = `Encoding "${w}" on-device with EmbeddingGemma-2 + ZCA + word_adapter...`;
  try {
    const res = await engine.insertWithFullEG2(w);
    updateTelemetry();
    const nbrs = (res.meta?.neighbors || []).slice(0, 5).map((n) => n.word).join(", ");
    els.eg2Status.textContent = res.alreadyExisted
      ? `"${res.word}" is already in the vocabulary.`
      : `Encoded & inserted "${res.word}" live via EmbeddingGemma-2! Nearest neighbors: ${nbrs}`;
    els.eg2WordInput.value = "";
  } catch (err) {
    els.eg2Status.textContent = `Error: ${err?.message || String(err)}`;
  } finally {
    els.btnEncodeEG2.disabled = false;
  }
});

// =========================================================================
// 7. Sliders, Tabs & BibTeX Copy
// =========================================================================
function bindSlider(inputEl, valEl, digits = 2) {
  const sync = () => {
    valEl.textContent = digits === 0 ? inputEl.value : parseFloat(inputEl.value).toFixed(digits);
  };
  inputEl.addEventListener("input", sync);
  sync();
}
bindSlider(els.ctrlTemp, els.valTemp, 2);
bindSlider(els.ctrlTopP, els.valTopP, 2);
bindSlider(els.ctrlRepPen, els.valRepPen, 2);
bindSlider(els.ctrlMaxToks, els.valMaxToks, 0);
bindSlider(els.ctrlOovBoost, els.valOovBoost, 1);

document.querySelectorAll(".demo-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const target = tab.getAttribute("data-tab");
    document.querySelectorAll(".demo-tab").forEach((t) => t.classList.toggle("active", t === tab));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${target}`));
  });
});

document.querySelectorAll(".bench-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const target = tab.getAttribute("data-bench");
    document.querySelectorAll(".bench-tab").forEach((t) => t.classList.toggle("active", t === tab));
    document.querySelectorAll(".bench-panel").forEach((p) => p.classList.toggle("active", p.id === `bench-${target}`));
  });
});

const copyBtn = document.getElementById("btnCopyBibtex");
copyBtn?.addEventListener("click", async () => {
  const code = document.getElementById("bibtexCode")?.textContent || "";
  try {
    await navigator.clipboard.writeText(code.trim());
    copyBtn.textContent = "Copied!";
    setTimeout(() => {
      copyBtn.textContent = "Copy BibTeX";
    }, 1800);
  } catch (_) {
    copyBtn.textContent = "Select & Copy";
  }
});

// Restore saved calibration (if previously calibrated on this device)
const savedCal = readSavedCalibration();
if (savedCal) {
  els.ctrlMemoryCap.value = String(savedCal.cap);
  const label = savedCal.cap === 1 ? "1 msg" : `${savedCal.cap} msgs`;
  els.calStatus.textContent = `Saved calibration: last ${label} (~${savedCal.tokS} tok/s)`;
}
syncMemoryCapUI();

initGeometryVisualizer();
renderSessionOovChips();
