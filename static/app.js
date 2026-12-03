(() => {
  const $ = (id) => document.getElementById(id);
  const el = {
    video: $("video"), overlay: $("overlay"), placeholder: $("placeholder"), hud: $("hud"),
    fps: $("fps"), latency: $("latency"), toggleBtn: $("toggleBtn"),
    status: $("status"), statusText: $("statusText"), banner: $("errorBanner"),
    letter: $("letter"), ring: $("ringFg"), confText: $("confText"), confBar: $("confBar"),
    top3: $("top3"), holdHint: $("holdHint"),
    output: $("output"), charCount: $("charCount"),
    spaceBtn: $("spaceBtn"), backBtn: $("backBtn"), clearBtn: $("clearBtn"),
    copyBtn: $("copyBtn"), speakBtn: $("speakBtn"),
    thr: $("thr"), thrVal: $("thrVal"), hold: $("hold"), holdVal: $("holdVal"),
    mode: $("mode"), showLm: $("showLm"), beep: $("beep"), flip: $("flip"),
  };

  const RING_LEN = 339.29;
  const MIN_INTERVAL_MS = 80;     // caps the loop at ~12 fps so the CPU is not overloaded
  const RELEASE_GAP_MS = 400;     // how long the sign must be gone before the same letter can repeat
  const SEND_WIDTH = 480;

  const HAND_CONNECTIONS = [
    [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
    [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17],
  ];

  const S = {
    running: false, stream: null, modelReady: false,
    holdLabel: null, holdStart: 0, lockedLabel: null, gapStart: null,
    frames: 0, fpsT0: performance.now(),
  };

  const capCanvas = document.createElement("canvas");
  const capCtx = capCanvas.getContext("2d");
  const octx = el.overlay.getContext("2d");
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  /* ---------- UI helpers ---------- */
  function setStatus(text, kind) {
    el.statusText.textContent = text;
    el.status.className = "pill pill-" + kind;
  }
  function showError(msg) { el.banner.textContent = msg; el.banner.hidden = false; }
  function clearError() { el.banner.hidden = true; }

  function pretty(label) {
    if (label === "space") return "␣";
    if (label === "del") return "⌫";
    if (label === "nothing") return "–";
    return label;
  }
  function setProgress(p) { el.ring.style.strokeDashoffset = String(RING_LEN * (1 - p)); }

  function showIdle() {
    el.letter.textContent = "–"; el.letter.classList.add("dim");
    el.confText.textContent = "0%"; el.confBar.style.width = "0%";
    el.top3.innerHTML = ""; setProgress(0);
    el.holdHint.textContent = S.running ? "No hand detected" : "Hold a sign steady to type it";
  }

  function showPrediction(d, thr) {
    el.letter.textContent = pretty(d.label);
    el.letter.classList.toggle("dim", d.confidence < thr);
    el.confText.textContent = Math.round(d.confidence * 100) + "%";
    el.confBar.style.width = Math.round(d.confidence * 100) + "%";
    el.confBar.classList.toggle("low", d.confidence < thr);
    el.top3.innerHTML = d.top
      .map((t) => `<li><span>${pretty(t.label)} <small>${t.label.length > 1 ? t.label : ""}</small></span><span>${Math.round(t.confidence * 100)}%</span></li>`)
      .join("");
  }

  /* ---------- typing logic ---------- */
  function beep() {
    if (!el.beep.checked) return;
    try {
      const ctx = beep.ctx || (beep.ctx = new (window.AudioContext || window.webkitAudioContext)());
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.frequency.value = 880; g.gain.value = 0.05;
      o.connect(g); g.connect(ctx.destination);
      o.start(); o.stop(ctx.currentTime + 0.07);
    } catch (_) {}
  }
  function updateCount() { el.charCount.textContent = el.output.value.length + " chars"; }
  function addText(s) { el.output.value += s; updateCount(); }
  function backspace() { el.output.value = el.output.value.slice(0, -1); updateCount(); }

  function commit(label) {
    if (label === "space") addText(" ");
    else if (label === "del") backspace();
    else addText(label);
    beep();
    el.letter.classList.remove("flash"); void el.letter.offsetWidth; el.letter.classList.add("flash");
  }

  function resetHold() { S.holdLabel = null; setProgress(0); }

  function markGap(now) {
    if (S.gapStart === null) S.gapStart = now;
    if (now - S.gapStart > RELEASE_GAP_MS) S.lockedLabel = null;
  }

  function handleResult(d) {
    drawOverlay(d);
    const now = performance.now();
    const thr = parseFloat(el.thr.value);
    const holdMs = parseFloat(el.hold.value);

    if (!d.hand) { showIdle(); resetHold(); markGap(now); return; }

    showPrediction(d, thr);

    if (d.motion) {
      commit(d.label);
      S.lockedLabel = d.label;
      S.gapStart = null;
      resetHold();
      setProgress(1);
      el.holdHint.textContent = `Motion sign '${d.label}' added!`;
      return;
    }

    const confident = d.confidence >= thr && d.label !== "nothing";
    if (!confident) {
      resetHold(); markGap(now);
      el.holdHint.textContent = "Not sure yet – adjust your hand";
      return;
    }
    S.gapStart = null;

    if (d.label === S.lockedLabel) {
      resetHold();
      el.holdHint.textContent = "Added – change sign or lower your hand to repeat";
      return;
    }
    if (S.holdLabel !== d.label) { S.holdLabel = d.label; S.holdStart = now; }
    const p = Math.min(1, (now - S.holdStart) / holdMs);
    setProgress(p);
    el.holdHint.textContent = "Hold steady…";
    if (p >= 1) { commit(d.label); S.lockedLabel = d.label; resetHold(); }
  }

  /* ---------- drawing ---------- */
  function drawOverlay(d) {
    const W = el.overlay.width, H = el.overlay.height;
    octx.clearRect(0, 0, W, H);
    if (!d.hand) return;

    const [x1, y1, x2, y2] = d.box;
    octx.lineWidth = 3;
    octx.strokeStyle = "#22d3b6";
    octx.strokeRect(x1 * W, y1 * H, (x2 - x1) * W, (y2 - y1) * H);

    if (el.showLm.checked) {
      octx.strokeStyle = "rgba(124,92,255,.9)"; octx.lineWidth = 2;
      octx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        octx.moveTo(d.landmarks[a][0] * W, d.landmarks[a][1] * H);
        octx.lineTo(d.landmarks[b][0] * W, d.landmarks[b][1] * H);
      }
      octx.stroke();
      octx.fillStyle = "#fff";
      for (const [x, y] of d.landmarks) {
        octx.beginPath(); octx.arc(x * W, y * H, 3, 0, Math.PI * 2); octx.fill();
      }
    }

    if (d.trail && d.trail.length >= 2) {
      octx.strokeStyle = "#ffd166"; octx.lineWidth = 4; octx.lineCap = "round"; octx.lineJoin = "round";
      octx.beginPath();
      octx.moveTo(d.trail[0][0] * W, d.trail[0][1] * H);
      for (let i = 1; i < d.trail.length; i++) {
        octx.lineTo(d.trail[i][0] * W, d.trail[i][1] * H);
      }
      octx.stroke();
    }
  }

  /* ---------- camera + loop ---------- */
  async function tick() {
    const vw = el.video.videoWidth, vh = el.video.videoHeight;
    if (!vw) return;
    capCanvas.width = SEND_WIDTH;
    capCanvas.height = Math.round((SEND_WIDTH * vh) / vw);
    capCtx.drawImage(el.video, 0, 0, capCanvas.width, capCanvas.height);
    const blob = await new Promise((res) => capCanvas.toBlob(res, "image/jpeg", 0.8));

    const t0 = performance.now();
    const mode = el.mode ? el.mode.value : "hybrid";
    const r = await fetch(`/api/predict?flip=${el.flip.checked ? 1 : 0}&mode=${encodeURIComponent(mode)}`, {
      method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob,
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      throw new Error(j.error || `Server error ${r.status}`);
    }
    const data = await r.json();
    el.latency.textContent = Math.round(performance.now() - t0) + " ms";
    handleResult(data);

    S.frames++;
    const now = performance.now();
    if (now - S.fpsT0 >= 1000) {
      el.fps.textContent = Math.round((S.frames * 1000) / (now - S.fpsT0)) + " fps";
      S.frames = 0; S.fpsT0 = now;
    }
  }

  async function loop() {
    while (S.running) {
      const t = performance.now();
      try { await tick(); clearError(); }
      catch (e) { showError(e.message || String(e)); await sleep(1000); }
      await sleep(Math.max(0, MIN_INTERVAL_MS - (performance.now() - t)));
    }
  }

  async function startCamera() {
    clearError();
    try {
      S.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
      });
    } catch (e) {
      showError("Could not open the camera: " + e.message + ". Allow camera access in your browser.");
      return;
    }
    el.video.srcObject = S.stream;
    await el.video.play();
    el.overlay.width = el.video.videoWidth;
    el.overlay.height = el.video.videoHeight;
    el.placeholder.hidden = true; el.hud.hidden = false;
    el.toggleBtn.textContent = "Stop camera"; el.toggleBtn.classList.add("stop");
    setStatus("Live", "live");
    S.running = true; S.lockedLabel = null; S.gapStart = null; resetHold();
    loop();
  }

  function stopCamera() {
    S.running = false;
    if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
    el.video.srcObject = null;
    octx.clearRect(0, 0, el.overlay.width, el.overlay.height);
    el.placeholder.hidden = false; el.hud.hidden = true;
    el.toggleBtn.textContent = "Start camera"; el.toggleBtn.classList.remove("stop");
    setStatus(S.modelReady ? "Model ready" : "Model not loaded", S.modelReady ? "ok" : "err");
    showIdle();
  }

  /* ---------- wiring ---------- */
  el.toggleBtn.onclick = () => (S.running ? stopCamera() : startCamera());
  el.spaceBtn.onclick = () => addText(" ");
  el.backBtn.onclick = backspace;
  el.clearBtn.onclick = () => { el.output.value = ""; updateCount(); };
  el.copyBtn.onclick = async () => {
    try { await navigator.clipboard.writeText(el.output.value); el.copyBtn.textContent = "Copied ✓"; }
    catch (_) { el.output.select(); document.execCommand("copy"); el.copyBtn.textContent = "Copied ✓"; }
    setTimeout(() => (el.copyBtn.textContent = "Copy"), 1200);
  };
  el.speakBtn.onclick = () => {
    const text = el.output.value.trim();
    if (!text || !("speechSynthesis" in window)) return;
    speechSynthesis.cancel();
    speechSynthesis.speak(new SpeechSynthesisUtterance(text.toLowerCase()));
  };
  el.output.addEventListener("input", updateCount);
  el.thr.oninput = () => (el.thrVal.textContent = Math.round(el.thr.value * 100) + "%");
  el.hold.oninput = () => (el.holdVal.textContent = (el.hold.value / 1000).toFixed(1) + " s");

  /* ---------- startup ---------- */
  (async () => {
    try {
      const j = await (await fetch("/api/health")).json();
      S.modelReady = j.model_loaded;
      if (j.model_loaded) setStatus(`Model ready · ${j.device}`, "ok");
      else { setStatus("Model not loaded", "err"); showError(j.error || "Model not loaded"); }
    } catch (_) {
      setStatus("Server offline", "err"); showError("Cannot reach the server. Is app.py running?");
    }
    showIdle(); updateCount();
  })();
})();
