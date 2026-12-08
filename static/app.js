let currentStep = 0;
let activeJobId = null;
let pollTimeout = null;
let pollToken = 0;
let lastResult = null;
let activePlotTab = "main";
let renderedTabs = new Set();

const $ = (id) => document.getElementById(id);
const PLOT_FONT = { family: "Aptos, Segoe UI, Arial, sans-serif", size: 12, color: "#111111" };

/* ---------- Step Navigation ---------- */
function setStep(idx) {
  currentStep = Math.max(0, Math.min(3, idx));

  document.querySelectorAll(".crumb").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.step) === currentStep);
  });
  document.querySelectorAll(".step-pane").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.step) === currentStep);
  });

  $("backBtn").classList.toggle("hidden", currentStep === 0);
  $("nextBtn").textContent = currentStep === 3 ? "Run" : "Next";
  refreshSummary();
}

document.querySelectorAll(".crumb").forEach((btn) => {
  btn.addEventListener("click", () => setStep(Number(btn.dataset.step)));
});

$("backBtn").addEventListener("click", () => setStep(currentStep - 1));
$("nextBtn").addEventListener("click", () => {
  if (currentStep < 3) setStep(currentStep + 1);
  else startSimulation();
});

/* ---------- Presets ---------- */
$("presetSelect").addEventListener("change", (e) => {
  const p = e.target.value;
  if (!p) return;

  if (p === "baseline") {
    $("dragToggle").checked = false;
    $("rotToggle").checked = false;
    $("use3dToggle").checked = false;
    $("liftVal").value = 0;
    $("psiVal").value = 0;
    $("modeSingle").checked = true;
    setStep(0);
  } else if (p === "full3d") {
    $("dragToggle").checked = true;
    $("rotToggle").checked = true;
    $("use3dToggle").checked = true;
    $("liftVal").value = 0.2;
    $("psiVal").value = 2;
    $("modeSingle").checked = true;
    setStep(0);
  } else if (p === "sweep") {
    $("dragToggle").checked = false;
    $("rotToggle").checked = true;
    $("use3dToggle").checked = true;
    $("modeVariation").checked = true;
    setStep(3);
  }
  e.target.value = "";
  updateHints();
  refreshSummary();
});

/* ---------- Form Helpers ---------- */
function getMode() {
  return document.querySelector('input[name="expMode"]:checked').value;
}

function updateHints() {
  $("dragHint").textContent = $("dragToggle").checked ? "Knudsen Cd(Kn)" : "Constant Cd = 1.2";
  $("dimHint").textContent = $("use3dToggle").checked ? "3-D inertial" : "2-D equatorial";
}
["dragToggle", "use3dToggle", "rotToggle"].forEach((id) => {
  $(id).addEventListener("change", () => { updateHints(); refreshSummary(); });
});

function refreshSummary() {
  const parts = [
    $("dragToggle").checked ? "Cd(Kn)" : "Constant Cd = 1.2",
    Number($("liftVal").value) !== 0 ? `L/D = ${$("liftVal").value}` : "no lift",
    $("use3dToggle").checked ? `3-D (ψ = ${$("psiVal").value}°)` : "2-D",
    $("rotToggle").checked ? "rotation" : "no rotation",
  ];
  $("summaryPhysics").textContent = parts.join(", ");
  $("summaryTarget").textContent = $("hTargetVal").value;
  $("summarySpeed").textContent = $("u0Val").value;
}

const SWEEP_DEFAULTS = {
  lift: { from: -0.1, to: 0.1, step: 0.1 },
  psi: { from: 0, to: 2, step: 1 },
  h_target_km: { from: 6000, to: 12000, step: 3000 },
  u0: { from: 6000, to: 7000, step: 500 },
};

function applySweepDefaults(axis) {
  const sel = $(axis === "x" ? "varXSelect" : "varYSelect").value;
  const d = SWEEP_DEFAULTS[sel];
  if (!d) return;
  $(axis + "From").value = d.from;
  $(axis + "To").value = d.to;
  $(axis + "Step").value = d.step;
}

$("varXSelect").addEventListener("change", () => applySweepDefaults("x"));
$("varYSelect").addEventListener("change", () => applySweepDefaults("y"));

function collectPayload() {
  return {
    mode: getMode(),
    drag: $("dragToggle").checked,
    rotation: $("rotToggle").checked,
    use_3d: $("use3dToggle").checked,
    lift: parseFloat($("liftVal").value),
    psi: parseFloat($("psiVal").value),
    h_target_km: parseFloat($("hTargetVal").value),
    mass: parseFloat($("massVal").value),
    area: parseFloat($("areaVal").value),
    x0_km: parseFloat($("x0Val").value),
    y0_km: parseFloat($("y0Val").value),
    u0: parseFloat($("u0Val").value),
    b_start: parseFloat($("bStartVal").value),
    var_x: $("varXSelect").value,
    var_y: $("varYSelect").value,
    x_from: parseFloat($("xFrom").value),
    x_to: parseFloat($("xTo").value),
    x_step: parseFloat($("xStep").value),
    y_from: parseFloat($("yFrom").value),
    y_to: parseFloat($("yTo").value),
    y_step: parseFloat($("yStep").value),
    surface_metric: $("surfaceMetric").value,
  };
}

/* ---------- Single-Flight Polling ---------- */
function stopPolling() {
  pollToken += 1;
  if (pollTimeout) {
    clearTimeout(pollTimeout);
    pollTimeout = null;
  }
}

function setRunningUI(running) {
  $("playBtn").disabled = running;
  $("stopBtn").disabled = !running;
}

async function startSimulation() {
  const payload = collectPayload();
  if (payload.mode === "variation" && payload.var_x === payload.var_y) {
    $("statusText").textContent = "Select two different sweep variables for X and Y.";
    return;
  }

  stopPolling();
  const myToken = pollToken;
  setRunningUI(true);
  $("progressFill").style.width = "4%";
  $("statusText").textContent = "Starting...";

  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (myToken !== pollToken) return;
    activeJobId = data.job_id;
    pollJob(myToken);
  } catch (err) {
    setRunningUI(false);
    $("statusText").textContent = `Request failed: ${err.message}`;
  }
}

async function pollJob(myToken) {
  if (myToken !== pollToken || !activeJobId) return;
  try {
    const res = await fetch(`/api/status/${activeJobId}`);
    const job = await res.json();
    if (myToken !== pollToken) return;

    $("progressFill").style.width = `${job.progress || 0}%`;
    $("statusText").textContent = job.message || "";

    if (job.status === "done") {
      stopPolling();
      setRunningUI(false);
      lastResult = job.result;
      $("exportJsonBtn").disabled = false;
      renderResult(lastResult);
    } else if (job.status === "error" || job.status === "cancelled") {
      stopPolling();
      setRunningUI(false);
    } else {
      pollTimeout = setTimeout(() => pollJob(myToken), 350);
    }
  } catch (err) {
    stopPolling();
    setRunningUI(false);
    $("statusText").textContent = `Connection error: ${err.message}`;
  }
}

$("playBtn").addEventListener("click", startSimulation);
$("stopBtn").addEventListener("click", async () => {
  if (!activeJobId) return;
  await fetch(`/api/stop/${activeJobId}`, { method: "POST" });
  $("statusText").textContent = "Stopping...";
});

$("exportJsonBtn").addEventListener("click", () => {
  if (!lastResult) return;
  const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `titan_${lastResult.mode}_result.json`;
  a.click();
});

/* ---------- Cached Plot Panes ---------- */
const ALL_PANES = ["plotMain", "plotXY", "plotAlt", "plotSurface"];

function clearAllPlots() {
  renderedTabs.clear();
  ALL_PANES.forEach((id) => {
    const el = $(id);
    Plotly.purge(el);
    el.classList.add("hidden");
  });
}

function showPane(paneId) {
  $("emptyState").classList.add("hidden");
  ALL_PANES.forEach((id) => $(id).classList.toggle("hidden", id !== paneId));
}

function switchSingleTab(view) {
  if (!lastResult || lastResult.mode !== "single") return;
  activePlotTab = view;

  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === view);
  });

  const paneMap = { main: "plotMain", xy: "plotXY", alt: "plotAlt" };
  const targetId = paneMap[view];
  showPane(targetId);

  const betaTxt = lastResult.metrics.beta_deg.toFixed(4);
  if (view === "alt") {
    $("plotTitle").textContent = `Altitude Profile (β = ${betaTxt}°)`;
  } else if (view === "main" && lastResult.use_3d) {
    $("plotTitle").textContent = `3-D Trajectory (β = ${betaTxt}°)`;
  } else {
    $("plotTitle").textContent = `x-y Projection (β = ${betaTxt}°)`;
  }

  if (!renderedTabs.has(view)) {
    if (view === "main") renderMainPane(lastResult);
    else if (view === "xy") renderXYPane(lastResult, "plotXY");
    else if (view === "alt") renderAltPane(lastResult);
    renderedTabs.add(view);
  } else {
    Plotly.Plots.resize($(targetId));
  }
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchSingleTab(btn.dataset.view));
});

function renderResult(res) {
  clearAllPlots();
  if (res.mode === "variation") {
    $("telemetryBox").classList.add("hidden");
    $("plotTabs").classList.add("hidden");
    showPane("plotSurface");
    renderSurfacePlot(res);
  } else {
    populateTelemetry(res.metrics);
    $("telemetryBox").classList.remove("hidden");
    $("plotTabs").classList.remove("hidden");
    $("tabMain").textContent = res.use_3d ? "3-D Orbit" : "Orbit (x-y)";
    $("tabXY").classList.toggle("hidden", !res.use_3d);
    switchSingleTab("main");
  }
}

function populateTelemetry(m) {
  $("mBeta").textContent = `${m.beta_deg.toFixed(4)}°`;
  $("mDv").textContent = `${m.dv_ms.toFixed(1)} m/s`;
  $("mApo").textContent = `${m.apoapsis_km.toFixed(1)} km`;
  $("mPeri").textContent = `${m.periapsis_km.toFixed(1)} km`;
  $("mOrbit").textContent = `${m.sma_km.toFixed(0)} km / ${m.ecc.toFixed(3)}`;
  $("mImpact").textContent = `${m.impact_lat.toFixed(1)}°, ${m.impact_lon.toFixed(1)}°`;
}

function sphereMesh(radius, n = 18) {
  const x = [], y = [], z = [];
  for (let i = 0; i <= n; i++) {
    const phi = (Math.PI * i) / n;
    const xr = [], yr = [], zr = [];
    for (let j = 0; j <= n; j++) {
      const th = (2 * Math.PI * j) / n;
      xr.push(radius * Math.sin(phi) * Math.cos(th));
      yr.push(radius * Math.sin(phi) * Math.sin(th));
      zr.push(radius * Math.cos(phi));
    }
    x.push(xr); y.push(yr); z.push(zr);
  }
  return { x, y, z };
}

function renderMainPane(res) {
  if (!res.use_3d) {
    renderXYPane(res, "plotMain");
    return;
  }
  const tr = res.trajectory;
  const R = res.radius_km;
  const Ra = R + res.atm_height_km;
  const titan = sphereMesh(R, 18);
  const atm = sphereMesh(Ra, 14);

  Plotly.newPlot(
    $("plotMain"),
    [
      {
        type: "surface", x: titan.x, y: titan.y, z: titan.z,
        colorscale: [[0, "#d8a85c"], [1, "#e6c382"]], showscale: false, name: "Titan",
        hoverinfo: "skip",
      },
      {
        type: "surface", x: atm.x, y: atm.y, z: atm.z,
        colorscale: [[0, "#7dd3fc"], [1, "#7dd3fc"]], opacity: 0.14, showscale: false,
        name: "Atmosphere", hoverinfo: "skip",
      },
      {
        type: "scatter3d", mode: "lines", x: tr.x, y: tr.y, z: tr.z,
        name: "Trajectory", line: { color: "#2b40c9", width: 4 },
      },
      {
        type: "scatter3d", mode: "markers", x: [tr.apo.x], y: [tr.apo.y], z: [tr.apo.z],
        name: "Apoapsis", marker: { size: 5.5, color: "#d61f3c" },
      },
      {
        type: "scatter3d", mode: "markers", x: [tr.impact.x], y: [tr.impact.y], z: [tr.impact.z],
        name: "Impact", marker: { size: 6.5, color: "#8b2fc9", symbol: "diamond" },
      },
    ],
    {
      font: PLOT_FONT,
      paper_bgcolor: "#ffffff",
      margin: { t: 8, r: 8, b: 8, l: 8 },
      scene: {
        aspectmode: "data",
        xaxis: { title: "x (km)", backgroundcolor: "#ffffff", gridcolor: "#e0e0e0" },
        yaxis: { title: "y (km)", backgroundcolor: "#ffffff", gridcolor: "#e0e0e0" },
        zaxis: { title: "z (km)", backgroundcolor: "#ffffff", gridcolor: "#e0e0e0" },
      },
      legend: { orientation: "h", y: 0.99 },
    },
    { responsive: true }
  );
}

function renderXYPane(res, containerId) {
  const tr = res.trajectory;
  const R = res.radius_km;
  const Ra = R + res.atm_height_km;
  const th = Array.from({ length: 181 }, (_, i) => (2 * Math.PI * i) / 180);

  Plotly.newPlot(
    $(containerId),
    [
      {
        x: th.map((a) => R * Math.cos(a)), y: th.map((a) => R * Math.sin(a)),
        mode: "lines", fill: "toself", fillcolor: "rgba(216,168,92,0.28)",
        line: { color: "#8c6529", width: 1.5 }, name: "Titan surface",
      },
      {
        x: th.map((a) => Ra * Math.cos(a)), y: th.map((a) => Ra * Math.sin(a)),
        mode: "lines", line: { color: "#008fb3", dash: "dash", width: 1.2 },
        name: `Atmosphere (${res.atm_height_km.toFixed(0)} km)`,
      },
      {
        x: tr.x, y: tr.y, mode: "lines", name: "Trajectory",
        line: { color: "#2b40c9", width: 2 },
      },
      {
        x: [tr.apo.x], y: [tr.apo.y], mode: "markers", name: "Apoapsis",
        marker: { size: 9, color: "#d61f3c" },
      },
      {
        x: [tr.impact.x], y: [tr.impact.y], mode: "markers", name: "Impact",
        marker: { size: 11, color: "#8b2fc9", symbol: "star" },
      },
    ],
    {
      font: PLOT_FONT,
      paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
      margin: { t: 16, r: 16, b: 48, l: 60 },
      xaxis: { title: "x (km)", scaleanchor: "y", scaleratio: 1, gridcolor: "#e6e6e6" },
      yaxis: { title: "y (km)", gridcolor: "#e6e6e6" },
      legend: { orientation: "h", y: 1.08 },
    },
    { responsive: true }
  );
}

function renderAltPane(res) {
  const tr = res.trajectory;
  Plotly.newPlot(
    $("plotAlt"),
    [
      {
        x: tr.t, y: tr.alt, type: "scatter", mode: "lines", name: "Altitude",
        line: { color: "#2b40c9", width: 2 },
      },
      {
        x: [tr.t[0], tr.t[tr.t.length - 1]],
        y: [res.atm_height_km, res.atm_height_km],
        type: "scatter", mode: "lines", name: "Atmosphere limit",
        line: { color: "#008fb3", dash: "dash", width: 1.3 },
      },
    ],
    {
      font: PLOT_FONT,
      paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
      margin: { t: 16, r: 16, b: 48, l: 60 },
      xaxis: { title: "Time (s)", gridcolor: "#e6e6e6" },
      yaxis: { title: "Altitude (km)", gridcolor: "#e6e6e6" },
      legend: { orientation: "h", y: 1.08 },
    },
    { responsive: true }
  );
}

function renderSurfacePlot(res) {
  $("plotTitle").textContent = res.z_label;
  Plotly.newPlot(
    $("plotSurface"),
    [
      {
        type: "surface",
        x: res.x,
        y: res.y,
        z: res.z,
        colorscale: "RdBu",
        reversescale: false,
        colorbar: { thickness: 18, len: 0.85 },
        hovertemplate: `${res.x_label}: %{x}<br>${res.y_label}: %{y}<br>${res.z_label}: %{z:.3f}<extra></extra>`,
      },
    ],
    {
      font: PLOT_FONT,
      paper_bgcolor: "#ffffff",
      margin: { t: 10, r: 10, b: 10, l: 10 },
      scene: {
        camera: { eye: { x: 1.65, y: 1.55, z: 1.05 } },
        xaxis: { title: res.x_label, nticks: 5, zeroline: false, gridcolor: "#e0e0e0", backgroundcolor: "#ffffff" },
        yaxis: { title: res.y_label, nticks: 5, zeroline: false, gridcolor: "#e0e0e0", backgroundcolor: "#ffffff" },
        zaxis: { title: res.z_label, nticks: 6, zeroline: false, gridcolor: "#e0e0e0", backgroundcolor: "#ffffff" },
      },
    },
    { responsive: true }
  );
}

applySweepDefaults("x");
applySweepDefaults("y");
updateHints();
refreshSummary();