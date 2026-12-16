const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";

// Get popup elements
const elements = {
  refreshHealthBtn: document.getElementById("refreshHealthBtn"),
  healthText: document.getElementById("healthText"),
  idleState: document.getElementById("idleState"),
  loadingState: document.getElementById("loadingState"),
  resultState: document.getElementById("resultState"),
  noFaceState: document.getElementById("noFaceState"),
  errorState: document.getElementById("errorState"),
  previewWrapper: document.getElementById("previewWrapper"),
  previewImage: document.getElementById("previewImage"),
  verdictBadge: document.getElementById("verdictBadge"),
  confidenceValue: document.getElementById("confidenceValue"),
  realProbText: document.getElementById("realProbText"),
  realProbBar: document.getElementById("realProbBar"),
  fakeProbText: document.getElementById("fakeProbText"),
  fakeProbBar: document.getElementById("fakeProbBar"),
  facesMeta: document.getElementById("facesMeta"),
  noFaceMessage: document.getElementById("noFaceMessage"),
  errorMessage: document.getElementById("errorMessage"),
  fileInput: document.getElementById("fileInput"),
  clearBtn: document.getElementById("clearBtn"),
  backendUrlLabel: document.getElementById("backendUrlLabel")
};

// Get saved backend URL
async function getBackendUrl() {
  const stored = await chrome.storage.local.get(["backendUrl"]);
  return stored.backendUrl || DEFAULT_BACKEND_URL;
}


function setHealthBadge(state, text) {
  elements.refreshHealthBtn.classList.remove(
    "health-online",
    "health-offline",
    "health-checking"
  );
  elements.refreshHealthBtn.classList.add(state);
  elements.healthText.textContent = text;
}
// Update backend connection status
async function checkBackendHealth() {
  const backendUrl = await getBackendUrl();
  elements.backendUrlLabel.textContent = `Backend: ${backendUrl}`;
  setHealthBadge("health-checking", "Checking...");

  try {
    const response = await fetch(`${backendUrl}/health`);
    if (!response.ok) {
      setHealthBadge("health-offline", `Error ${response.status}`);
      return;
    }
    const data = await response.json();
    if (data.model_loaded) {
      setHealthBadge("health-online", "Connected");
    } else {
      setHealthBadge("health-offline", "Model Error");
    }
  } catch {
    setHealthBadge("health-offline", "Offline");
  }
}

function hideAllStates() {
  elements.idleState.classList.add("hidden");
  elements.loadingState.classList.add("hidden");
  elements.resultState.classList.add("hidden");
  elements.noFaceState.classList.add("hidden");
  elements.errorState.classList.add("hidden");
}

function renderState(state) {
  hideAllStates();

  if (!state || !state.status || state.status === "idle") {
    elements.idleState.classList.remove("hidden");
    elements.clearBtn.classList.add("hidden");
    return;
  }

  elements.clearBtn.classList.remove("hidden");

  if (state.status === "analyzing") {
    elements.loadingState.classList.remove("hidden");
    return;
  }

  if (state.status === "result" && state.result) {
    const res = state.result;
    const isReal = res.prediction === "REAL";
    const realPct = (res.real_probability * 100).toFixed(2);
    const fakePct = (res.fake_probability * 100).toFixed(2);
    const confPct = (res.confidence * 100).toFixed(2);

    if (state.imageUrl) {
      elements.previewImage.src = state.imageUrl;
      elements.previewWrapper.classList.remove("hidden");
    } else {
      elements.previewWrapper.classList.add("hidden");
    }

    elements.verdictBadge.textContent = isReal ? "LIKELY REAL" : "LIKELY FAKE";
    elements.verdictBadge.classList.remove("verdict-real", "verdict-fake");
    elements.verdictBadge.classList.add(isReal ? "verdict-real" : "verdict-fake");

    elements.confidenceValue.textContent = `${confPct}%`;
    elements.realProbText.textContent = `${realPct}%`;
    elements.realProbBar.style.width = `${Math.min(100, Math.max(0, res.real_probability * 100))}%`;
    elements.fakeProbText.textContent = `${fakePct}%`;
    elements.fakeProbBar.style.width = `${Math.min(100, Math.max(0, res.fake_probability * 100))}%`;

    const faceCount = res.faces_detected || 1;
    elements.facesMeta.textContent =
      faceCount > 1
        ? `${faceCount} qualifying faces detected — analyzed largest face.`
        : "1 qualifying face detected and analyzed.";

    elements.resultState.classList.remove("hidden");
    return;
  }

  if (state.status === "no_face") {
    elements.noFaceMessage.textContent =
      (state.result && state.result.message) ||
      "No qualifying face detected in this image.";
    elements.noFaceState.classList.remove("hidden");
    return;
  }

  elements.errorMessage.textContent =
    state.error || "An unknown error occurred during analysis.";
  elements.errorState.classList.remove("hidden");
}

async function analyzeLocalFile(file) {
  const backendUrl = await getBackendUrl();
  const previewUrl = URL.createObjectURL(file);

  const analyzingState = {
    status: "analyzing",
    imageUrl: previewUrl,
    result: null,
    error: null
  };
  await chrome.storage.local.set({ deepguardState: analyzingState });
  renderState(analyzingState);

  const formData = new FormData();
  formData.append("file", file, file.name);

  try {
    const response = await fetch(`${backendUrl}/predict`, {
      method: "POST",
      body: formData
    });
    const data = await response.json().catch(() => null);

    if (!response.ok) {
      const next = {
        status: "error",
        imageUrl: previewUrl,
        result: null,
        error:
          (data && (data.detail || data.message)) ||
          `Backend returned HTTP ${response.status}.`
      };
      await chrome.storage.local.set({ deepguardState: next });
      renderState(next);
      return;
    }

    if (data && data.status === "NO_FACE_FOUND") {
      const next = {
        status: "no_face",
        imageUrl: previewUrl,
        result: data,
        error: null
      };
      await chrome.storage.local.set({ deepguardState: next });
      renderState(next);
      return;
    }

    if (data && data.status === "success") {
      const next = {
        status: "result",
        imageUrl: previewUrl,
        result: data,
        error: null
      };
      await chrome.storage.local.set({ deepguardState: next });
      renderState(next);
      return;
    }

    throw new Error("Unexpected response from backend.");
  } catch (err) {
    const next = {
      status: "error",
      imageUrl: previewUrl,
      result: null,
      error:
        err instanceof TypeError
          ? `Cannot connect to DeepGuard backend at ${backendUrl}. Ensure the FastAPI server is running.`
          : err.message
    };
    await chrome.storage.local.set({ deepguardState: next });
    renderState(next);
  }
}

elements.refreshHealthBtn.addEventListener("click", checkBackendHealth);

elements.fileInput.addEventListener("change", (event) => {
  const file = event.target.files && event.target.files[0];
  if (file) {
    analyzeLocalFile(file);
  }
  event.target.value = "";
});

elements.clearBtn.addEventListener("click", async () => {
  await chrome.storage.local.remove(["deepguardState"]);
  chrome.action.setBadgeText({ text: "" });
  renderState({ status: "idle" });
});

chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName === "local" && changes.deepguardState) {
    renderState(changes.deepguardState.newValue);
  }
});

document.addEventListener("DOMContentLoaded", async () => {
  checkBackendHealth();
  const stored = await chrome.storage.local.get(["deepguardState"]);
  renderState(stored.deepguardState);
});
