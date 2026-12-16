const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";
const MENU_ITEM_ID = "deepguard-analyze-image";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: MENU_ITEM_ID,
      title: "Analyze with DeepGuard",
      contexts: ["image"]
    });
  });
});

async function getBackendUrl() {
  const stored = await chrome.storage.local.get(["backendUrl"]);
  return stored.backendUrl || DEFAULT_BACKEND_URL;
}

// Save analysis result in storage
async function setAnalysisState(state) {
  await chrome.storage.local.set({
    deepguardState: {
      ...state,
      updatedAt: Date.now()
    }
  });
}
// Update extension badge
function updateBadge(text, color) {
  chrome.action.setBadgeText({ text });
  if (color) {
    chrome.action.setBadgeBackgroundColor({ color });
  }
}

// Send message to active tab
async function notifyTab(tabId, payload) {
  if (!tabId || tabId < 0) return;
  try {
    await chrome.tabs.sendMessage(tabId, payload);
  } catch {
    // Content script may not be available on restricted pages (e.g., chrome://, PDFs)
  }
}

// Fetch image from its URL
async function fetchImageBlobFromWorker(srcUrl) {
  const response = await fetch(srcUrl, {
    credentials: "include"
  });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} while fetching image.`);
  }
  const blob = await response.blob();
  if (!blob || blob.size === 0) {
    throw new Error("Fetched image is empty.");
  }
  return blob;
}
// Capture image through content script
async function captureImageFromContentScript(tabId, srcUrl) {
  if (!tabId || tabId < 0) {
    throw new Error("No active tab available for image capture.");
  }
  const response = await chrome.tabs.sendMessage(tabId, {
    type: "DEEPGUARD_CAPTURE_IMAGE",
    srcUrl
  });
  if (!response || !response.ok || !response.dataUrl) {
    throw new Error(
      (response && response.error) ||
        "Image could not be accessed due to browser security restrictions."
    );
  }
  const res = await fetch(response.dataUrl);
  return await res.blob();
}

// Retrieve image using available method
async function obtainImageBlob(tabId, srcUrl) {
  if (!srcUrl) {
    throw new Error("No image URL was provided by the browser.");
  }

  // blob: URLs belong to the page origin and cannot be fetched directly by the service worker
  if (srcUrl.startsWith("blob:")) {
    return await captureImageFromContentScript(tabId, srcUrl);
  }

  try {
    return await fetchImageBlobFromWorker(srcUrl);
  } catch (workerErr) {
    try {
      return await captureImageFromContentScript(tabId, srcUrl);
    } catch {
      throw new Error(
        `Unable to access the selected image (${workerErr.message}). The site may block cross-origin or hotlinked requests.`
      );
    }
  }
}

function inferFilename(srcUrl, mimeType) {
  try {
    if (!srcUrl.startsWith("data:") && !srcUrl.startsWith("blob:")) {
      const pathname = new URL(srcUrl).pathname;
      const last = pathname.split("/").pop();
      if (last && /\.(jpg|jpeg|png|webp|bmp)$/i.test(last)) {
        return last;
      }
    }
  } catch {
    // Ignore URL parse errors
  }

  if (mimeType === "image/png") return "image.png";
  if (mimeType === "image/webp") return "image.webp";
  return "image.jpg";
}

async function analyzeImage(info, tab) {
  const tabId = tab && typeof tab.id === "number" ? tab.id : -1;
  const srcUrl = info.srcUrl;
  const backendUrl = await getBackendUrl();

  updateBadge("...", "#00d4ff");
  await setAnalysisState({
    status: "analyzing",
    imageUrl: srcUrl,
    result: null,
    error: null
  });

  await notifyTab(tabId, {
    type: "DEEPGUARD_SHOW_TOAST",
    status: "analyzing"
  });

  if (chrome.action && typeof chrome.action.openPopup === "function") {
    try {
      await chrome.action.openPopup();
    } catch {
      // openPopup may require an active window or newer Chrome; toast + badge still inform the user
    }
  }

  let imageBlob;
  try {
    imageBlob = await obtainImageBlob(tabId, srcUrl);
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to load selected image.";
    updateBadge("ERR", "#ef4444");
    await setAnalysisState({
      status: "error",
      imageUrl: srcUrl,
      result: null,
      error: message
    });
    await notifyTab(tabId, {
      type: "DEEPGUARD_SHOW_TOAST",
      status: "error",
      message
    });
    return;
  }

  const formData = new FormData();
  const filename = inferFilename(srcUrl, imageBlob.type);
  formData.append("file", imageBlob, filename);

  let response;
  try {
    response = await fetch(`${backendUrl}/predict`, {
      method: "POST",
      body: formData
    });
  } catch {
    const message = `Cannot connect to DeepGuard backend at ${backendUrl}. Ensure the FastAPI server is running.`;
    updateBadge("OFF", "#ef4444");
    await setAnalysisState({
      status: "error",
      imageUrl: srcUrl,
      result: null,
      error: message
    });
    await notifyTab(tabId, {
      type: "DEEPGUARD_SHOW_TOAST",
      status: "error",
      message
    });
    return;
  }

  let data;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const detail =
      (data && (data.detail || data.message)) ||
      `Backend returned HTTP ${response.status}.`;
    updateBadge("ERR", "#ef4444");
    await setAnalysisState({
      status: "error",
      imageUrl: srcUrl,
      result: null,
      error: detail
    });
    await notifyTab(tabId, {
      type: "DEEPGUARD_SHOW_TOAST",
      status: "error",
      message: detail
    });
    return;
  }

  if (data && data.status === "NO_FACE_FOUND") {
    updateBadge("0", "#f59e0b");
    await setAnalysisState({
      status: "no_face",
      imageUrl: srcUrl,
      result: data,
      error: null
    });
    await notifyTab(tabId, {
      type: "DEEPGUARD_SHOW_TOAST",
      status: "no_face",
      result: data
    });
    return;
  }

  if (data && data.status === "success") {
    const isReal = data.prediction === "REAL";
    updateBadge(isReal ? "REAL" : "FAKE", isReal ? "#10b981" : "#ef4444");
    await setAnalysisState({
      status: "result",
      imageUrl: srcUrl,
      result: data,
      error: null
    });
    await notifyTab(tabId, {
      type: "DEEPGUARD_SHOW_TOAST",
      status: "result",
      result: data
    });
    return;
  }

  const unexpectedMsg = "Unexpected response format from DeepGuard backend.";
  updateBadge("ERR", "#ef4444");
  await setAnalysisState({
    status: "error",
    imageUrl: srcUrl,
    result: null,
    error: unexpectedMsg
  });
  await notifyTab(tabId, {
    type: "DEEPGUARD_SHOW_TOAST",
    status: "error",
    message: unexpectedMsg
  });
}

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId === MENU_ITEM_ID) {
    analyzeImage(info, tab);
  }
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message && message.type === "DEEPGUARD_GET_BACKEND_URL") {
    getBackendUrl().then((url) => sendResponse({ backendUrl: url }));
    return true;
  }
  return false;
});
