(() => {
  const TOAST_ID = "deepguard-floating-toast";
  let hideTimer = null;

  function removeToast() {
    const existing = document.getElementById(TOAST_ID);
    if (existing) {
      existing.remove();
    }
    if (hideTimer) {
      clearTimeout(hideTimer);
      hideTimer = null;
    }
  }

  function showToast(payload) {
    removeToast();

    const container = document.createElement("div");
    container.id = TOAST_ID;
    Object.assign(container.style, {
      position: "fixed",
      bottom: "20px",
      right: "20px",
      zIndex: "2147483647",
      width: "300px",
      padding: "14px 16px",
      borderRadius: "12px",
      background: "#0b1220",
      color: "#e2e8f0",
      border: "1px solid rgba(0, 212, 255, 0.35)",
      boxShadow: "0 14px 35px rgba(0, 0, 0, 0.55)",
      fontFamily:
        "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
      fontSize: "13px",
      lineHeight: "1.45"
    });

    const header = document.createElement("div");
    Object.assign(header.style, {
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      marginBottom: "6px"
    });

    const brand = document.createElement("strong");
    brand.textContent = "DeepGuard AI";
    Object.assign(brand.style, {
      color: "#00d4ff",
      fontSize: "13px",
      letterSpacing: "0.04em"
    });

    const closeBtn = document.createElement("button");
    closeBtn.textContent = "×";
    Object.assign(closeBtn.style, {
      background: "transparent",
      border: "none",
      color: "#94a3b8",
      fontSize: "18px",
      cursor: "pointer",
      lineHeight: "1",
      padding: "0 2px"
    });
    closeBtn.addEventListener("click", removeToast);

    header.appendChild(brand);
    header.appendChild(closeBtn);
    container.appendChild(header);

    const body = document.createElement("div");

    if (payload.status === "analyzing") {
      body.textContent = "Analyzing image with MTCNN + EfficientNetB0...";
      body.style.color = "#cbd5e1";
    } else if (payload.status === "result" && payload.result) {
      const isReal = payload.result.prediction === "REAL";
      const label = isReal ? "LIKELY REAL" : "LIKELY FAKE";
      const color = isReal ? "#10b981" : "#ef4444";
      container.style.borderColor = color;

      const verdict = document.createElement("div");
      verdict.textContent = label;
      Object.assign(verdict.style, {
        color,
        fontWeight: "700",
        fontSize: "15px",
        marginBottom: "4px"
      });

      const details = document.createElement("div");
      const confPct = (payload.result.confidence * 100).toFixed(1);
      const realPct = (payload.result.real_probability * 100).toFixed(1);
      const fakePct = (payload.result.fake_probability * 100).toFixed(1);
      details.textContent = `Confidence: ${confPct}% (Real: ${realPct}% | Fake: ${fakePct}%)`;
      details.style.color = "#cbd5e1";

      body.appendChild(verdict);
      body.appendChild(details);
      hideTimer = setTimeout(removeToast, 7000);
    } else if (payload.status === "no_face") {
      container.style.borderColor = "#f59e0b";
      const verdict = document.createElement("div");
      verdict.textContent = "NO FACE FOUND";
      Object.assign(verdict.style, {
        color: "#f59e0b",
        fontWeight: "700",
        fontSize: "14px",
        marginBottom: "4px"
      });
      const details = document.createElement("div");
      details.textContent =
        (payload.result && payload.result.message) ||
        "No qualifying face was detected in this image.";
      body.appendChild(verdict);
      body.appendChild(details);
      hideTimer = setTimeout(removeToast, 6000);
    } else {
      container.style.borderColor = "#ef4444";
      const verdict = document.createElement("div");
      verdict.textContent = "Analysis Failed";
      Object.assign(verdict.style, {
        color: "#ef4444",
        fontWeight: "700",
        fontSize: "14px",
        marginBottom: "4px"
      });
      const details = document.createElement("div");
      details.textContent = payload.message || "Unable to analyze image.";
      body.appendChild(verdict);
      body.appendChild(details);
      hideTimer = setTimeout(removeToast, 7000);
    }

    container.appendChild(body);
    document.body.appendChild(container);
  }

  function captureImageAsDataUrl(srcUrl) {
    return new Promise((resolve) => {
      const imgs = Array.from(document.querySelectorAll("img"));
      const match = imgs.find(
        (img) => img.currentSrc === srcUrl || img.src === srcUrl
      );

      if (!match || !match.complete || match.naturalWidth === 0) {
        resolve({
          ok: false,
          error: "Could not locate a loaded image element on the page."
        });
        return;
      }

      try {
        const canvas = document.createElement("canvas");
        canvas.width = match.naturalWidth;
        canvas.height = match.naturalHeight;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(match, 0, 0);
        const dataUrl = canvas.toDataURL("image/png");
        resolve({ ok: true, dataUrl });
      } catch {
        resolve({
          ok: false,
          error:
            "Browser security (tainted cross-origin canvas) prevented reading this image."
        });
      }
    });
  }

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (!message) return false;

    if (message.type === "DEEPGUARD_SHOW_TOAST") {
      showToast(message);
      return false;
    }

    if (message.type === "DEEPGUARD_CAPTURE_IMAGE") {
      captureImageAsDataUrl(message.srcUrl).then(sendResponse);
      return true;
    }

    return false;
  });
})();
