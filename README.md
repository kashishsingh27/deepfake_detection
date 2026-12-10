# DeepGuard – AI-Powered Deepfake Face Detection

DeepGuard is a full-stack AI deepfake face detection system consisting of:
- **Phase 1 (Existing Model)**: An **EfficientNetB0** binary classifier (`deepguard_efficientnetb0.keras`) trained on 14,000 REAL and FAKE face images using **MTCNN** face detection.
- **Phase 2 (Backend)**: A modular **FastAPI** inference server that reproduces the exact Phase 1 MTCNN preprocessing pipeline (confidence `>= 0.90`, minimum face side `60px`, largest qualifying face, `20%` padding, RGB conversion, `224x224` LANCZOS resize, `0–255` float32 input).
- **Phase 2 (Chrome Extension)**: A **Manifest V3** Chrome Extension with right-click `"Analyze with DeepGuard"` context menu analysis, live backend health status, and a dark cybersecurity-themed popup UI.

---

## Project Structure

```text
deepGuard/
├── deepguard_model_artifacts/
│   ├── deepguard_efficientnetb0.keras   # Primary trained model
│   ├── deepguard_finetuned_best.keras   # Fine-tuning checkpoint
│   ├── deepguard_head_best.keras        # Head training checkpoint
│   ├── inference_config.json            # Preprocessing & threshold config
│   ├── model-ipynb.ipynb                # Original 14K training notebook
│   ├── processed_metadata.csv
│   ├── failed_detections.csv
│   └── processed_faces/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── routes/
│   │   │   └── prediction.py
│   │   ├── services/
│   │   │   ├── face_detection.py
│   │   │   ├── model_service.py
│   │   │   └── prediction_service.py
│   │   └── utils/
│   │       └── image_processing.py
│   └── requirements.txt
├── extension/
│   ├── manifest.json
│   ├── background.js
│   ├── content.js
│   ├── popup.html
│   ├── popup.css
│   ├── popup.js
│   └── assets/
│       ├── icon16.png
│       ├── icon48.png
│       └── icon128.png
├── tests/
│   ├── test_api.py
│   └── test_prediction.py
└── README.md
```

---

## Running the Application on macOS

### 1. Create and Activate Python Virtual Environment

Requires **Python 3.12** (recommended for TensorFlow on Apple Silicon / macOS):

```bash
cd /Users/kashishpratapsingh/Documents/deepGuard
python3.12 -m venv backend/.venv
source backend/.venv/bin/activate
```

### 2. Install Backend Requirements

```bash
pip install -r backend/requirements.txt
```

### 3. Start the FastAPI Server

Run Uvicorn from the `backend/` directory:

```bash
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The server loads `deepguard_model_artifacts/deepguard_efficientnetb0.keras` and initializes `MTCNN` once at startup.

### 4. Check the Health Endpoint

In a new terminal tab:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "deepguard_efficientnetb0.keras",
  "face_detector": "MTCNN",
  "error": null
}
```

### 5. Load the Chrome Extension

1. Open Google Chrome and navigate to `chrome://extensions`.
2. Toggle **Developer mode** ON (top-right corner).
3. Click **Load unpacked**.
4. Select the `extension/` folder inside `/Users/kashishpratapsingh/Documents/deepGuard/extension`.
5. Pin **DeepGuard – AI Deepfake Detector** to your Chrome toolbar for quick access.

### 6. Test Image Analysis from a Webpage

1. Open any webpage containing face images (e.g., news articles, Wikimedia Commons, or a local test page).
2. Right-click an image and select **Analyze with DeepGuard**.
3. The extension will fetch the image, send it to `http://127.0.0.1:8000/predict`, and display:
   - **LIKELY REAL** or **LIKELY FAKE** (or **NO FACE FOUND** if no qualifying face is detected)
   - Actual **REAL probability**, **FAKE probability**, and **Confidence** percentage.
4. You can also click the DeepGuard toolbar icon and use **Upload Local Image** to analyze a file from disk.

---

## Running Tests

With the virtual environment activated:

```bash
pytest tests/ -v
```
