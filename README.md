# 🛡️ DeepGuard – AI-Powered Deepfake Face Detection

**DeepGuard** is an AI-powered deepfake face detection system designed to identify whether a face image is **REAL or FAKE** using Deep Learning and Computer Vision.

The project combines an **EfficientNetB0-based deep learning model**, an **MTCNN face detection pipeline**, a **FastAPI backend**, and a **Chrome Extension** to provide a simple and accessible way to analyze suspicious face images directly from a browser or local device.

The system is developed in two major phases: model development and application integration.

---

## ✨ Key Features

- **AI-Based Detection:** Uses a trained EfficientNetB0 model to classify face images as REAL or FAKE.
- **Face Detection with MTCNN:** Detects faces and selects the largest qualifying face for analysis.
- **Consistent Preprocessing:** Backend preprocessing follows the same pipeline used during model training.
- **Chrome Context Menu Integration:** Right-click any supported image and select "Analyze with DeepGuard".
- **Probability-Based Results:** Displays REAL probability, FAKE probability, and prediction confidence.
- **Local Image Upload:** Analyze images directly from your computer.
- **Backend Health Monitoring:** Displays the live connection status of the FastAPI server.
- **Modular Architecture:** Separates face detection, image processing, model inference, and API routing.

---

## 🏗️ Project Architecture

DeepGuard follows a modular architecture in which the Chrome Extension communicates with a FastAPI backend, which performs image preprocessing and deepfake prediction using the trained EfficientNetB0 model.

### System Workflow

```text
              USER
               |
               ▼
       Chrome Extension
               |
       Select an Image
               |
               ▼
        FastAPI Backend
               |
               ▼
        Image Processing
               |
               ▼
         MTCNN Detection
               |
       Largest Face Selected
               |
               ▼
       Face Preprocessing
               |
               ▼
       EfficientNetB0 Model
               |
               ▼
       REAL / FAKE Prediction
               |
               ▼
       Probability & Confidence
               |
               ▼
        Extension UI Result
```

### Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python, JavaScript |
| Deep Learning | TensorFlow / Keras |
| Model Architecture | EfficientNetB0 |
| Face Detection | MTCNN |
| Image Processing | Pillow (PIL) |
| Backend Framework | FastAPI |
| API Server | Uvicorn |
| Browser Integration | Chrome Extension (Manifest V3) |
| Testing | Pytest |

---

## 🧠 Development Phases

### Phase 1 – Deep Learning Model Development

The first phase focuses on developing and training the deepfake face classification model.

**Model Details:**

- Architecture: EfficientNetB0
- Learning Approach: Transfer Learning
- Classification Type: Binary Classification
- Dataset: 14,000 face images
  - 7,000 REAL images
  - 7,000 FAKE images
- Input Image Size: 224 × 224
- Face Detection: MTCNN
- Output Classes: REAL and FAKE

**Model Artifact:**

`deepguard_efficientnetb0.keras`

The trained model uses EfficientNetB0 as its feature extraction backbone and a classification head to distinguish between real and manipulated/generated face images.

### Phase 2 – Backend and Chrome Extension Integration

The second phase focuses on making the trained model accessible through a browser-based application.

**Backend Development:**
- Developed a modular FastAPI inference server.
- Integrated the trained EfficientNetB0 model.
- Implemented MTCNN-based face detection.
- Recreated the original training preprocessing pipeline.
- Added health-check and prediction endpoints.
- Implemented image validation and prediction handling.

**Chrome Extension Development:**
- Built using Chrome Extension Manifest V3.
- Added a right-click context menu for image analysis.
- Integrated the extension with the FastAPI backend.
- Implemented local image upload.
- Added backend connection monitoring.
- Designed a dark cybersecurity-themed interface.

---

## 🔬 Image Processing Pipeline

To maintain consistency between training and inference, the backend reproduces the preprocessing operations used during Phase 1.

The processing pipeline follows these steps:

| Step | Operation | Configuration |
|---|---|---|
| 1 | Face Detection | MTCNN |
| 2 | Detection Confidence | ≥ 0.90 |
| 3 | Minimum Face Size | 60 pixels |
| 4 | Face Selection | Largest qualifying face |
| 5 | Bounding Box Padding | 20% |
| 6 | Color Conversion | RGB |
| 7 | Image Resizing | 224 × 224 |
| 8 | Resize Algorithm | LANCZOS |
| 9 | Input Data Type | float32 |
| 10 | Input Pixel Range | 0–255 |

**Important:** The model expects input images in the 0–255 range. The backend preserves this input convention rather than applying additional normalization.

If no qualifying face is detected, the system returns a `NO FACE FOUND` result instead of attempting classification.

---

## 📁 Project Structure

```text
deepGuard/
│
├── deepguard_model_artifacts/
│   ├── deepguard_efficientnetb0.keras
│   ├── deepguard_finetuned_best.keras
│   ├── deepguard_head_best.keras
│   ├── inference_config.json
│   ├── model-ipynb.ipynb
│   ├── processed_metadata.csv
│   ├── failed_detections.csv
│   └── processed_faces/
│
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
│   │
│   └── requirements.txt
│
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
│
├── tests/
│   ├── test_api.py
│   └── test_prediction.py
│
└── README.md
```

---

## ⚙️ Installation and Setup

### Prerequisites

Make sure the following are installed:

- Python 3.12
- Google Chrome
- Git
- pip

Python 3.12 is the recommended environment for this project.

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd deepGuard
```

### 2. Create a Virtual Environment

For macOS:

```bash
python3.12 -m venv backend/.venv
```

Activate the environment:

```bash
source backend/.venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 4. Start the FastAPI Backend

Navigate to the backend directory:

```bash
cd backend
```

Start the server:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Once started, the backend loads the trained model and initializes the MTCNN face detector.

The server will be available at:

`http://127.0.0.1:8000`

---

## 🔌 API Documentation

DeepGuard uses FastAPI to expose the model through HTTP endpoints.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks backend and model status |
| POST | `/predict` | Accepts an image and returns a prediction |

### Health Check

Test whether the backend is running:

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

### Prediction Endpoint

The `/predict` endpoint accepts an uploaded image through a multipart HTTP request.

The backend then:

1. Validates the uploaded image.
2. Detects faces using MTCNN.
3. Selects the largest qualifying face.
4. Applies the required preprocessing.
5. Passes the processed face to EfficientNetB0.
6. Returns the prediction and probability scores.

---

## 🌐 Chrome Extension Setup

Follow these steps to install DeepGuard in Google Chrome.

1. Open Google Chrome.
2. Navigate to `chrome://extensions`.
3. Enable **Developer mode**.
4. Click **Load unpacked**.
5. Select the project's `extension/` folder.
6. Pin DeepGuard to your Chrome toolbar.

### How to Use DeepGuard

**Method 1: Right-Click Image Analysis**

1. Open a webpage containing a face image.
2. Right-click the image.
3. Select **Analyze with DeepGuard**.
4. The extension sends the image to the FastAPI backend.
5. View the prediction and probability scores in the extension interface.

**Method 2: Upload a Local Image**

1. Click the DeepGuard extension icon.
2. Select **Upload Local Image**.
3. Choose an image from your computer.
4. Wait for the backend to process the image.
5. View the analysis results.

### Prediction Results

The extension displays:

- **LIKELY REAL** – The model predicts the image as real.
- **LIKELY FAKE** – The model predicts the image as fake.
- **NO FACE FOUND** – No qualifying face was detected.

It also displays REAL probability, FAKE probability, and prediction confidence.

---

## 🧪 Running Tests

DeepGuard includes automated tests for API functionality and prediction-related operations.

Make sure the virtual environment is activated and run the following command from the project root:

```bash
pytest tests/ -v
```

---

## 🔐 Important Notes

- The FastAPI backend must be running before using image analysis through the extension.
- The trained model artifact and inference configuration must be available at their expected paths.
- MTCNN preprocessing parameters must remain consistent with the model's training pipeline.
- Images without a qualifying detected face cannot be classified.
- Prediction probabilities represent the model's output, not a guarantee of authenticity.

---

## 🚀 Future Improvements

Potential improvements for future versions include:

- Training on larger and more diverse real/fake datasets.
- Improving generalization across different deepfake generation techniques.
- Supporting multiple face analysis in a single image.
- Adding video-based deepfake detection.
- Improving robustness against image compression and resizing.
- Adding detailed face-level analysis and visualization.

---

## 🎯 Project Objective

DeepGuard aims to make deepfake detection more accessible by combining deep learning with browser integration. Instead of requiring users to run machine learning scripts manually, the system provides a simple interface to analyze face images and receive AI-based predictions.

**DeepGuard – Detecting the Difference Between Real and Fake.**