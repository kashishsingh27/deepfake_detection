
# DeepGuard Documentation

## Overview
DeepGuard is a Chrome extension that checks whether a face image is real or AI-generated. The extension sends the image to a local FastAPI backend, which detects the face and classifies it.

## Architecture
Chrome Extension -> FastAPI Backend -> MTCNN (face detection) -> EfficientNetB0 (real/fake classifier) -> Result in popup

## Project Structure
- backend/app/ : FastAPI app (config, routes, services, utils)
- deepguard_model_artifacts/ : trained models, inference config, notebook
- extension/ : Chrome extension (manifest, popup, background and content scripts)
- tests/ : API and prediction tests

## Setup

### Windows (Git Bash)
    python -m venv venv
    source venv/Scripts/activate
    cd backend
    pip install -r requirements.txt
    uvicorn app.main:app --host 127.0.0.1 --port 8000

### macOS
    python3.12 -m venv backend/.venv
    source backend/.venv/bin/activate
    pip install -r backend/requirements.txt
    cd backend
    uvicorn app.main:app --host 127.0.0.1 --port 8000

Python 3.12 is recommended; 3.11 also worked on Windows.

## API Endpoints
- GET /health : returns status, model_loaded, model_name, face_detector, error
- POST /predict : accepts an image and returns the label (LIKELY REAL / LIKELY FAKE / NO FACE FOUND), real and fake probabilities, and confidence

## Loading the Extension
1. Open chrome://extensions and enable Developer mode.
2. Click Load unpacked and select the extension/ folder.
3. Pin DeepGuard to the toolbar.

## Usage
- Right-click an image and choose "Analyze with DeepGuard".
- Or click the toolbar icon and use "Upload Local Image".
- Keep the backend server running while using the extension.

## Tests
Run from the project root with the venv active:
    pytest tests/ -v

## Known Issues
- Windows: a file named ".gitignore " (trailing space) exists in the repo history and breaks checkout. Remove it with git rm in a Linux/Mac environment.
- Newer deepfake generators may fool the model.
- Images only; no video support.

## Future Work
Video support, Grad-CAM heatmaps to explain predictions, Firefox support.
EOF
