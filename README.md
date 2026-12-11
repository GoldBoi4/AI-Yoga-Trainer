![AI Yoga Trainer](assets/header.svg)

# AI Yoga Trainer

An experimental computer vision project exploring local webcam landmark tracking and machine learning classification of yoga poses. Built as a student engineering project, not a validated exercise or medical guidance system.

**Status:** Portfolio refactor · runtime verification pending

## Project overview

The original project explored MediaPipe pose landmarks, reference-angle comparisons, voice feedback, and a dense neural network. This cleaned version focuses on landmark visualization and optional model-based classification rather than unverified corrective instructions.

| Component | Technology |
|---|---|
| Camera and display | OpenCV |
| Landmark estimation | MediaPipe Pose |
| Feature representation | NumPy, 66 relative x/y coordinates |
| Experimental classifier | TensorFlow / Keras, dense layers 128 and 64 |

## Architecture

```mermaid
flowchart LR
    A[Local webcam] --> B[MediaPipe landmarks]
    B --> C[OpenCV visualization]
    B --> D[66 coordinate features]
    D --> E[Optional trained classifier]
    E --> C
```

## Run locally

Recommended starting environment: Python 3.11 with a desktop GUI and webcam. Dependency versions are proposed compatibility constraints, not a verified lockfile.

```bash
python -m venv .venv
```

Activate on Windows PowerShell: `.venv\Scripts\Activate.ps1` (or `source .venv/bin/activate` on Linux/macOS).

```bash
python -m pip install -r requirements.txt
python src/app.py
```

Press Q or Escape to exit. No model is needed for landmark visualization.

## Optional classifier training

Use only authorized landmark arrays, one numeric `.npy` file per class, each with shape `(n, 66)`. The original format stores x/y offsets from landmark zero in MediaPipe order, using mirrored frames. Keep private training data outside the public repository.

```bash
python -m pip install -r requirements-training.txt
python training/train.py data
python src/app.py --model models/model.keras --labels models/labels.npy
```

Training accuracy is not evidence of generalization. Evaluate using separate recording sessions and participants before making accuracy claims. The original archive did not include a trained model.

## Repository layout

```
assets/header.svg
src/app.py
src/features.py
training/train.py
tests/test_features.py
requirements.txt
requirements-training.txt
README.md
```

## Privacy and limitations

- Webcam processing is local in this refactor; no application network upload or frame storage is implemented.
- Original reference photographs, landmark arrays and legacy scripts are omitted from this public-ready package pending ownership and privacy review. Retain your original archive privately.
- Classifier output is experimental; it does not assess health, fitness, body shape or exercise safety.
- Camera, dependency installation and model training have not been verified in the target environment.
- No accuracy or performance benchmark is claimed.

## Development notes

The original inference script used a random prediction despite loading a model. This refactor replaces that placeholder with actual optional model inference. The training loader now handles unequal class sample counts and stable label ordering. Original image/video API mismatches and incomplete entry points are avoided by a single explicit webcam entry point. Voice feedback and reference-angle experiments are not included in this cleaned release.
