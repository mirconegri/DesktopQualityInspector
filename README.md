# DesktopQualityInspector

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLO-111111?style=for-the-badge)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Status](https://img.shields.io/badge/Status-Prototype-orange?style=for-the-badge)]()
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

> **[Visit the project website](https://desktopqualityinspector.mirconegri.com)**

Real-time visual state detection for mechanical components: a custom-trained YOLO model watches a live camera feed and draws a bounding box, class label, and confidence score for every detection above the confidence threshold - e.g. a lever in its open or closed state. Each frame is judged independently: there is no temporal smoothing and no single verdict, so the overlay follows whatever the model sees frame by frame.

Many quality checks come down to a single yes/no question that's normally answered by eye or with a dedicated sensor wired into a control system. DesktopQualityInspector answers it with a camera instead, building the entire pipeline - data collection, annotation, training, and inference - on consumer hardware and free-tier cloud services: a phone doubles as the camera via [DroidCam](https://dev47apps.com/), [Roboflow](https://roboflow.com) handles annotation and dataset versioning, [Google Colab](https://colab.research.google.com) provides GPU training, and inference runs locally through [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and OpenCV. The bundled example uses a simple two-state mechanical lever. The inference loop itself is class-agnostic - it draws whatever classes the trained model returns - but adapting it to your own states takes one small edit: set the `CLASS_COLORS` keys in [`src/config.py`](src/config.py) to your class names (classes without an entry render in white), then retrain.

## Table of Contents

- [Preview](#preview)
- [Features](#features)
- [Limitations](#limitations)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Design Decisions](#design-decisions)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Building Your Own Dataset](#building-your-own-dataset)
- [Training the Model](#training-the-model)
- [Configuration and Environment](#configuration-and-environment)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Preview

![Inspection pipeline diagram](assets/pipeline.png)

How a frame travels from the camera to the live overlay. This is a diagram of `src/live_inference.py`, not a screenshot: the operator window draws the same boxes, labels, and confidence scores on the real feed. A real screen recording (`assets/demo.gif`) has not been recorded yet - see [`assets/README.md`](assets/README.md).

## Features

- **Real-time state detection** - a bounding box, class label, and confidence score for every detection above the threshold, overlaid on the live feed and updated every frame; several boxes can appear on the same frame
- **Color-coded results** - classes listed in [`src/config.py`](src/config.py)'s `CLASS_COLORS` render in their configured BGR color; any other class the model returns falls back to white
- **Wireless webcam support** - use an Android phone as the camera via DroidCam; no capture card or USB webcam required (the DroidCam client and a shared Wi-Fi network are)
- **Camera index scanner** ([`scripts/list_cameras.py`](scripts/list_cameras.py)) - tries indices 0-5 and shows one still frame per working index, so you can tell which index is which device
- **Runtime flags for the common settings** - model path, camera source, confidence threshold, and inference resolution are CLI flags; class colors are edited in `src/config.py`
- **Live FPS overlay** - the instantaneous frame rate (1 / time since the previous frame, capture and drawing included, not averaged) shown on screen while testing
- **Clean shutdown** - once the camera is open, it is released and the windows are closed in a `finally` block, including when the loop errors mid-run
- **Documented training recipe** - a step-by-step Colab recipe ([`notebooks/README.md`](notebooks/README.md)) turns your own annotated dataset into a new `best.pt`; it is a template to run against your Roboflow project, not a bit-exact reproduction of the original model (see [Limitations](#limitations))
- **No dataset or weights in git** - dataset images and trained weights are deliberately kept out of git (see [Design Decisions](#design-decisions)), so the repository stays small and fast to clone; the README diagram in `assets/` is the one committed image
- **Smoke-tested** - a small `pytest` suite validates configuration wiring without needing a camera, model, or GPU (the runtime dependencies still need to be installed for the import test)

## Limitations

The following are open, known characteristics of the current pipeline rather than bugs to be silently discovered:

- Detection quality depends far more on training-data diversity (lighting, angle, background) than on raw photo count - a small but varied dataset consistently outperforms a large but repetitive one
- `cv2.CAP_DSHOW` is used explicitly to avoid a black-screen issue with virtual webcams on Windows (see [Design Decisions](#design-decisions)). It appears in two places - `open_camera()` in `src/live_inference.py` and `scripts/list_cameras.py` - and both need the backend dropped or replaced to run on Linux or macOS. As committed, the camera path is Windows-oriented
- Inference runs on CPU by default; around 10-15 FPS is adequate for a live desk-level demo but not for high-speed production-line throughput without a dedicated inference GPU or edge accelerator. That range is a rough expectation, not a benchmark recorded in this repository
- Each frame is judged independently: there is no temporal smoothing, no single open/closed verdict, and no OK/check mapping. If the model sees both states, both boxes are drawn, and borderline detections can flicker between frames
- The bundled example is a single binary state pair (`lever_open` / `lever_closed`), annotated with one bounding box per photo. The inference loop draws every detection the model returns, so multiple objects and more than two classes render fine, but that is untested against this project's dataset
- The camera scanner only tries indices 0-5, shows a single still frame per index (not a live preview), and silently skips indices that fail to open or return no frame
- The original Roboflow project is not linked from this repository and the trained model's image count and validation metrics are not recorded here, so the exact original `best.pt` cannot be reproduced from the repository alone. The recipe reproduces the method against your own dataset
- Streaming over Wi-Fi (DroidCam) introduces latency and is more sensitive to network quality than a wired USB camera

## How It Works

```mermaid
flowchart LR
    A[Data Collection] --> B[Roboflow Annotation]
    B --> C[Colab Training]
    C --> D[best.pt Weights]
    D --> E[Live Inference]
    E -->|per detection| F[lever_open]
    E -->|per detection| G[lever_closed]
```

1. **Data Collection** - photos of the component in each state, captured from a webcam or a phone repurposed as one via DroidCam.
2. **Roboflow Annotation** - one bounding box per photo, labeled with the target class; Roboflow versions the dataset and can apply light augmentation (rotation, brightness, blur) to multiply it for free.
3. **Colab Training** - the recipe in [`notebooks/README.md`](notebooks/README.md) fine-tunes a YOLO11n checkpoint (`yolo11n.pt`) on the annotated dataset on a Colab GPU runtime, producing `best.pt`.
4. **Live Inference** - [`src/live_inference.py`](src/live_inference.py) loads `best.pt` and runs it on every frame of a live camera feed, drawing a box, label, and confidence score for each detection above the threshold. Neither class is mapped to an OK/check verdict; interpreting the state is left to the operator.

## Tech Stack

| Dependency | Version | Notes |
|---|---|---|
| Python | 3.9+ | |
| ultralytics | >=8.4.0 | YOLO model implementation - training (Colab) and inference (local). The recipe as written trains YOLO11n (`yolo11n.pt`) |
| opencv-python | >=4.10.0 | Video capture, frame rendering, bounding-box overlay |
| DroidCam | - | Turns an Android phone into a wireless webcam over Wi-Fi; used for data collection and live demos, not a Python dependency |
| Roboflow | - | Browser-based annotation, dataset versioning, augmentation, and YOLO-format export |
| Google Colab | - | GPU runtime for training (the recipe selects a T4 where the free tier offers one); no local CUDA setup required |
| pytest | >=8.0.0 | Smoke tests for configuration wiring - dev-only, see [Testing](#testing) |

## Design Decisions

**Why DroidCam instead of a dedicated camera?** A phone turned into a wireless webcam over Wi-Fi removes any extra hardware purchase while exercising the exact same `cv2.VideoCapture` code path a USB or IP industrial camera would use - swapping in real hardware later is a `--source` value change, not a pipeline change.

**Why Roboflow instead of manual annotation?** Bounding-box labeling, dataset versioning, train/valid/test splitting, and augmentation are handled in one tool, with a one-click export directly into the format `ultralytics` expects - no custom conversion scripts to write or maintain.

**Why train on Google Colab instead of locally?** A GPU runtime with zero local CUDA/driver setup, in a recipe anyone cloning the repository can follow against their own dataset. The recipe is a template: it needs your Roboflow export snippet (your API key, workspace, and project), and the original dataset version and metrics are not published here, so it reproduces the method rather than the exact original weights.

**Why a nano (`n`) model?** `live_inference.py` targets real-time inference on a normal CPU, not a dedicated inference GPU. A YOLO11n checkpoint trades a small amount of accuracy for the speed a live demo needs, and is already more than sufficient for a simple binary-state detection task. The recipe trains `yolo11n.pt`; training a different checkpoint (for example a YOLO26n) means changing that string and the matching Roboflow export format, and is not what the committed recipe does.

**Why keep the dataset and weights out of git?** Images and `.pt` weight files are large binary artifacts that bloat repository history. The dataset is versioned on Roboflow and `best.pt` comes out of a Colab run - [`data/README.md`](data/README.md) and [`models/README.md`](models/README.md) document how to produce your own instead of committing them directly.

**Why `CAP_DSHOW` explicitly?** The default Windows video backend (MSMF) can show a black screen with virtual webcams like DroidCam; `cv2.CAP_DSHOW` avoids that failure mode reliably in both `open_camera()` and `scripts/list_cameras.py`. The trade-off is that both call sites are Windows-specific until the backend is changed.

## Project Structure

```
DesktopQualityInspector/
├── assets/                # Demo media and README images - see assets/README.md
│   ├── README.md
│   └── pipeline.png       # Pipeline diagram shown in the Preview above
├── data/                  # Dataset documentation - images are versioned on Roboflow, not in git
│   └── README.md
├── models/                # Trained weights - best.pt is gitignored, see models/README.md
│   └── README.md
├── notebooks/             # Step-by-step Google Colab training recipe
│   └── README.md
├── scripts/
│   └── list_cameras.py    # Utility to find the correct webcam / DroidCam index (0-5)
├── src/
│   ├── config.py          # Model path, camera source, confidence, image size, class colors
│   └── live_inference.py  # Main entry point - real-time detection loop
├── tests/
│   └── test_smoke.py      # Configuration/dependency smoke tests
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── requirements.txt       # Runtime dependencies
├── requirements-dev.txt   # Dev dependencies (pytest)
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9 or later
- A webcam - either built-in/USB, or an Android phone with the [DroidCam](https://dev47apps.com/) app and its Windows client installed, connected to the same Wi-Fi network as the host machine. The committed camera code uses the Windows `CAP_DSHOW` backend in both `src/live_inference.py` and `scripts/list_cameras.py`; on Linux or macOS, change that backend first (see [Limitations](#limitations))
- A free [Roboflow](https://roboflow.com) account, if you plan to annotate your own dataset (see [Building Your Own Dataset](#building-your-own-dataset))
- A Google account, if you plan to train your own model on Colab (see [Training the Model](#training-the-model))

### Installation

```bash
git clone https://github.com/mirconegri/DesktopQualityInspector.git
cd DesktopQualityInspector
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

Run only the activation line for your shell. Then train a model (see [Training the Model](#training-the-model)) - or otherwise obtain a trained `best.pt` - and place it in `models/`. No trained weights ship with the repository, and `live_inference.py` stops with a clear error until `models/best.pt` exists.

## Usage

### 1. Find your camera index

```bash
python scripts/list_cameras.py
```

Tries camera indices 0-5. For each index that opens and returns a frame, a window shows that single still frame with the index number overlaid, so you can identify which one is DroidCam and which is a built-in camera; indices that fail are skipped silently. Press any key to move to the next index, `q` to stop scanning.

### 2. Run live inference

```bash
python src/live_inference.py
python src/live_inference.py --model models/best.pt --source 1 --conf 0.6 --imgsz 640
```

| Flag | Default | Description |
|---|---|---|
| `--model` | `models/best.pt` | Path to the trained YOLO weights |
| `--source` | `0` | Camera index, or a video file / stream URL |
| `--conf` | `0.5` | Minimum confidence to draw a detection |
| `--imgsz` | `640` | Inference resolution - lower is faster, less accurate |

Defaults come from [`src/config.py`](src/config.py). A window opens with the live feed: a bounding box, class label, and confidence score for each detection above the threshold, plus an instantaneous FPS counter. Detections are drawn per frame with no smoothing or verdict, so both classes can appear at once. Press `q` to quit - the camera is released in a `finally` block, including when the loop errors.

## Building Your Own Dataset

The repository ships without a bundled dataset - bring your own photos of the states you want to classify.

1. **Capture photos** of the object in each state, varying angle, distance, lighting, and background between shots. Aim for a balanced set across at least 5-6 distinct angles and several lighting conditions - variety matters far more than raw volume.
2. **Annotate on [Roboflow](https://roboflow.com)** - create a free Object Detection project, upload your photos, and draw one bounding box per image, labeling each with a class name that matches [`src/config.py`](src/config.py)'s `CLASS_COLORS` keys **exactly** if you want that class drawn in its own color (unmatched classes render white).
3. **Generate a dataset version**, optionally with light augmentation (rotation, brightness, blur) to multiply a small dataset for free, then export in **YOLO11** format - the format the committed training recipe uses - and copy the generated download snippet for the training notebook.

Full details in [`data/README.md`](data/README.md).

## Training the Model

Training runs on [Google Colab](https://colab.research.google.com) - no local CUDA setup required. The complete recipe lives in [`notebooks/README.md`](notebooks/README.md); in short:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # nano checkpoint, transfer learning
results = model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=80,
    imgsz=640,
    batch=16,
    patience=15,
    name="lever-detector",
)
```

Validate with `model.val()` and check `metrics.box.map50`. Treat a value above roughly 0.90 as a rough target for a clean, simple binary-state dataset - a heuristic to aim for, not a result measured or recorded for this repository; a lower score usually points to a dataset issue (class imbalance, ambiguous frames) rather than a model issue. Download the resulting `best.pt` from `runs/detect/lever-detector/weights/best.pt`, place it in `models/`, and record the achieved metrics in [`models/README.md`](models/README.md).

## Configuration and Environment

Runtime defaults live in [`src/config.py`](src/config.py) so they can be changed once instead of edited across scripts:

| Setting | Default | Description |
|---|---|---|
| `DEFAULT_MODEL_PATH` | `models/best.pt` | Path to the trained weights file |
| `DEFAULT_SOURCE` | `0` | Webcam index used when `--source` is not passed |
| `DEFAULT_CONFIDENCE` | `0.5` | Minimum confidence to display a detection |
| `DEFAULT_IMGSZ` | `640` | Inference resolution used when `--imgsz` is not passed |
| `CLASS_COLORS` | `lever_open`: green, `lever_closed`: red | BGR color per class - keys must match the class names used on Roboflow exactly to get a custom color; classes without an entry render white |

No `.env` file or stored API keys are required to run inference locally. A Roboflow API key is only ever pasted transiently into the Colab training notebook and is never part of this repository.

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/
```

[`tests/test_smoke.py`](tests/test_smoke.py) checks that `config.py` exposes the settings `live_inference.py` depends on (including `DEFAULT_IMGSZ`), that the confidence threshold, image size, and class colors are well-formed, and that `ultralytics` and `opencv-python` import correctly - all without needing a camera, a trained model, or a GPU. The runtime dependencies from `requirements.txt` must be installed for the import test; `pytest` itself comes from `requirements-dev.txt`.

## Roadmap

Natural next steps for extending this pipeline beyond a single binary state:

1. **Multi-state / multi-class support** - generalize beyond one open/closed pair to N configurable states
2. **Edge deployment** - export to ONNX or TensorRT to run on a Raspberry Pi or Jetson instead of a desktop CPU
3. **Detection logging** - timestamped records of every state change, for traceability over time
4. **Lightweight web dashboard** - remote monitoring of live detections over the network
5. **Docker image** - a fully reproducible, one-command setup

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute.

Maintained by **Mirco Negri** — Computer Science @ UniTrento.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
