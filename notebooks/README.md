# Training recipe (Google Colab)

Create a new notebook at [colab.research.google.com](https://colab.research.google.com),
set **Runtime -> Change runtime type -> T4 GPU** where the free tier
offers one, and run these cells in order.

This recipe is a template: it trains YOLO11n (`yolo11n.pt`) on a dataset
exported in YOLO11 format. Training a different checkpoint means
changing the checkpoint string in step 3 and the matching Roboflow
export format - that variant is not what this recipe does as written.

## 1. Install Ultralytics

```python
!pip install "ultralytics>=8.4.0" -q
```

## 2. Download your annotated dataset from Roboflow

Get this exact snippet from your Roboflow project: **Dataset version ->
Export Dataset -> format YOLO11 -> "show download code"**.
It will look like this (your key, workspace, project, and version
number will differ):

```python
!pip install roboflow -q

from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_PRIVATE_API_KEY")
project = rf.workspace("your-workspace").project("your-project-name")
version = project.version(1)
dataset = version.download("yolov11")
```

## 3. Train

```python
from ultralytics import YOLO

# Start from a pretrained nano checkpoint (transfer learning = fewer images needed)
model = YOLO("yolo11n.pt")

results = model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=80,
    imgsz=640,
    batch=16,
    patience=15,       # early stopping if no improvement
    name="lever-detector",
)
```

## 4. Validate

```python
metrics = model.val()
print(metrics.box.map50)   # mAP@50 - treat > 0.90 as a rough target for a clean 2-class set
```

That target is a heuristic to aim for, not a result measured for this
repository: record your actual value in `models/README.md`.

## 5. Download the trained weights

The training run is named `lever-detector`, so the best weights are at:

```python
from google.colab import files
files.download('runs/detect/lever-detector/weights/best.pt')
```

Save the downloaded file as `models/best.pt` in this repository, then run
`src/live_inference.py` locally.

## Tips for a small custom dataset

- As a starting point, a few hundred varied images per class is a
  reasonable scale for a 2-class nano model; how many you actually
  need depends on how varied the scene is.
- Vary lighting, angle, and background between shots - this matters far
  more than raw image count.
- Use Roboflow's built-in augmentations (rotation, brightness, blur) when
  generating the dataset version to multiply your effective dataset size
  for free.
- If `mAP50` is low, check class balance and re-label any ambiguous/blurry
  frames before adding more epochs.
