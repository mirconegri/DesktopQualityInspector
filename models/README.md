# Model weights

Trained weights are **not committed to git** (binary files, often 5-50MB+).
You produce your own by running the recipe in `notebooks/README.md`
against your dataset; the original model's dataset version and metrics
are not published in this repository, so the recipe reproduces the
method, not the exact original `best.pt`.

## Download

After running the training notebook on Google Colab, download the result.
The training run is named `lever-detector`, so the weights land at:

```python
# Last cell of the Colab notebook
from google.colab import files
files.download('runs/detect/lever-detector/weights/best.pt')
```

Place the downloaded file here as:

```
models/best.pt
```

Then run:

```bash
python src/live_inference.py --model models/best.pt
```

## Current model

The recipe trains YOLO11n. The training-image count and validation
metrics of any locally trained `best.pt` have not been recorded in this
repository yet - fill them in here after a training run instead of
leaving placeholders.

| Property | Value |
|---|---|
| Base architecture (recipe) | YOLO11n (`yolo11n.pt`) |
| Classes | `lever_open`, `lever_closed` |
| Training images | Not recorded in this repository |
| mAP50 (validation) | Not recorded in this repository |
| Trained on | Google Colab GPU runtime (recipe selects a T4 where available) |
