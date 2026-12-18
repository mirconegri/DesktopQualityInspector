# Dataset

The actual image dataset and annotations are **not stored in this repository**
(images are large and binary - bad fit for git). They live on Roboflow
instead.

- **Roboflow project**: not linked from this repository. The original
  project's URL, workspace, and dataset version are not published here,
  so the exact original dataset cannot be downloaded from this repo
  alone - bring your own Roboflow project (see below).
- **Classes**: `lever_open`, `lever_closed`
- **Annotation format used for training**: YOLO11 export (the format the
  committed training recipe consumes)

## Building your dataset

1. Create a Roboflow Object Detection project and annotate one bounding
   box per photo, with class names matching `src/config.py`'s
   `CLASS_COLORS` keys exactly if you want custom colors.
2. Generate a dataset version, then go to that version's
   "Export Dataset" page.
3. Choose format **YOLO11** and select "show download code".
4. Paste the generated snippet into step 2 of `notebooks/README.md`'s
   Colab recipe - it downloads your dataset version for training.

## Local folders (gitignored)

- `data/raw/` - original unlabeled photos captured during data collection.
- `data/processed/` - Roboflow export, used only locally during training.

These folders are not present in a fresh clone: create them locally
while you work. Their contents are excluded from version control via
`.gitignore`.
