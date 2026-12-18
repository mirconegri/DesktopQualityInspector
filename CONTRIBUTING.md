# Contributing to DesktopQualityInspector

Contributions are welcome — especially dataset and training improvements, and fixes for cross-platform camera handling.

## How to contribute

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-feature`).
3. Commit your changes with a clear message in English.
4. Open a Pull Request describing what changed and how it was tested.

For bugs or feature ideas, open an [Issue](https://github.com/mirconegri/DesktopQualityInspector/issues).

## Guidelines

- Do not commit dataset images or trained weights (`best.pt`) — both are intentionally gitignored. Document how to produce your own in `data/README.md` and `models/README.md` instead.
- Keep inference runtime defaults in `src/config.py` (model path, camera source, confidence, image size); do not hard-code them in other scripts. Script-local constants such as the camera scanner's `MAX_INDEX_TO_TRY` stay in their script.
- Class names in `src/config.py` (`CLASS_COLORS` keys) must match the class names used on Roboflow exactly for a class to get its custom color; classes without an entry render white.
- Run the smoke tests before opening a PR: `pip install -r requirements.txt -r requirements-dev.txt && pytest tests/` — they need no camera, model, or GPU, but the import test needs the runtime dependencies installed.
- If you add a dependency, add it to `requirements.txt` with a minimum version and note it in the Tech Stack table in `README.md`.
