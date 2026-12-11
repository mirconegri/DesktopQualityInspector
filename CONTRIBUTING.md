# Contributing to DesktopQualityInspector

Contributions are welcome — especially dataset and training improvements, and fixes for cross-platform camera handling.

## How to contribute

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-feature`).
3. Commit your changes with a clear message in English.
4. Open a Pull Request describing what changed and how it was tested.

For bugs or feature ideas, open an [Issue](https://github.com/mirconegri/DesktopQualityInspector/issues).

## Guidelines

- Do not commit dataset images or trained weights (`best.pt`) — both are intentionally gitignored. Document how to reproduce them in `data/README.md` and `models/README.md` instead.
- Keep runtime defaults in `src/config.py` only; do not hard-code model paths, camera sources, or thresholds in other scripts.
- Class names in `src/config.py` (`CLASS_COLORS` keys) must match the class names used on Roboflow exactly.
- Run the smoke tests before opening a PR: `pip install pytest && pytest tests/` — they need no camera, model, or GPU.
- If you add a dependency, add it to `requirements.txt` with a minimum version and note it in the Tech Stack table in `README.md`.
