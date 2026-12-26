# Contributing to BitLens

Thank you for helping improve **BitLens**!

## Development Setup

```bash
# Python profiler + tests
cd python
pip install -e ".[test]"
python -m pytest tests/ -v

# Web studio + static export
npm install
npm run typecheck
npm run lint
npm test
npm run build
```

## Guidelines
- **Math parity:** Memory formulas (`layerFlashBytes`, `layerSramBytes`, `computeBudget`) and hardware targets in `src/lib/` and `src/data/` must stay 1:1 with `python/bitlens/`.
- **Security:** Never weaken `weights_only=True` default checkpoint loading in `cli.py` or add network telemetry to client uploads.
- **Accuracy:** Any preloaded profile adjustments must be regenerated via `python scripts/generate_preloaded_profiles.py`, never hand-edited.

## Submitting Changes
1. Run both Python and Web Studio checks above (`zero failures`).
2. Keep pull requests focused and include updated tests for bug fixes or new exported runtimes.
3. Report bugs or feature ideas through the repository's GitHub issue templates.
