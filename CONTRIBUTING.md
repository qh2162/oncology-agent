# Contributing

Thanks for your interest. This is a research demo on public data; issues and
small, focused pull requests are welcome.

## Development setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

## Before opening a pull request

```bash
ruff check .          # lint
python -m pytest tests/ -q
./reproduce.sh        # offline check: no secrets, no DICOM download needed
```

- Keep changes scoped; update the README/results documentation when behavior
  or numbers change, and make sure any number quoted in the README matches
  the committed files under `results/`.
- Add or update a test in `tests/` for new core logic. Tests must not need
  network access, an API key, or patient DICOM.
- Never commit patient data, DICOM files, credentials, or absolute local
  paths. The TCIA data layout is described in `data/README.md`.
- Survival outcomes must never be returned to the agent tools; keep the
  outcome-withholding behavior in `oncology_agent/tools.py` intact.

By contributing, you agree that your contributions are licensed under the
MIT License (see `LICENSE`).
