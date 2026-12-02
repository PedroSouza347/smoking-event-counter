# Contributing

This is a personal research project, but issues and pull requests are welcome.

## Development setup

Requires Python 3.11 or 3.12. CI tests both versions on Linux and Windows.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pre-commit install
```

Activate the virtual environment **before** `pip install`. Otherwise the packages go into the system Python and the `.venv` stays empty.

On Windows, if `Activate.ps1` is blocked by the execution policy, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

`pre-commit install` runs Ruff (lint and format) and basic file checks on every commit. The Ruff version is pinned in both `pyproject.toml` and `.pre-commit-config.yaml`; update them together.

## Workflow

1. Pick an issue and comment that you are working on it.
2. Create a branch: `feat/<issue-number>-short-name`, `fix/...`, `docs/...` or `chore/...`.
3. Keep commits atomic and use [Conventional Commits](https://www.conventionalcommits.org/):
   `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `ci:`, `chore:`.
4. Run checks locally before pushing:
   ```bash
   pre-commit run --all-files
   pytest
   ```
5. Open a pull request using the template and link the issue (`Closes #N`).
6. `main` is protected: a pull request can be merged only after the CI checks (lint, and tests on Linux and Windows with Python 3.11 and 3.12) pass.

## Privacy rules

- Never commit video, images, SQLite databases or any file from `data/` or `recordings/`.
- Do not attach screenshots or recordings of people to issues or pull requests.
- New features must keep the default behavior image-free (`privacy_mode: true`).

See [docs/PRIVACY.md](docs/PRIVACY.md) for details.

## Code style

- Python 3.11+, type hints on public functions.
- Formatting and linting with Ruff (configured in `pyproject.toml`).
- Pure functions for feature computation and the state machine, so they can be unit tested without a camera.
