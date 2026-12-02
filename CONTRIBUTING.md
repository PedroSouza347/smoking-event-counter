# Contributing

This is a personal research project, but issues and pull requests are welcome.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
```

## Workflow

1. Pick an issue and comment that you are working on it.
2. Create a branch: `feat/<issue-number>-short-name` or `fix/<issue-number>-short-name`.
3. Keep commits atomic and use [Conventional Commits](https://www.conventionalcommits.org/):
   `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `ci:`, `chore:`.
4. Run checks locally before pushing:
   ```bash
   ruff check .
   ruff format --check .
   pytest
   ```
5. Open a pull request using the template and link the issue (`Closes #N`).

## Privacy rules

- Never commit video, images, SQLite databases or any file from `data/` or `recordings/`.
- Do not attach screenshots or recordings of people to issues or pull requests.
- New features must keep the default behavior image-free (`privacy_mode: true`).

See [docs/PRIVACY.md](docs/PRIVACY.md) for details.

## Code style

- Python 3.11+, type hints on public functions.
- Formatting and linting with Ruff (configured in `pyproject.toml`).
- Pure functions for feature computation and the state machine, so they can be unit tested without a camera.
