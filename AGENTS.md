# Agent guidance for varseek

This file applies to the whole repository. Use `README.md` for user-facing workflows and `CONTRIBUTING.md` for contribution conventions.

## Project map

- `varseek/` contains the Python package. `varseek/main.py` defines the `vk` and `varseek` command-line interfaces; `varseek/__init__.py` exposes the Python API.
- `varseek/mcp_server.py` implements the optional `varseek-mcp` server. Its dependency is in the `mcp` extra in `pyproject.toml`.
- `varseek/utils/` contains shared helpers; `varseek/cpp/` contains C++ helpers built from source when needed.
- `tests/` contains pytest tests. `docs/` contains command documentation. `varseek-examples/` and `manuscript/` are supporting material.

## When changing code

- Keep the Python API and CLI behavior aligned where a feature is exposed through both. Update command documentation and the README when user-facing behavior changes.
- Preserve compatibility with Python 3.9 and later; the CI matrix includes Python 3.9, 3.10, and 3.11.
- Add or update focused tests for behavioral changes. Prefer small fixtures over downloading reference databases or sequencing datasets.
- Follow the existing code style. `CONTRIBUTING.md` specifies Black with `-l 99999` and isort with `--profile black`.
- Do not treat an RNA variant call as somatic without accounting for germline variants and RNA editing; this qualification is part of the MCP server's tool guidance.

## Verification

- Run relevant tests with `pytest tests/<relevant_test_file>.py`; run `pytest` when the change affects shared behavior.
- For Python edits, run the CI syntax and undefined-name check: `flake8 ./varseek --count --select=E9,F63,F7,F82 --show-source --statistics`.
- If a check needs an optional dependency or external tool that is unavailable, report that limitation with the change.
