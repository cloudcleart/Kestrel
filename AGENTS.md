# AGENTS.md

## Scope

- This file applies to the entire repository.
- Use this as the default test-running policy for coding agents.

## Objective

- Run and verify tests in a way that matches the book workflow (`book/src/*.md`).
- Prefer `pdm` entrypoints defined in `pyproject.toml`.

## Environment Requirements

- macOS on Apple Silicon is expected by the project.
- Install dependencies first:

```bash
pdm install -v
pdm run check-installation
```

- Optional targeted check (current implementation, Week 1):

```bash
pdm run test --week 1 --day 1
```

## Agent Test Workflow

1. Start with the smallest relevant scope. Choose a test module or use `--week` + `--day` for a course chapter.
2. Use pytest filters via `-- -k ...` to isolate failing tasks.
3. Run broader suites only after targeted tests pass.
4. If extension code changed, rebuild extensions before testing.

## Canonical Commands

Run all tests:

```bash
pdm run test
```

Run tests for one code layer:

```bash
pdm run pytest tests/runtime
```

Run a specific chapter/day:

```bash
pdm run test --week <WEEK> --day <DAY>
```

Run with pytest filters:

```bash
pdm run test --week 1 --day 3 -- -k task_2
pdm run test --week 2 --day 3 -- -k task_3
pdm run test --week 2 --day 3 -- -k gpu
```

Tests are organized by code layer under `tests/`. Use `pytest.mark.course(week=..., day=...)` to link a test or module to a course chapter. Week 4 selectors include the earlier days in that week.

## Extension Rebuild Rule

Rebuild before tests if these changed:

- `src/extensions/src/*`

Commands:

```bash
pdm run build-ext
```

## Guardrails

- Use `--` before pytest args (`-k`, `-q`, `--collect-only`, etc.).
- Model-dependent tests (0.5B/1.5B/7B) skip when models are not downloaded locally.
## Python Code Style

- Use Google-style docstrings (`Args:`, `Returns:`, `Raises:` when applicable) in English when writing or documenting Python classes, methods, and functions.

## GitHub CLI

- The `gh` CLI is installed, authenticated, and expected to work in this
  repository.
- If a `gh` command fails because of sandbox or network restrictions, retry it
  with the required authorization. Do not infer that GitHub or `gh` is
  unavailable from a sandboxed failure.
