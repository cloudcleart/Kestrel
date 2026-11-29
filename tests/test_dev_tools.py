"""Unit tests for the scripts/dev-tools.py test runner CLI."""

import subprocess
import sys
from pathlib import Path

import pytest


DEV_TOOLS = Path(__file__).parents[1] / "scripts" / "dev-tools.py"


def run_test_command(tmp_path: Path, test_source: str) -> subprocess.CompletedProcess:
    """
    Runs ``dev-tools.py test`` against a temporary ``tests/test_sample.py`` file.

    Args:
        tmp_path: Temporary working directory for the test run.
        test_source: Python source written to ``tests/test_sample.py``.

    Returns:
        CompletedProcess capturing return code, stdout, and stderr.
    """
    tests = tmp_path / "tests"
    tests.mkdir(exist_ok=True)
    (tests / "test_sample.py").write_text(test_source, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(DEV_TOOLS), "test", "--", "-q", "-s"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def test_pytest_status_and_output_are_propagated(tmp_path):
    passing = run_test_command(
        tmp_path,
        'def test_pass():\n    print("PASS-MARKER")\n',
    )
    assert passing.returncode == 0
    assert "PASS-MARKER" in passing.stdout
    assert "1 passed" in passing.stdout

    failing = run_test_command(
        tmp_path,
        'def test_fail():\n    print("FAIL-MARKER")\n    assert False\n',
    )
    assert failing.returncode == 1
    assert "FAIL-MARKER" in failing.stdout
    assert "1 failed" in failing.stdout


def test_partial_week_day_selection_fails_closed(tmp_path):
    result = subprocess.run(
        [sys.executable, str(DEV_TOOLS), "test", "--week", "3"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Please provide both week and day" in result.stdout


@pytest.mark.parametrize(
    "selectors",
    [
        ("--week", "0"),
        ("--day", "0"),
        ("--week", "0", "--day", "0"),
        ("--week", "-1", "--day", "1"),
        ("--week", "1", "--day", "-1"),
    ],
)
def test_non_positive_week_day_selection_fails_closed(tmp_path, selectors):
    result = subprocess.run(
        [sys.executable, str(DEV_TOOLS), "test", *selectors],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    if len(selectors) == 2:
        assert "Please provide both week and day" in result.stdout
    else:
        assert "Week and day must be positive integers" in result.stdout


def test_missing_command_fails_closed(tmp_path):
    result = subprocess.run(
        [sys.executable, str(DEV_TOOLS)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "the following arguments are required" in result.stderr


def test_week_4_day_selection_runs_every_day_so_far(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    for day in range(1, 5):
        (tests_dir / f"test_session_case_{day}.py").write_text(
            "import pytest\n"
            f"pytestmark = pytest.mark.course(week=4, day={day})\n"
            f'def test_day_{day}():\n    print("DAY-{day}")\n',
            encoding="utf-8",
        )

    result = subprocess.run(
        [
            sys.executable,
            str(DEV_TOOLS),
            "test",
            "--week",
            "4",
            "--day",
            "3",
            "--",
            "-q",
            "-s",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert all(f"DAY-{day}" in result.stdout for day in range(1, 4))
    assert "DAY-4" not in result.stdout
    assert "3 passed" in result.stdout


def test_course_selection_across_modules_respects_pytest_filters(tmp_path):
    cases = {
        "runtime/test_speculative.py": (7, "proposal"),
        "serving/test_verification.py": (7, "verification"),
        "runtime/test_paged.py": (6, "paged"),
        "runtime/test_other.py": (7, "other"),
    }
    for path, (day, name) in cases.items():
        target = tmp_path / "tests" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            "import pytest\n"
            f"@pytest.mark.course(week=3, day={day})\n"
            f"def test_{name}():\n"
            "    pass\n",
            encoding="utf-8",
        )
    result = subprocess.run(
        [
            sys.executable,
            str(DEV_TOOLS),
            "test",
            "--week",
            "3",
            "--day",
            "7",
            "--",
            "--collect-only",
            "-qq",
            "-k",
            "proposal or verification or paged",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "::test_proposal" in result.stdout
    assert "::test_verification" in result.stdout
    assert "::test_paged" not in result.stdout
    assert "::test_other" not in result.stdout
