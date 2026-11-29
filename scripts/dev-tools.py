"""Project test runner entrypoint used by ``pdm run test``."""

import argparse
import sys

import pytest


class CourseSelection:
    """Select tests by their course markers."""

    def __init__(self, week: int, day: int) -> None:
        self.week = week
        self.day = day

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        """Keep tests for the requested day, including earlier days in Week 4.

        Args:
            config: Pytest configuration used to report deselected items.
            items: Collected tests, updated in place.
        """
        selected = []
        deselected = []
        days_in_week = set()
        for item in items:
            days = {
                marker.kwargs.get("day")
                for marker in item.iter_markers("course")
                if marker.kwargs.get("week") == self.week
            }
            days_in_week.update(days)
            if self.day in days or (
                self.week == 4 and any(day < self.day for day in days)
            ):
                selected.append(item)
            else:
                deselected.append(item)

        if self.day not in days_in_week:
            raise pytest.UsageError(
                f"No tests marked for Week {self.week} Day {self.day}"
            )
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


def validate_week_day(args: argparse.Namespace) -> bool:
    """
    Validates optional ``--week`` / ``--day`` CLI selectors.

    Args:
        args: Parsed CLI namespace containing ``week`` and ``day`` attributes.

    Returns:
        True if the selector pair is valid, False otherwise.
    """
    week_provided = args.week is not None
    day_provided = args.day is not None
    if week_provided != day_provided:
        print("Please provide both week and day")
        return False
    if week_provided and (args.week <= 0 or args.day <= 0):
        print("Week and day must be positive integers")
        return False
    return True


def test(args: argparse.Namespace, pytest_args: list[str]) -> int:
    """
    Executes pytest over the full ``tests/`` directory or a targeted week/day slice.

    Args:
        args: Parsed CLI namespace with ``week`` and ``day``.
        pytest_args: Additional arguments for pytest.

    Returns:
        Pytest exit code (0 on success).
    """
    if not validate_week_day(args):
        return 1
    plugins = []
    if args.week is not None:
        plugins.append(CourseSelection(args.week, args.day))
    return pytest.main(["-v", "tests", *pytest_args], plugins=plugins)


def main() -> int:
    """
    Parses CLI arguments and dispatches the requested dev-tools subcommand.

    Returns:
        Process exit status code.
    """
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(required=True)
    test_parser = subparsers.add_parser("test")
    test_parser.add_argument("--week", type=int, required=False)
    test_parser.add_argument("--day", type=int, required=False)
    arguments = sys.argv[1:]
    if "--" in arguments:
        separator = arguments.index("--")
        args = parser.parse_args(arguments[:separator])
        pytest_args = arguments[separator + 1 :]
    else:
        # PDM can consume a separator immediately after the script name.
        args, pytest_args = parser.parse_known_args(arguments)
    return test(args, pytest_args)


if __name__ == "__main__":
    raise SystemExit(main())
