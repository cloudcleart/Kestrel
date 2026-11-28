"""Project test runner entrypoint used by ``pdm run test``."""

import argparse
import os
from pathlib import Path

import pytest


def configure_mlx_cpu_compiler() -> None:
    """Use the project compiler wrapper for MLX CPU JIT kernels on macOS."""
    if os.uname().sysname != "Darwin":
        return
    toolchain_dir = Path(__file__).resolve().parent / "toolchain"
    os.environ["PATH"] = f"{toolchain_dir}{os.pathsep}{os.environ['PATH']}"


def validate_week_day(args: argparse.Namespace, required: bool = False) -> bool:
    """
    Validates optional ``--week`` / ``--day`` CLI selectors.

    Args:
        args: Parsed CLI namespace containing ``week`` and ``day`` attributes.
        required: Whether both selectors must be provided.

    Returns:
        True if the selector pair is valid, False otherwise.
    """
    week_provided = args.week is not None
    day_provided = args.day is not None
    if week_provided != day_provided or (required and not week_provided):
        print("Please provide both week and day")
        return False
    if week_provided and (args.week <= 0 or args.day <= 0):
        print("Week and day must be positive integers")
        return False
    return True


def test(args: argparse.Namespace) -> int:
    """
    Executes pytest over the full ``tests/`` directory or a targeted week/day slice.

    Args:
        args: Parsed CLI namespace with ``week``, ``day``, and ``remainders``.

    Returns:
        Pytest exit code (0 on success).
    """
    if not validate_week_day(args):
        return 1
    configure_mlx_cpu_compiler()
    if args.week is not None:
        if args.week == 4:
            targets = [
                f"tests/test_week_{args.week}_day_{day}.py"
                for day in range(1, args.day + 1)
            ]
            return pytest.main(["-v", *targets] + args.remainders)
        return pytest.main(
            ["-v", f"tests/test_week_{args.week}_day_{args.day}.py"] + args.remainders
        )
    return pytest.main(["-v", "tests"] + args.remainders)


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
    test_parser.add_argument("remainders", nargs="*")
    test_parser.set_defaults(test_parser=True)
    args = parser.parse_args()
    if hasattr(args, "test_parser"):
        return test(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
