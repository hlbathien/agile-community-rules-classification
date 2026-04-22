from __future__ import annotations

import argparse
from typing import Any

from .branches.deberta_multilabel import run as run_deberta_multilabel
from .config import SUPPORTED_BRANCHES, PipelineConfig, load_config
from .logging_utils import configure_logging
from .pipeline import run_blend, run_branch, run_pipeline


def _build_config(args: argparse.Namespace) -> PipelineConfig:
    overrides: dict[str, Any] = {}
    if getattr(args, "data_dir", None):
        overrides["data_dir"] = args.data_dir
    if getattr(args, "output_dir", None):
        overrides["output_dir"] = args.output_dir
    return load_config(getattr(args, "config", None), overrides=overrides)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acrc",
        description="Agile community rules classification pipeline",
    )

    parser.add_argument("--config", type=str, default=None, help="Path to JSON config")
    parser.add_argument("--data-dir", type=str, default=None, help="Override data directory")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_all = subparsers.add_parser("run-all", help="Run all configured branches and blend")
    run_all.add_argument(
        "--branches",
        nargs="*",
        default=None,
        help=f"Optional branch subset. Supported: {', '.join(SUPPORTED_BRANCHES)}",
    )
    run_all.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue pipeline if one branch fails",
    )

    run_single = subparsers.add_parser("run-branch", help="Run single branch")
    run_single.add_argument(
        "branch",
        choices=SUPPORTED_BRANCHES,
        help="Branch to run",
    )

    blend = subparsers.add_parser("blend", help="Blend existing branch submissions")
    blend.add_argument(
        "--branches",
        nargs="+",
        choices=SUPPORTED_BRANCHES,
        required=True,
        help="Branch outputs to blend",
    )

    run_multilabel = subparsers.add_parser(
        "run-multilabel",
        help="Train legacy multi-label DeBERTa workflow",
    )
    run_multilabel.add_argument(
        "--csv-name",
        default="train_multilabel.csv",
        help="Training CSV filename inside data directory",
    )
    run_multilabel.add_argument(
        "--model",
        default="microsoft/deberta-large",
        help="Model name or path",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = _build_config(args)
    configure_logging(config.output_dir)

    if args.command == "run-branch":
        run_branch(config, args.branch)
        return 0

    if args.command == "blend":
        run_blend(config, args.branches)
        return 0

    if args.command == "run-all":
        run_pipeline(
            config,
            branches=args.branches,
            continue_on_error=args.continue_on_error,
        )
        return 0

    if args.command == "run-multilabel":
        run_deberta_multilabel(
            config,
            csv_name=args.csv_name,
            model_name_or_path=args.model,
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
