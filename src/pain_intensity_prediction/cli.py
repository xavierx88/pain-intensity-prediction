from __future__ import annotations

import argparse
import json

from pain_intensity_prediction.data import write_manifest_template
from pain_intensity_prediction.pipeline import run_demo, run_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pain-intensity",
        description="Run pain intensity prediction feature extraction and model benchmarks.",
    )
    subparsers = parser.add_subparsers(dest="command")

    demo = subparsers.add_parser("demo", help="Run the public synthetic-data demo.")
    demo.add_argument("--output", default="reports/demo", help="Output directory.")
    demo.add_argument("--n-subjects", type=int, default=18)
    demo.add_argument("--trials-per-level", type=int, default=2)
    demo.add_argument("--duration-seconds", type=float, default=8.0)
    demo.add_argument("--random-state", type=int, default=42)
    demo.add_argument(
        "--native-only",
        action="store_true",
        help="Skip optional scikit-learn benchmark models.",
    )

    manifest = subparsers.add_parser("manifest", help="Run from a local signal manifest.")
    manifest.add_argument("manifest_path")
    manifest.add_argument("--output", default="reports/biovid", help="Output directory.")
    manifest.add_argument("--limit", type=int, default=None, help="Optional row limit for smoke tests.")
    manifest.add_argument("--random-state", type=int, default=42)
    manifest.add_argument(
        "--native-only",
        action="store_true",
        help="Skip optional scikit-learn benchmark models.",
    )

    template = subparsers.add_parser("manifest-template", help="Create an empty manifest CSV.")
    template.add_argument("path")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        args = parser.parse_args(["demo"])

    if args.command == "demo":
        summary = run_demo(
            output_dir=args.output,
            n_subjects=args.n_subjects,
            trials_per_level=args.trials_per_level,
            duration_seconds=args.duration_seconds,
            random_state=args.random_state,
            include_optional_models=not args.native_only,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "manifest":
        summary = run_manifest(
            manifest_path=args.manifest_path,
            output_dir=args.output,
            limit=args.limit,
            random_state=args.random_state,
            include_optional_models=not args.native_only,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "manifest-template":
        path = write_manifest_template(args.path)
        print(path)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
