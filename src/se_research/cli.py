from __future__ import annotations

import argparse
from pathlib import Path

from se_research.data.demo import create_demo_dataset
from se_research.evaluation.run import run_benchmark
from se_research.reporting.summarize import summarize_metrics
from se_research.visualization.spectrogram import save_comparison_spectrogram


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="se-benchmark",
        description="Speech enhancement research benchmark CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("create-demo", help="Create a small synthetic demo dataset")
    demo.add_argument("--out", type=Path, default=Path("data/demo"))
    demo.add_argument("--samples", type=int, default=12)
    demo.add_argument("--duration", type=float, default=2.0)
    demo.add_argument("--sample-rate", type=int, default=16000)
    demo.add_argument("--seed", type=int, default=42)

    run = subparsers.add_parser("run", help="Run enhancement benchmark from a YAML config")
    run.add_argument("--config", type=Path, required=True)

    summary = subparsers.add_parser("summarize", help="Summarize metrics and generate plots")
    summary.add_argument("--metrics", type=Path, required=True)
    summary.add_argument("--out", type=Path, required=True)

    spec = subparsers.add_parser("spectrogram", help="Save a clean/noisy/enhanced spectrogram comparison")
    spec.add_argument("--clean", type=Path, required=True)
    spec.add_argument("--noisy", type=Path, required=True)
    spec.add_argument("--enhanced", type=Path, required=True)
    spec.add_argument("--out", type=Path, required=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "create-demo":
        manifest = create_demo_dataset(
            out_dir=args.out,
            samples=args.samples,
            duration=args.duration,
            sample_rate=args.sample_rate,
            seed=args.seed,
        )
        print(f"Created demo manifest: {manifest}")

    elif args.command == "run":
        metrics_path = run_benchmark(args.config)
        print(f"Benchmark metrics saved to: {metrics_path}")

    elif args.command == "summarize":
        summarize_metrics(args.metrics, args.out)
        print(f"Summary saved under: {args.out}")

    elif args.command == "spectrogram":
        save_comparison_spectrogram(args.clean, args.noisy, args.enhanced, args.out)
        print(f"Spectrogram saved to: {args.out}")


if __name__ == "__main__":
    main()
