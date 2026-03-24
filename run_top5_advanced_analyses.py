from __future__ import annotations

import argparse
from pathlib import Path

from top5_advanced.hurdle_gee import run as run_hurdle
from top5_advanced.lagged_spatiotemporal import run as run_lagged
from top5_advanced.mediation import run as run_mediation
from top5_advanced.recurrent_event import run as run_recurrent
from top5_advanced.trajectory_clustering import run as run_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the top 5 advanced malaria analyses.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument(
        "--output-root",
        default=Path("analysis_outputs") / "top5_bundle",
        help="Root directory where analysis-specific outputs will be written.",
    )
    parser.add_argument("--bootstrap", type=int, default=200, help="Bootstrap draws for mediation.")
    parser.add_argument("--hct-mode", default="baseline", choices=["baseline", "cbc_locf"], help="How to represent HCT in the model.")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    runners = [
        ("01_hurdle_gee", lambda: run_hurdle(input_path=args.input, output_dir=output_root / "01_hurdle_gee", hct_mode=args.hct_mode)),
        ("02_lagged_spatiotemporal", lambda: run_lagged(input_path=args.input, output_dir=output_root / "02_lagged_spatiotemporal", hct_mode=args.hct_mode)),
        ("03_recurrent_event", lambda: run_recurrent(input_path=args.input, output_dir=output_root / "03_recurrent_event", hct_mode=args.hct_mode)),
        ("04_trajectory_clustering", lambda: run_trajectory(input_path=args.input, output_dir=output_root / "04_trajectory_clustering", hct_mode=args.hct_mode)),
        ("05_mediation", lambda: run_mediation(input_path=args.input, output_dir=output_root / "05_mediation", n_boot=args.bootstrap, hct_mode=args.hct_mode)),
    ]

    for label, runner in runners:
        print(f"[RUN] {label}")
        runner()
        print(f"[DONE] {label}")


if __name__ == "__main__":
    main()
