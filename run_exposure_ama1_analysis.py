from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_longitudinal.exposure_ama1_analysis import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AMA1-adjusted exposure/protection hybrid analyses.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument(
        "--output-dir",
        default=Path("analysis_outputs") / "hybrid_exposure_ama1_comparison",
        help="Directory where the AMA1 comparison outputs will be written.",
    )
    parser.add_argument("--hct-mode", default="cbc_locf", choices=["baseline", "cbc_locf"], help="How to represent HCT over time.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode)


if __name__ == "__main__":
    main()
