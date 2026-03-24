from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_longitudinal.within_between_gee import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the integrated longitudinal + person-level malaria analysis.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument(
        "--output-dir",
        default=Path("analysis_outputs") / "hybrid_longitudinal_main",
        help="Directory where the hybrid longitudinal outputs will be written.",
    )
    parser.add_argument("--hct-mode", default="cbc_locf", choices=["baseline", "cbc_locf"], help="How to represent HCT over time.")
    parser.add_argument("--spec", default="full", choices=["full", "paper_haz", "paper_plt", "paper_landcover", "paper_core_env"], help="Model specification.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode, spec=args.spec)


if __name__ == "__main__":
    main()
