from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_longitudinal.cluster_subgroup_analysis import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trajectory cluster subgroup hybrid analyses.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument(
        "--output-dir",
        default=Path("analysis_outputs") / "hybrid_cluster_subgroups",
        help="Directory where the subgroup outputs will be written.",
    )
    parser.add_argument("--hct-mode", default="cbc_locf", choices=["baseline", "cbc_locf"], help="How to represent HCT over time.")
    parser.add_argument("--cluster-dir", default=None, help="Directory containing trajectory cluster membership/profile files.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode, cluster_dir=args.cluster_dir)


if __name__ == "__main__":
    main()
