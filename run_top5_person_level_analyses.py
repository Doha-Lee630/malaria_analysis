from __future__ import annotations

import argparse
from pathlib import Path

from top5_advanced.trajectory_clustering import run as run_trajectory
from top5_person_level.burden_two_part import run as run_burden
from top5_person_level.lagged_climate_spatial import run as run_lagged
from top5_person_level.mediation import run as run_mediation
from top5_person_level.reinfection_count import run as run_reinfection


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the person-level replacement analyses for the top 5 malaria analyses.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument(
        "--output-root",
        default=Path("analysis_outputs") / "top5_person_level_main",
        help="Root directory where person-level analysis outputs will be written.",
    )
    parser.add_argument("--bootstrap", type=int, default=200, help="Bootstrap draws for person-level mediation.")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    runners = [
        ("01_burden_two_part", lambda: run_burden(input_path=args.input, output_dir=output_root / "01_burden_two_part")),
        ("02_lagged_climate_spatial", lambda: run_lagged(input_path=args.input, output_dir=output_root / "02_lagged_climate_spatial")),
        ("03_reinfection_count", lambda: run_reinfection(input_path=args.input, output_dir=output_root / "03_reinfection_count")),
        ("04_trajectory_clustering", lambda: run_trajectory(input_path=args.input, output_dir=output_root / "04_trajectory_clustering", hct_mode="baseline")),
        ("05_mediation", lambda: run_mediation(input_path=args.input, output_dir=output_root / "05_mediation", n_boot=args.bootstrap)),
    ]

    for label, runner in runners:
        print(f"[RUN] {label}")
        runner()
        print(f"[DONE] {label}")


if __name__ == "__main__":
    main()
