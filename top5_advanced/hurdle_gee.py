from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from top5_advanced.common import (
    add_group_lags,
    analysis_root,
    build_feature_table,
    ensure_output_dir,
    load_analysis_frame,
    prepare_hct_covariate,
    select_covariates,
    write_json,
)


BASE_NUMERIC_CANDIDATES = [
    "ageM",
    "pPf_lag1",
    "pPf_roll3",
    "rain_lag1",
    "temp_lag1",
    "ndvi_mean_lag1",
    "nightlight",
    "hos_dis_km",
    "gbp",
    "garpa",
    "sea1a",
    "wt",
    "ht",
    "Latitude",
    "Longitude",
    "season_sin12",
    "season_cos12",
]

CATEGORICAL_CANDIDATES = ["village_std", "risk_area_on_village", "year"]


def numeric_candidates(hct_covariate: str) -> list[str]:
    return [*BASE_NUMERIC_CANDIDATES, hct_covariate]


def _result_frame(result: sm.GEEResults, exponentiate: bool = False) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "term": result.params.index,
            "coef": result.params.values,
            "std_err": result.bse.values,
            "z": result.tvalues,
            "p_value": result.pvalues,
        }
    )
    if exponentiate:
        frame["exp_coef"] = np.exp(frame["coef"])
    return frame


def run(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    hct_mode: str = "baseline",
) -> dict:
    df = load_analysis_frame(input_path)
    df, hct_covariate = prepare_hct_covariate(df, hct_mode=hct_mode)
    df = add_group_lags(df, ["pPf", "rain", "temp", "ndvi_mean"])

    numeric_cols = select_covariates(df, numeric_candidates(hct_covariate), max_missing=0.4)
    categorical_cols = [col for col in CATEGORICAL_CANDIDATES if col in df.columns]

    required = ["study_id", "ppf_positive", "log_ppf", *numeric_cols, *categorical_cols]
    model_df = df[required].copy()
    model_df = model_df.dropna(subset=["study_id", "ppf_positive", "log_ppf"])

    features = build_feature_table(model_df, numeric_cols, categorical_cols, scale_numeric=True, add_constant=True)

    bin_model = sm.GEE(
        model_df["ppf_positive"].astype(float),
        features,
        groups=model_df["study_id"],
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    bin_result = bin_model.fit()

    positive_df = model_df.loc[model_df["ppf_positive"] == 1].copy()
    positive_features = features.loc[positive_df.index]

    pos_model = sm.GEE(
        positive_df["log_ppf"].astype(float),
        positive_features,
        groups=positive_df["study_id"],
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    pos_result = pos_model.fit()

    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "01_hurdle_gee")
    _result_frame(bin_result, exponentiate=True).to_csv(out_dir / "binary_part_coefficients.csv", index=False)
    _result_frame(pos_result, exponentiate=False).to_csv(out_dir / "positive_part_coefficients.csv", index=False)

    with (out_dir / "binary_part_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(str(bin_result.summary()))
    with (out_dir / "positive_part_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(str(pos_result.summary()))

    metadata = {
        "analysis": "two_part_hurdle_gee",
        "hct_mode": hct_mode,
        "hct_covariate": hct_covariate,
        "input_rows": int(len(model_df)),
        "positive_rows": int(len(positive_df)),
        "n_study_ids": int(model_df["study_id"].nunique()),
        "numeric_covariates": numeric_cols,
        "categorical_covariates": categorical_cols,
    }
    write_json(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the hurdle-style repeated-measures malaria model.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument("--output-dir", default=None, help="Directory for model outputs.")
    parser.add_argument("--hct-mode", default="baseline", choices=["baseline", "cbc_locf"], help="How to represent HCT in the model.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode)


if __name__ == "__main__":
    main()
