from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from top5_advanced.common import (
    add_group_lags,
    analysis_root,
    ensure_output_dir,
    load_analysis_frame,
    prepare_hct_covariate,
    select_covariates,
    write_json,
)


def default_pathways(hct_covariate: str) -> list[dict[str, str]]:
    hct_label = "hct0_to_gbp_to_ppf" if hct_covariate == "HCT_0" else "hct_visit_to_gbp_to_ppf"
    return [
        {"label": "ndvi_to_gbp_to_ppf", "exposure": "ndvi_mean", "mediator": "gbp"},
        {"label": "ndvi_to_garpa_to_ppf", "exposure": "ndvi_mean", "mediator": "garpa"},
        {"label": hct_label, "exposure": hct_covariate, "mediator": "gbp"},
        {"label": "wt_to_gbp_to_ppf", "exposure": "wt", "mediator": "gbp"},
    ]

BASE_COVARIATES = [
    "ageM",
    "rain_lag1",
    "temp_lag1",
    "nightlight",
    "hos_dis_km",
    "Latitude",
    "Longitude",
    "season_sin12",
    "season_cos12",
]

CATEGORICAL_COVARIATES = ["village_std", "year"]


def _zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    std = values.std(ddof=0)
    if std and not np.isnan(std):
        return (values - values.mean()) / std
    return values - values.mean()


def _prepare_frame(
    df: pd.DataFrame,
    exposure: str,
    mediator: str,
    outcome: str = "log_ppf",
) -> tuple[pd.DataFrame, list[str], list[str]]:
    numeric_covars = select_covariates(df, BASE_COVARIATES, max_missing=0.45)
    numeric_covars = [col for col in numeric_covars if col not in {exposure, mediator, outcome}]
    categorical_covars = [col for col in CATEGORICAL_COVARIATES if col in df.columns]

    required = ["study_id", exposure, mediator, outcome, *numeric_covars, *categorical_covars]
    model_df = df[required].dropna(subset=["study_id", exposure, mediator, outcome]).copy()

    for col in [exposure, mediator, outcome, *numeric_covars]:
        model_df[col] = _zscore(model_df[col])

    model_df = model_df.replace([np.inf, -np.inf], np.nan)
    model_df = model_df.dropna(subset=[exposure, mediator, outcome, *numeric_covars])

    for col in categorical_covars:
        model_df[col] = model_df[col].astype("string").fillna("Missing")

    return model_df, numeric_covars, categorical_covars


def _design_matrix(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> pd.DataFrame:
    parts = [df[numeric_cols].copy()] if numeric_cols else []
    for col in categorical_cols:
        parts.append(pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=float))
    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return sm.add_constant(X, has_constant="add")


def _cluster_bootstrap(model_df: pd.DataFrame, exposure: str, mediator: str, numeric_covars: list[str], categorical_covars: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    study_ids = model_df["study_id"].dropna().unique()
    samples: list[dict[str, float]] = []

    for _ in range(n_boot):
        sampled_ids = rng.choice(study_ids, size=len(study_ids), replace=True)
        chunks = []
        for idx, study_id in enumerate(sampled_ids):
            chunk = model_df.loc[model_df["study_id"] == study_id].copy()
            chunk["study_id"] = f"{study_id}__boot{idx}"
            chunks.append(chunk)
        boot_df = pd.concat(chunks, ignore_index=True)

        Xa = _design_matrix(boot_df, [exposure, *numeric_covars], categorical_covars)
        Ma = boot_df[mediator]
        Xb = _design_matrix(boot_df, [exposure, mediator, *numeric_covars], categorical_covars)
        Y = boot_df["log_ppf"]
        Xt = _design_matrix(boot_df, [exposure, *numeric_covars], categorical_covars)

        try:
            a_coef = sm.OLS(Ma, Xa).fit().params[exposure]
            b_model = sm.OLS(Y, Xb).fit()
            b_coef = b_model.params[mediator]
            direct_coef = b_model.params[exposure]
            total_coef = sm.OLS(Y, Xt).fit().params[exposure]
        except Exception:
            continue

        indirect = a_coef * b_coef
        samples.append(
            {
                "indirect": float(indirect),
                "direct": float(direct_coef),
                "total": float(total_coef),
                "proportion_mediated": float(indirect / total_coef) if total_coef else np.nan,
            }
        )

    return pd.DataFrame(samples)


def run(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    n_boot: int = 200,
    seed: int = 42,
    hct_mode: str = "baseline",
) -> dict:
    df = load_analysis_frame(input_path)
    df, hct_covariate = prepare_hct_covariate(df, hct_mode=hct_mode)
    df = add_group_lags(df, ["rain", "temp"])

    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "05_mediation")
    result_rows: list[dict[str, float | int | str]] = []

    for pathway in default_pathways(hct_covariate):
        exposure = pathway["exposure"]
        mediator = pathway["mediator"]
        if exposure not in df.columns or mediator not in df.columns or "log_ppf" not in df.columns:
            continue

        model_df, numeric_covars, categorical_covars = _prepare_frame(df, exposure, mediator)
        if model_df.empty:
            continue

        Xa = _design_matrix(model_df, [exposure, *numeric_covars], categorical_covars)
        Xb = _design_matrix(model_df, [exposure, mediator, *numeric_covars], categorical_covars)
        Xt = _design_matrix(model_df, [exposure, *numeric_covars], categorical_covars)

        a_fit = sm.OLS(model_df[mediator], Xa).fit(cov_type="cluster", cov_kwds={"groups": model_df["study_id"]})
        b_fit = sm.OLS(model_df["log_ppf"], Xb).fit(cov_type="cluster", cov_kwds={"groups": model_df["study_id"]})
        t_fit = sm.OLS(model_df["log_ppf"], Xt).fit(cov_type="cluster", cov_kwds={"groups": model_df["study_id"]})

        indirect = float(a_fit.params[exposure] * b_fit.params[mediator])
        direct = float(b_fit.params[exposure])
        total = float(t_fit.params[exposure])

        bootstrap = _cluster_bootstrap(model_df, exposure, mediator, numeric_covars, categorical_covars, n_boot=n_boot, seed=seed)
        if bootstrap.empty:
            ci_low = ci_high = prop_med = np.nan
        else:
            ci_low, ci_high = np.percentile(bootstrap["indirect"], [2.5, 97.5])
            prop_med = bootstrap["proportion_mediated"].median()
            bootstrap.to_csv(out_dir / f"{pathway['label']}_bootstrap_draws.csv", index=False)

        result_rows.append(
            {
                "label": pathway["label"],
                "exposure": exposure,
                "mediator": mediator,
                "n_rows": int(len(model_df)),
                "n_study_ids": int(model_df["study_id"].nunique()),
                "a_path": float(a_fit.params[exposure]),
                "b_path": float(b_fit.params[mediator]),
                "direct_effect": direct,
                "indirect_effect": indirect,
                "total_effect": total,
                "indirect_ci_low": float(ci_low) if not np.isnan(ci_low) else np.nan,
                "indirect_ci_high": float(ci_high) if not np.isnan(ci_high) else np.nan,
                "median_prop_mediated": float(prop_med) if not np.isnan(prop_med) else np.nan,
            }
        )

    results = pd.DataFrame(result_rows)
    results.to_csv(out_dir / "mediation_summary.csv", index=False)

    metadata = {
        "analysis": "cluster_bootstrap_mediation",
        "hct_mode": hct_mode,
        "hct_covariate": hct_covariate,
        "evaluated_pathways": int(len(results)),
        "bootstrap_draws": int(n_boot),
    }
    write_json(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mediation analyses for malaria pathways.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument("--output-dir", default=None, help="Directory for model outputs.")
    parser.add_argument("--bootstrap", type=int, default=200, help="Number of cluster bootstrap draws.")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed.")
    parser.add_argument("--hct-mode", default="baseline", choices=["baseline", "cbc_locf"], help="How to represent HCT in the model.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, n_boot=args.bootstrap, seed=args.seed, hct_mode=args.hct_mode)


if __name__ == "__main__":
    main()
