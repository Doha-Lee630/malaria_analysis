from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from top5_person_level.common import analysis_root, build_person_level_frame, ensure_output_dir, save_metadata, select_covariates


DEFAULT_PATHWAYS = [
    {"label": "mean_ndvi_to_mean_gbp_to_mean_ppf", "exposure": "mean_ndvi_mean", "mediator": "mean_gbp"},
    {"label": "mean_ndvi_to_mean_garpa_to_mean_ppf", "exposure": "mean_ndvi_mean", "mediator": "mean_garpa"},
    {"label": "hct0_to_mean_gbp_to_mean_ppf", "exposure": "HCT_0", "mediator": "mean_gbp"},
    {"label": "mean_wt_to_mean_gbp_to_mean_ppf", "exposure": "mean_wt", "mediator": "mean_gbp"},
]

BASE_COVARIATES = ["Age_at_baseline", "nightlight", "hos_dis_km", "Latitude", "Longitude"]
CATEGORICAL_COVARIATES = ["village_std", "sex_std", "risk_area_on_village"]


def _zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    std = values.std(ddof=0)
    if std and not np.isnan(std):
        return (values - values.mean()) / std
    return values - values.mean()


def _prepare_frame(df: pd.DataFrame, exposure: str, mediator: str, outcome: str = "log_mean_pPf") -> tuple[pd.DataFrame, list[str], list[str]]:
    numeric_covars = select_covariates(df, BASE_COVARIATES, max_missing=0.4)
    numeric_covars = [col for col in numeric_covars if col not in {exposure, mediator, outcome}]
    categorical_covars = [col for col in CATEGORICAL_COVARIATES if col in df.columns]

    required = [exposure, mediator, outcome, *numeric_covars, *categorical_covars]
    model_df = df[required].dropna(subset=[exposure, mediator, outcome]).copy()
    for col in [exposure, mediator, outcome, *numeric_covars]:
        model_df[col] = _zscore(model_df[col])
    for col in categorical_covars:
        model_df[col] = model_df[col].astype("string").fillna("Missing")
    model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna()
    return model_df, numeric_covars, categorical_covars


def _design_matrix(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> pd.DataFrame:
    parts = [df[numeric_cols].copy()] if numeric_cols else []
    for col in categorical_cols:
        parts.append(pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=float))
    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return sm.add_constant(X, has_constant="add")


def _bootstrap(model_df: pd.DataFrame, exposure: str, mediator: str, numeric_covars: list[str], categorical_covars: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    samples: list[dict[str, float]] = []

    for _ in range(n_boot):
        boot_df = model_df.sample(n=len(model_df), replace=True, random_state=int(rng.integers(0, 1_000_000_000)))
        Xa = _design_matrix(boot_df, [exposure, *numeric_covars], categorical_covars)
        Xb = _design_matrix(boot_df, [exposure, mediator, *numeric_covars], categorical_covars)
        Xt = _design_matrix(boot_df, [exposure, *numeric_covars], categorical_covars)
        try:
            a_coef = sm.OLS(boot_df[mediator], Xa).fit().params[exposure]
            b_model = sm.OLS(boot_df["log_mean_pPf"], Xb).fit()
            b_coef = b_model.params[mediator]
            direct_coef = b_model.params[exposure]
            total_coef = sm.OLS(boot_df["log_mean_pPf"], Xt).fit().params[exposure]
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


def run(input_path: str | Path | None = None, output_dir: str | Path | None = None, n_boot: int = 200, seed: int = 42) -> dict:
    person = build_person_level_frame(input_path)

    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "05_person_mediation")
    result_rows: list[dict[str, float | int | str]] = []

    for pathway in DEFAULT_PATHWAYS:
        exposure = pathway["exposure"]
        mediator = pathway["mediator"]
        if exposure not in person.columns or mediator not in person.columns:
            continue

        model_df, numeric_covars, categorical_covars = _prepare_frame(person, exposure, mediator)
        if model_df.empty:
            continue

        Xa = _design_matrix(model_df, [exposure, *numeric_covars], categorical_covars)
        Xb = _design_matrix(model_df, [exposure, mediator, *numeric_covars], categorical_covars)
        Xt = _design_matrix(model_df, [exposure, *numeric_covars], categorical_covars)

        a_fit = sm.OLS(model_df[mediator], Xa).fit(cov_type="HC3")
        b_fit = sm.OLS(model_df["log_mean_pPf"], Xb).fit(cov_type="HC3")
        t_fit = sm.OLS(model_df["log_mean_pPf"], Xt).fit(cov_type="HC3")

        indirect = float(a_fit.params[exposure] * b_fit.params[mediator])
        direct = float(b_fit.params[exposure])
        total = float(t_fit.params[exposure])

        boot = _bootstrap(model_df, exposure, mediator, numeric_covars, categorical_covars, n_boot=n_boot, seed=seed)
        if boot.empty:
            ci_low = ci_high = prop_med = np.nan
        else:
            ci_low, ci_high = np.percentile(boot["indirect"], [2.5, 97.5])
            prop_med = boot["proportion_mediated"].median()
            boot.to_csv(out_dir / f"{pathway['label']}_bootstrap_draws.csv", index=False)

        result_rows.append(
            {
                "label": pathway["label"],
                "exposure": exposure,
                "mediator": mediator,
                "n_rows": int(len(model_df)),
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
        "analysis": "person_level_bootstrap_mediation",
        "evaluated_pathways": int(len(results)),
        "bootstrap_draws": int(n_boot),
    }
    save_metadata(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run person-level mediation analyses.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path.")
    parser.add_argument("--output-dir", default=None, help="Directory for model outputs.")
    parser.add_argument("--bootstrap", type=int, default=200, help="Number of bootstrap draws.")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, n_boot=args.bootstrap, seed=args.seed)


if __name__ == "__main__":
    main()
