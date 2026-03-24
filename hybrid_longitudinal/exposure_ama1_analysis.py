from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from hybrid_longitudinal.within_between_gee import (
    _fit_gee,
    _result_frame,
    _term_label,
    _term_role,
    decompose_within_between,
)
from top5_advanced.common import (
    HCT_COLUMN_LABELS,
    add_group_lags,
    analysis_root,
    build_feature_table,
    ensure_output_dir,
    load_analysis_frame,
    prepare_hct_covariate,
    select_covariates,
    write_json,
)


TIME_VARYING_SOURCES = [
    "HCT_cbc_locf",
    "gbp_lag1",
    "sea1a_lag1",
    "ch_total_lag1",
    "temp_lag3",
]

BETWEEN_ONLY_BASE = [
    "Age_at_baseline",
    "PLT_0",
    "cdc_haz_baseline",
]

TIME_CONTROL_CANDIDATES = [
    "visit_order",
    "season_sin12",
    "season_cos12",
]

CATEGORICAL_CANDIDATES = [
    "sex_std",
    "village_std",
]

INTERACTION_TERM = "HCT_cbc_locf_between_x_gbp_lag1_between"


def _first_non_missing(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float("nan")
    return float(values.iloc[0])


def _prepare_frame(input_path: str | Path | None = None, hct_mode: str = "cbc_locf") -> tuple[pd.DataFrame, dict[str, dict[str, str]], str]:
    df = load_analysis_frame(input_path)
    df, hct_covariate = prepare_hct_covariate(df, hct_mode=hct_mode)
    df = add_group_lags(df, ["pPf", "gbp", "sea1a", "ch_total", "temp"])

    time_candidates = [hct_covariate, "gbp_lag1", "sea1a_lag1", "ch_total_lag1", "temp_lag3"]
    time_varying_cols = select_covariates(df, time_candidates, max_missing=0.45)
    hybrid_df, mapping = decompose_within_between(df, time_varying_cols)

    baseline_haz = hybrid_df.groupby("study_id", sort=False)["cdc_haz"].transform(_first_non_missing)
    hybrid_df["cdc_haz_baseline"] = pd.to_numeric(baseline_haz, errors="coerce")

    hybrid_df[INTERACTION_TERM] = pd.to_numeric(hybrid_df[mapping[hct_covariate]["between"]], errors="coerce") * pd.to_numeric(
        hybrid_df[mapping["gbp_lag1"]["between"]], errors="coerce"
    )
    return hybrid_df, mapping, hct_covariate


def _fit_gamma_gee(
    y: pd.Series,
    x: pd.DataFrame,
    groups: pd.Series,
    time: pd.Series,
) -> tuple[sm.GEEResults, str]:
    y_values = pd.to_numeric(y, errors="coerce").astype(float)
    x_values = x.astype(float)
    log_y = np.log(np.clip(y_values.to_numpy(), 1e-12, None))
    start_params = np.linalg.lstsq(x_values.to_numpy(), log_y, rcond=None)[0]

    errors: list[str] = []
    specs: list[tuple[str, sm.cov_struct.CovStruct, bool]] = [
        ("Autoregressive", sm.cov_struct.Autoregressive(grid=True), True),
        ("Exchangeable", sm.cov_struct.Exchangeable(), False),
        ("Independence", sm.cov_struct.Independence(), False),
    ]
    for cov_name, cov_struct, use_time in specs:
        try:
            model_kwargs = {
                "groups": groups,
                "family": sm.families.Gamma(link=sm.families.links.Log()),
                "cov_struct": cov_struct,
            }
            if use_time:
                model_kwargs["time"] = time.to_numpy().reshape(-1, 1)
            model = sm.GEE(y_values, x_values, **model_kwargs)
            return model.fit(start_params=start_params, maxiter=200), cov_name
        except Exception as exc:  # pragma: no cover - depends on optimizer behavior
            errors.append(f"{cov_name}: {exc}")
    raise RuntimeError("All Gamma GEE fits failed. " + "; ".join(errors))


def _fit_gamma_glm_cluster(
    y: pd.Series,
    x: pd.DataFrame,
    groups: pd.Series,
) -> tuple[sm.GLMResults, str]:
    y_values = pd.to_numeric(y, errors="coerce").astype(float)
    x_values = x.astype(float)
    log_y = np.log(np.clip(y_values.to_numpy(), 1e-12, None))
    start_params = np.linalg.lstsq(x_values.to_numpy(), log_y, rcond=None)[0]
    model = sm.GLM(
        y_values,
        x_values,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    )
    errors: list[str] = []
    for method_name, fit_kwargs in [
        (
            "GLM cluster-robust (IRLS)",
            {"cov_type": "cluster", "cov_kwds": {"groups": groups}, "maxiter": 200, "start_params": start_params},
        ),
        (
            "GLM cluster-robust (lbfgs)",
            {
                "cov_type": "cluster",
                "cov_kwds": {"groups": groups},
                "maxiter": 200,
                "start_params": start_params,
                "method": "lbfgs",
            },
        ),
    ]:
        try:
            result = model.fit(**fit_kwargs)
            return result, method_name
        except Exception as exc:  # pragma: no cover - depends on optimizer behavior
            errors.append(f"{method_name}: {exc}")
    raise RuntimeError("All Gamma GLM fits failed. " + "; ".join(errors))


def _result_is_finite(result: object) -> bool:
    params = pd.Series(result.params, dtype=float)
    bse = pd.Series(result.bse, dtype=float)
    return bool(np.isfinite(params).all() and np.isfinite(bse).all())


def _fit_outcomes(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    time_col: str,
    out_dir: Path,
    prefix: str,
    include_positive_gamma: bool = False,
) -> dict[str, object]:
    required = ["study_id", time_col, "ppf_positive", "log_ppf", "reinfection_event", *numeric_cols, *categorical_cols]
    if "pPf" in df.columns:
        required.append("pPf")
    model_df = df[required].dropna(subset=["study_id", "ppf_positive", "log_ppf"]).copy()

    features = build_feature_table(model_df, numeric_cols, categorical_cols, scale_numeric=True, add_constant=True)

    binary_result, binary_cov = _fit_gee(
        model_df["ppf_positive"],
        features,
        model_df["study_id"],
        sm.families.Binomial(),
        model_df[time_col],
    )

    positive_df = model_df.loc[model_df["ppf_positive"] == 1].copy()
    positive_features = features.loc[positive_df.index]
    positive_result, positive_cov = _fit_gee(
        positive_df["log_ppf"],
        positive_features,
        positive_df["study_id"],
        sm.families.Gaussian(),
        positive_df[time_col],
    )

    positive_gamma_result = None
    positive_gamma_cov = None
    positive_gamma_scale = None
    gamma_note = None
    if include_positive_gamma and "pPf" in positive_df.columns:
        gamma_df = positive_df.loc[pd.to_numeric(positive_df["pPf"], errors="coerce") > 0].copy()
        gamma_features = positive_features.loc[gamma_df.index]
        gamma_y = pd.to_numeric(gamma_df["pPf"], errors="coerce")
        gamma_scale = float(np.nanpercentile(gamma_y, 95))
        if not np.isfinite(gamma_scale) or gamma_scale <= 0:
            gamma_scale = 1.0
        positive_gamma_scale = gamma_scale
        gamma_y_scaled = gamma_y / gamma_scale
        try:
            positive_gamma_result, positive_gamma_cov = _fit_gamma_gee(
                gamma_y_scaled,
                gamma_features,
                gamma_df["study_id"],
                gamma_df[time_col],
            )
            if not _result_is_finite(positive_gamma_result):
                raise RuntimeError("Gamma GEE converged to non-finite parameter estimates.")
        except Exception as exc:
            gamma_note = str(exc)
            try:
                positive_gamma_result, positive_gamma_cov = _fit_gamma_glm_cluster(
                    gamma_y_scaled,
                    gamma_features,
                    gamma_df["study_id"],
                )
                if not _result_is_finite(positive_gamma_result):
                    raise RuntimeError("Gamma GLM fallback converged to non-finite parameter estimates.")
            except Exception as fallback_exc:
                positive_gamma_result = None
                positive_gamma_cov = "fit_failed"
                gamma_note = f"{gamma_note}; fallback failed: {fallback_exc}"

    prev_positive = model_df.groupby("study_id", sort=False)["ppf_positive"].shift(1)
    risk_df = model_df.loc[prev_positive.eq(0)].copy()
    risk_features = features.loc[risk_df.index]
    reinfection_result, reinfection_cov = _fit_gee(
        risk_df["reinfection_event"],
        risk_features,
        risk_df["study_id"],
        sm.families.Binomial(),
        risk_df[time_col],
    )

    for name, result, effect_type in [
        ("binary", binary_result, "OR"),
        ("positive", positive_result, "Multiplier"),
        ("reinfection", reinfection_result, "OR"),
    ]:
        frame = _result_frame(result, effect_type)
        frame["term_label"] = frame["term"].map(_term_label)
        frame["term_role"] = frame["term"].map(_term_role)
        frame.to_csv(out_dir / f"{prefix}_{name}_coefficients.csv", index=False)
        with (out_dir / f"{prefix}_{name}_summary.txt").open("w", encoding="utf-8") as handle:
            handle.write(str(result.summary()))

    if positive_gamma_result is not None:
        positive_gamma_frame = _result_frame(positive_gamma_result, "Multiplier")
        positive_gamma_frame["term_label"] = positive_gamma_frame["term"].map(_term_label)
        positive_gamma_frame["term_role"] = positive_gamma_frame["term"].map(_term_role)
        positive_gamma_frame.to_csv(out_dir / f"{prefix}_positive_gamma_coefficients.csv", index=False)
        with (out_dir / f"{prefix}_positive_gamma_summary.txt").open("w", encoding="utf-8") as handle:
            handle.write(str(positive_gamma_result.summary()))

    return {
        "binary_rows": int(len(model_df)),
        "positive_rows": int(len(positive_df)),
        "reinfection_risk_rows": int(len(risk_df)),
        "binary_events": int(model_df["ppf_positive"].sum()),
        "reinfection_events": int(risk_df["reinfection_event"].sum()),
        "binary_cov_struct": binary_cov,
        "positive_cov_struct": positive_cov,
        "positive_model": "gaussian_log1p",
        "positive_gamma_rows": int(len(gamma_df)) if include_positive_gamma and "pPf" in positive_df.columns else None,
        "positive_gamma_cov_struct": positive_gamma_cov,
        "positive_gamma_model": "gamma_log_link_raw_ppf" if positive_gamma_result is not None else None,
        "positive_gamma_scale": positive_gamma_scale,
        "positive_gamma_note": gamma_note if include_positive_gamma and "pPf" in positive_df.columns else None,
        "reinfection_cov_struct": reinfection_cov,
    }


def _extract_key_rows(out_dir: Path, prefix: str, outcome_name: str) -> pd.DataFrame:
    path = out_dir / f"{prefix}_{outcome_name}_coefficients.csv"
    df = pd.read_csv(path)
    return df.loc[df["term"].isin(["gbp_lag1_between", "gbp_lag1_within", "AMA1R20_0", INTERACTION_TERM])].copy()


def run(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    hct_mode: str = "cbc_locf",
) -> dict[str, object]:
    df, mapping, hct_covariate = _prepare_frame(input_path=input_path, hct_mode=hct_mode)
    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "hybrid_exposure_ama1_comparison")
    time_col = "month_index" if "month_index" in df.columns else "visit_order"

    within_between_numeric = [
        mapped
        for base in [mapping[hct_covariate], mapping["gbp_lag1"], mapping["sea1a_lag1"], mapping["ch_total_lag1"], mapping["temp_lag3"]]
        for mapped in (base["within"], base["between"])
    ]
    between_only_numeric = select_covariates(df, BETWEEN_ONLY_BASE, max_missing=0.35)
    time_controls = [col for col in TIME_CONTROL_CANDIDATES if col in df.columns]
    categorical_cols = [col for col in CATEGORICAL_CANDIDATES if col in df.columns]

    model_specs = {
        "model_a_no_ama1": {
            "numeric_cols": [*within_between_numeric, *between_only_numeric, INTERACTION_TERM, *time_controls],
            "description": "Exposure/protection model without AMA1 adjustment.",
        },
        "model_b_with_ama1": {
            "numeric_cols": [*within_between_numeric, *between_only_numeric, "AMA1R20_0", INTERACTION_TERM, *time_controls],
            "description": "Exposure/protection model with AMA1 adjustment.",
        },
    }

    metadata: dict[str, object] = {
        "analysis": "hybrid_exposure_ama1_comparison",
        "hct_mode": hct_mode,
        "hct_covariate": hct_covariate,
        "hct_label": HCT_COLUMN_LABELS.get(hct_covariate, hct_covariate),
        "time_varying_sources": TIME_VARYING_SOURCES,
        "between_only_base": between_only_numeric,
        "categorical_covariates": categorical_cols,
        "time_controls": time_controls,
        "models": {},
    }

    comparison_rows: list[dict[str, object]] = []
    for model_name, spec in model_specs.items():
        model_out = _fit_outcomes(
            df=df,
            numeric_cols=spec["numeric_cols"],
            categorical_cols=categorical_cols,
            time_col=time_col,
            out_dir=out_dir,
            prefix=model_name,
        )
        metadata["models"][model_name] = {
            "description": spec["description"],
            "numeric_cols": spec["numeric_cols"],
            **model_out,
        }
        for outcome_name in ["binary", "positive", "reinfection"]:
            key_rows = _extract_key_rows(out_dir, model_name, outcome_name)
            key_rows["model"] = model_name
            key_rows["outcome"] = outcome_name
            comparison_rows.extend(key_rows.to_dict(orient="records"))

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(out_dir / "ama1_comparison_key_terms.csv", index=False)
    write_json(out_dir / "metadata.json", metadata)
    _write_report(out_dir, comparison_df)
    return metadata


def _read_value(comparison_df: pd.DataFrame, model: str, outcome: str, term: str, column: str) -> float | None:
    sub = comparison_df.loc[
        (comparison_df["model"] == model)
        & (comparison_df["outcome"] == outcome)
        & (comparison_df["term"] == term),
        column,
    ]
    if sub.empty:
        return None
    return float(sub.iloc[0])


def _write_report(out_dir: Path, comparison_df: pd.DataFrame) -> None:
    lines = [
        "# AMA1 Adjustment + HCT x GBP Interaction Report",
        "",
        "## 1. 분석 목적",
        "- `Model A`는 AMA1 없이 GBP/SEA-1A/HCT/기후/PLT/baseline HAZ를 포함한 hybrid GEE다.",
        "- `Model B`는 같은 모델에 `AMA1R20_0`를 between-only로 추가한 버전이다.",
        "- 핵심 관심은 `GBP between` 효과가 AMA1 보정 후 얼마나 줄어드는지, 그리고 `HCT x GBP interaction`이 유의한지다.",
        "",
        "## 2. 핵심 비교",
    ]

    for outcome in ["binary", "positive", "reinfection"]:
        effect_a = _read_value(comparison_df, "model_a_no_ama1", outcome, "gbp_lag1_between", "effect")
        effect_b = _read_value(comparison_df, "model_b_with_ama1", outcome, "gbp_lag1_between", "effect")
        p_a = _read_value(comparison_df, "model_a_no_ama1", outcome, "gbp_lag1_between", "p_value")
        p_b = _read_value(comparison_df, "model_b_with_ama1", outcome, "gbp_lag1_between", "p_value")
        ama1_b = _read_value(comparison_df, "model_b_with_ama1", outcome, "AMA1R20_0", "effect")
        ama1_p = _read_value(comparison_df, "model_b_with_ama1", outcome, "AMA1R20_0", "p_value")
        int_b = _read_value(comparison_df, "model_b_with_ama1", outcome, INTERACTION_TERM, "effect")
        int_p = _read_value(comparison_df, "model_b_with_ama1", outcome, INTERACTION_TERM, "p_value")
        lines.extend(
            [
                f"### {outcome}",
                f"- GBP between: Model A `{effect_a:.3f}` (p={p_a:.4f}) -> Model B `{effect_b:.3f}` (p={p_b:.4f})" if effect_a is not None and effect_b is not None else "- GBP between: not available",
                f"- AMA1 effect in Model B: `{ama1_b:.3f}` (p={ama1_p:.4f})" if ama1_b is not None else "- AMA1 effect in Model B: not available",
                f"- HCT x GBP interaction in Model B: `{int_b:.3f}` (p={int_p:.4f})" if int_b is not None else "- HCT x GBP interaction in Model B: not available",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. 파일",
            f"- key terms: [{(out_dir / 'ama1_comparison_key_terms.csv').name}]({out_dir / 'ama1_comparison_key_terms.csv'})",
        ]
    )

    with (out_dir / "ama1_comparison_report_ko.md").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AMA1-adjusted exposure/protection hybrid analyses.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument("--output-dir", default=None, help="Directory for the comparison outputs.")
    parser.add_argument("--hct-mode", default="cbc_locf", choices=["baseline", "cbc_locf"], help="How to represent HCT over time.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode)


if __name__ == "__main__":
    main()
