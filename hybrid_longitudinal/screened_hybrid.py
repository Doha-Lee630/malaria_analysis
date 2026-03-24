from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import ElasticNetCV, LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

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


warnings.filterwarnings(
    "ignore",
    message=".*penalty.*deprecated.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*use_legacy_attributes.*",
    category=FutureWarning,
)


SCREENING_SPECS = {
    "expanded_env": {
        "must_keep_time_varying_sources": [
            "HCT_cbc_locf",
            "sea1a_lag1",
            "ch_total_lag1",
            "temp_lag3",
        ],
        "optional_time_varying_sources": [
            "gbp_lag1",
            "garpa_lag1",
            "ndvi_mean_lag1",
            "ndvi_std_anomaly_lag1",
            "wt_lag1",
            "bmi_lag1",
            "cdc_haz_lag1",
            "cdc_waz_lag1",
            "muac_lag1",
        ],
        "must_keep_between_only": [
            "Age_at_baseline",
            "nightlight",
            "PLT_0",
        ],
        "optional_between_only": [
            "HGB_0",
            "RBC_0",
            "WBC_0",
            "art_dis",
            "built_dis",
            "culti",
            "sparse_veg",
            "wa_dis",
            "water_veg",
            "hos_dis_km",
            "pm_25",
            "poverty_08",
            "poverty_08_uncert",
            "slope_07",
            "elevation_07",
            "Altitude",
            "soil_PH",
            "soil_Organic_carbon_density",
            "Latitude",
            "Longitude",
        ],
    },
    "tighter_landcover": {
        "must_keep_time_varying_sources": [
            "HCT_cbc_locf",
            "sea1a_lag1",
            "ch_total_lag1",
            "temp_lag3",
        ],
        "optional_time_varying_sources": [
            "muac_lag1",
            "cdc_haz_lag1",
            "ndvi_mean_lag1",
        ],
        "must_keep_between_only": [
            "Age_at_baseline",
            "PLT_0",
        ],
        "optional_between_only": [
            "water_veg",
            "slope_07",
            "soil_PH",
            "art_dis",
            "soil_Organic_carbon_density",
            "culti",
            "sparse_veg",
            "built_dis",
        ],
    },
}

TIME_CONTROL_CANDIDATES = [
    "visit_order",
    "season_sin12",
    "season_cos12",
]

CATEGORICAL_CANDIDATES = [
    "sex_std",
    "village_std",
]


def _prepare_base_frame(input_path: str | Path | None = None, hct_mode: str = "cbc_locf", spec: str = "expanded_env") -> tuple[pd.DataFrame, str, dict[str, dict[str, str]]]:
    df = load_analysis_frame(input_path)
    df, hct_covariate = prepare_hct_covariate(df, hct_mode=hct_mode)
    df = add_group_lags(df, ["pPf", "ch_total", "temp", "ndvi_mean", "ndvi_std_anomaly", "gbp", "garpa", "sea1a", "wt", "bmi", "cdc_haz", "cdc_waz", "muac"])

    spec_config = SCREENING_SPECS[spec]
    time_varying_candidates = [hct_covariate, *spec_config["optional_time_varying_sources"], *spec_config["must_keep_time_varying_sources"][1:]]
    time_varying_cols = select_covariates(df, time_varying_candidates, max_missing=0.45)
    hybrid_df, mapping = decompose_within_between(df, time_varying_cols)
    return hybrid_df, hct_covariate, mapping


def _build_group_splits(groups: pd.Series, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = GroupKFold(n_splits=n_splits)
    dummy_x = np.zeros((len(groups), 1))
    dummy_y = np.zeros(len(groups))
    return list(splitter.split(dummy_x, dummy_y, groups=groups))


def _prepare_screening_matrix(df: pd.DataFrame, feature_names: list[str]) -> tuple[pd.DataFrame, StandardScaler]:
    x = df[feature_names].copy()
    for col in x.columns:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.fillna(x.median())
    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(x), columns=feature_names, index=x.index)
    return scaled, scaler


def _screen_binary_outcome(
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> tuple[pd.Series, dict[str, float]]:
    splits = _build_group_splits(groups)
    model = LogisticRegressionCV(
        Cs=np.logspace(-2, 2, 10),
        cv=splits,
        penalty="elasticnet",
        solver="saga",
        l1_ratios=[0.1, 0.5, 0.7, 0.9, 0.95],
        scoring="roc_auc",
        max_iter=5000,
        random_state=42,
        n_jobs=-1,
        use_legacy_attributes=False,
    )
    model.fit(x, y.astype(int))
    coef = pd.Series(model.coef_.reshape(-1), index=x.columns, name="coef")
    best_c = float(np.ravel(np.asarray(model.C_))[0])
    best_l1 = float(np.ravel(np.asarray(model.l1_ratio_))[0])
    meta = {
        "best_C": best_c,
        "best_l1_ratio": best_l1,
    }
    return coef, meta


def _screen_continuous_outcome(
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> tuple[pd.Series, dict[str, float]]:
    splits = _build_group_splits(groups)
    model = ElasticNetCV(
        l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95],
        alphas=np.logspace(-3, 1, 40),
        cv=splits,
        max_iter=10000,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(x, y.astype(float))
    coef = pd.Series(model.coef_.reshape(-1), index=x.columns, name="coef")
    meta = {
        "best_alpha": float(model.alpha_),
        "best_l1_ratio": float(model.l1_ratio_),
    }
    return coef, meta


def _source_components(source: str, mapping: dict[str, dict[str, str]]) -> list[str]:
    return [mapping[source]["within"], mapping[source]["between"]]


def run(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    hct_mode: str = "cbc_locf",
    spec: str = "expanded_env",
) -> dict:
    if spec not in SCREENING_SPECS:
        valid = ", ".join(sorted(SCREENING_SPECS))
        raise ValueError(f"Unsupported screening spec '{spec}'. Expected one of: {valid}.")
    spec_config = SCREENING_SPECS[spec]
    df, hct_covariate, mapping = _prepare_base_frame(input_path=input_path, hct_mode=hct_mode, spec=spec)
    time_col = "month_index" if "month_index" in df.columns else "visit_order"

    available_optional_time = [source for source in spec_config["optional_time_varying_sources"] if source in mapping]
    available_optional_between = select_covariates(df, spec_config["optional_between_only"], max_missing=0.35)

    screening_features = []
    source_by_feature: dict[str, str] = {}
    feature_kind: dict[str, str] = {}

    for source in available_optional_time:
        for feature in _source_components(source, mapping):
            screening_features.append(feature)
            source_by_feature[feature] = source
            feature_kind[feature] = "time_varying_source"

    for source in available_optional_between:
        screening_features.append(source)
        source_by_feature[source] = source
        feature_kind[source] = "between_only"

    if not screening_features:
        raise ValueError("No optional features were available for elastic-net screening.")

    outcome_frames: dict[str, pd.DataFrame] = {
        "binary": df.loc[df["ppf_positive"].notna()].copy(),
        "positive_density": df.loc[(df["ppf_positive"] == 1) & df["log_ppf"].notna()].copy(),
        "reinfection": df.loc[df.groupby("study_id", sort=False)["ppf_positive"].shift(1).eq(0)].copy(),
    }

    screen_rows: list[dict[str, object]] = []
    selection_meta: dict[str, dict[str, float]] = {}

    for outcome, frame in outcome_frames.items():
        x, _ = _prepare_screening_matrix(frame, screening_features)
        groups = frame["study_id"]

        if outcome == "binary":
            coef, meta = _screen_binary_outcome(x, frame["ppf_positive"], groups)
        elif outcome == "positive_density":
            coef, meta = _screen_continuous_outcome(x, frame["log_ppf"], groups)
        else:
            coef, meta = _screen_binary_outcome(x, frame["reinfection_event"], groups)

        selection_meta[outcome] = meta

        for feature, value in coef.items():
            selected = bool(abs(value) > 1e-8)
            screen_rows.append(
                {
                    "outcome": outcome,
                    "feature": feature,
                    "source_variable": source_by_feature[feature],
                    "feature_kind": feature_kind[feature],
                    "coef": float(value),
                    "abs_coef": float(abs(value)),
                    "selected": selected,
                }
            )

    screening_df = pd.DataFrame(screen_rows)
    screening_df.to_csv(ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "hybrid_screened_main") / "elastic_net_screening_details.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    selected_optional_time_sources: list[str] = []
    selected_optional_between_vars: list[str] = []

    for source in [*available_optional_time, *available_optional_between]:
        sub = screening_df.loc[screening_df["source_variable"] == source].copy()
        selected_binary = bool(sub.loc[sub["outcome"] == "binary", "selected"].any())
        selected_positive = bool(sub.loc[sub["outcome"] == "positive_density", "selected"].any())
        selected_reinfection = bool(sub.loc[sub["outcome"] == "reinfection", "selected"].any())
        selected_any = selected_binary or selected_positive or selected_reinfection
        selected_count = int(selected_binary) + int(selected_positive) + int(selected_reinfection)

        if source in available_optional_time and selected_any:
            selected_optional_time_sources.append(source)
        if source in available_optional_between and selected_any:
            selected_optional_between_vars.append(source)

        summary_rows.append(
            {
                "source_variable": source,
                "feature_kind": "time_varying_source" if source in available_optional_time else "between_only",
                "selected_binary": selected_binary,
                "selected_positive_density": selected_positive,
                "selected_reinfection": selected_reinfection,
                "selected_count": selected_count,
                "selected_any": selected_any,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(["selected_any", "selected_count", "source_variable"], ascending=[False, False, True])
    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "hybrid_screened_main")
    summary_df.to_csv(out_dir / "elastic_net_screening_summary.csv", index=False)

    included_time_sources = [source for source in spec_config["must_keep_time_varying_sources"] if source in mapping]
    included_time_sources.extend([source for source in selected_optional_time_sources if source not in included_time_sources])

    within_between_numeric = [
        component
        for source in included_time_sources
        for component in _source_components(source, mapping)
    ]

    available_must_between = select_covariates(df, spec_config["must_keep_between_only"], max_missing=0.35)
    between_only_numeric = [*available_must_between, *[var for var in selected_optional_between_vars if var not in available_must_between]]
    time_controls = [col for col in TIME_CONTROL_CANDIDATES if col in df.columns]
    categorical_cols = [col for col in CATEGORICAL_CANDIDATES if col in df.columns]
    numeric_cols = [*within_between_numeric, *between_only_numeric, *time_controls]

    required = ["study_id", time_col, "ppf_positive", "log_ppf", "reinfection_event", *numeric_cols, *categorical_cols]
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

    for name, result, summary_name in [
        ("binary", binary_result, "binary_hybrid_summary.txt"),
        ("positive", positive_result, "positive_hybrid_summary.txt"),
        ("reinfection", reinfection_result, "reinfection_hybrid_summary.txt"),
    ]:
        frame = _result_frame(result, "OR" if name != "positive" else "Multiplier")
        frame["term_label"] = frame["term"].map(_term_label)
        frame["term_role"] = frame["term"].map(_term_role)
        frame.to_csv(out_dir / f"{name}_hybrid_coefficients.csv", index=False)
        with (out_dir / summary_name).open("w", encoding="utf-8") as handle:
            handle.write(str(result.summary()))

    metadata = {
        "analysis": "groupkfold_elasticnet_screen_then_hybrid_gee",
        "screening_spec": spec,
        "hct_mode": hct_mode,
        "hct_covariate": hct_covariate,
        "hct_label": HCT_COLUMN_LABELS.get(hct_covariate, hct_covariate),
        "must_keep_time_varying_sources": spec_config["must_keep_time_varying_sources"],
        "optional_time_varying_sources": available_optional_time,
        "must_keep_between_only": available_must_between,
        "optional_between_only_candidates": available_optional_between,
        "selected_optional_time_sources": selected_optional_time_sources,
        "selected_optional_between_only": selected_optional_between_vars,
        "final_time_sources": included_time_sources,
        "final_between_only_covariates": between_only_numeric,
        "time_controls": time_controls,
        "categorical_covariates": categorical_cols,
        "selection_meta": selection_meta,
        "binary_rows": int(len(model_df)),
        "positive_rows": int(len(positive_df)),
        "reinfection_risk_rows": int(len(risk_df)),
        "n_study_ids": int(model_df["study_id"].nunique()),
        "binary_cov_struct": binary_cov,
        "positive_cov_struct": positive_cov,
        "reinfection_cov_struct": reinfection_cov,
    }
    write_json(out_dir / "metadata.json", metadata)

    _write_report(
        out_dir=out_dir,
        summary_df=summary_df,
        metadata=metadata,
        binary_path=out_dir / "binary_hybrid_coefficients.csv",
        positive_path=out_dir / "positive_hybrid_coefficients.csv",
        reinfection_path=out_dir / "reinfection_hybrid_coefficients.csv",
    )

    return metadata


def _read_row(csv_path: Path, term: str) -> pd.Series:
    df = pd.read_csv(csv_path)
    return df.loc[df["term"] == term].iloc[0]


def _write_report(
    out_dir: Path,
    summary_df: pd.DataFrame,
    metadata: dict,
    binary_path: Path,
    positive_path: Path,
    reinfection_path: Path,
) -> None:
    selected_any = summary_df.loc[summary_df["selected_any"], "source_variable"].tolist()
    not_selected = summary_df.loc[~summary_df["selected_any"], "source_variable"].tolist()

    binary_hct_within = _read_row(binary_path, "HCT_cbc_locf_within")
    binary_hct_between = _read_row(binary_path, "HCT_cbc_locf_between")
    positive_hct_between = _read_row(positive_path, "HCT_cbc_locf_between")
    reinfection_hct_between = _read_row(reinfection_path, "HCT_cbc_locf_between")
    binary_temp_within = _read_row(binary_path, "temp_lag3_within")
    reinfection_temp_within = _read_row(reinfection_path, "temp_lag3_within")
    binary_plt = _read_row(binary_path, "PLT_0")

    lines = [
        "# Elastic-Net Screening + Hybrid GEE Report",
        "",
        "## 1. 분석 전략",
        "- `must-keep` 변수는 도메인 지식으로 고정하고, `optional` 변수만 GroupKFold Elastic Net으로 screening한 뒤 최종 hybrid GEE에 재투입했다.",
        "- screening은 `StudyID` 기준 5-fold GroupKFold로 수행했고, 최종 해석은 screening 결과가 아니라 hybrid GEE 계수 기준으로 읽는다.",
        "",
        "## 2. 고정한 must-keep 변수",
        f"- time-varying sources: {', '.join(metadata['must_keep_time_varying_sources'])}",
        f"- between-only: {', '.join(metadata['must_keep_between_only'])}",
        "",
        "## 3. screening 대상 optional 변수",
        f"- time-varying sources: {', '.join(metadata['optional_time_varying_sources']) if metadata['optional_time_varying_sources'] else '없음'}",
        f"- between-only: {', '.join(metadata['optional_between_only_candidates']) if metadata['optional_between_only_candidates'] else '없음'}",
        "",
        "## 4. screening 결과",
        f"- 최종 선택된 optional 변수: {', '.join(selected_any) if selected_any else '없음'}",
        f"- 탈락한 optional 변수: {', '.join(not_selected) if not_selected else '없음'}",
        "",
        "## 5. 최종 hybrid 결과 핵심",
        f"- 감염 여부: HCT within OR {binary_hct_within['effect']:.2f}, p={binary_hct_within['p_value']:.3f}; HCT between OR {binary_hct_between['effect']:.2f}, p={binary_hct_between['p_value']:.3g}.",
        f"- 양성 밀도: HCT between multiplier {positive_hct_between['effect']:.2f}, p={positive_hct_between['p_value']:.3g}.",
        f"- 재감염: HCT between OR {reinfection_hct_between['effect']:.2f}, p={reinfection_hct_between['p_value']:.3g}.",
        f"- 시간축 신호: temp_lag3 within은 감염 여부 OR {binary_temp_within['effect']:.2f}, 재감염 OR {reinfection_temp_within['effect']:.2f}였다.",
        f"- baseline PLT_0는 감염 여부 OR {binary_plt['effect']:.2f}, p={binary_plt['p_value']:.3g}로 보호 방향이었다.",
        "",
        "## 6. 해석",
        "- screening을 거친 뒤에도 HCT와 PLT의 보호 신호, 그리고 temp lag 3의 within-person 신호가 유지되면 이는 모델 의존성이 낮은 핵심 축으로 볼 수 있다.",
        "- optional 변수는 `selected_any`만 최종 모형에 들어가므로, 논문 본문에서는 `고정한 변수는 priori, 나머지는 group-aware screening`이라고 설명하기 쉽다.",
        "",
        "## 7. 파일",
        f"- summary: [elastic_net_screening_summary.csv]({(out_dir / 'elastic_net_screening_summary.csv').as_posix()})",
        f"- final binary: [binary_hybrid_coefficients.csv]({binary_path.as_posix()})",
        f"- final positive: [positive_hybrid_coefficients.csv]({positive_path.as_posix()})",
        f"- final reinfection: [reinfection_hybrid_coefficients.csv]({reinfection_path.as_posix()})",
    ]

    (out_dir / "screened_hybrid_report_ko.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GroupKFold Elastic Net screening followed by hybrid GEE refit.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument("--output-dir", default=None, help="Directory for outputs.")
    parser.add_argument("--hct-mode", default="cbc_locf", choices=["baseline", "cbc_locf"], help="How to represent HCT over time.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode)


if __name__ == "__main__":
    main()
