from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hybrid_longitudinal.exposure_ama1_analysis import _fit_outcomes, _prepare_frame
from top5_advanced.common import HCT_COLUMN_LABELS, analysis_root, ensure_output_dir, write_json


BASE_WITHIN_BETWEEN_ORDER = [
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

KEY_TERMS = [
    "HCT_cbc_locf_within",
    "HCT_cbc_locf_between",
    "gbp_lag1_within",
    "gbp_lag1_between",
    "sea1a_lag1_between",
    "PLT_0",
    "cdc_haz_baseline",
    "AMA1R20_0",
    "HRPIIR27_0",
]

POSITIVE_MODEL_LABELS = {
    "positive": "Gaussian GEE on log1p(pPf) among positive visits",
    "positive_gamma": "Gamma(log-link) positive model on raw pPf",
}


def _recompute_reinfection(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["study_id", "month_index" if "month_index" in df.columns else "visit_order"]).copy()
    prev_positive = out.groupby("study_id", sort=False)["ppf_positive"].shift(1)
    out["reinfection_event"] = ((prev_positive == 0) & (out["ppf_positive"] == 1)).astype(int)
    return out


def _build_numeric_cols(mapping: dict[str, dict[str, str]], exposure_var: str) -> list[str]:
    within_between_numeric = [
        mapped
        for base in [mapping[name] for name in BASE_WITHIN_BETWEEN_ORDER]
        for mapped in (base["within"], base["between"])
    ]
    return [*within_between_numeric, *BETWEEN_ONLY_BASE, exposure_var, *TIME_CONTROL_CANDIDATES]


def _extract_key_rows(out_dir: Path, prefix: str, outcome_name: str) -> pd.DataFrame:
    path = out_dir / f"{prefix}_{outcome_name}_coefficients.csv"
    if not path.exists():
        return pd.DataFrame(columns=["term", "coef", "std_err", "z", "p_value", "effect_type", "effect", "ci_low", "ci_high", "term_label", "term_role"])
    df = pd.read_csv(path)
    out = df.loc[df["term"].isin(KEY_TERMS)].copy()
    out["model"] = prefix
    out["outcome"] = outcome_name
    return out


def _read_value(df: pd.DataFrame, model: str, outcome: str, term: str, column: str) -> float | None:
    sub = df.loc[(df["model"] == model) & (df["outcome"] == outcome) & (df["term"] == term), column]
    if sub.empty:
        return None
    return float(sub.iloc[0])


def _fmt(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.3f}"


def _fmt_p(value: float | None) -> str:
    if value is None:
        return "NA"
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.3f}"


def run(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    hct_mode: str = "cbc_locf",
) -> dict[str, object]:
    df, mapping, hct_covariate = _prepare_frame(input_path=input_path, hct_mode=hct_mode)
    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "hybrid_exposure_sensitivities")
    time_col = "month_index" if "month_index" in df.columns else "visit_order"

    time_controls = [col for col in TIME_CONTROL_CANDIDATES if col in df.columns]
    categorical_cols = [col for col in CATEGORICAL_CANDIDATES if col in df.columns]

    # COVID interruption: raw schedule shows month 23 as last pre-gap visit (e.g. 2020-03-07)
    # and month 29 as the first post-gap visit (e.g. 2020-10-01), with 24-28 absent across all children.
    model_specs = {
        "full_ama1": {
            "frame": df.copy(),
            "exposure_var": "AMA1R20_0",
            "description": "Full sample with baseline AMA1 adjustment.",
        },
        "full_hrpii": {
            "frame": df.copy(),
            "exposure_var": "HRPIIR27_0",
            "description": "Full sample with baseline HRPII adjustment replacing AMA1.",
        },
        "pre_gap_ama1": {
            "frame": _recompute_reinfection(df.loc[df[time_col] <= 23].copy()),
            "exposure_var": "AMA1R20_0",
            "description": "Pre-COVID interruption subset (month_index <= 23; through March 2020) with AMA1 adjustment.",
        },
        "post_gap_ama1": {
            "frame": _recompute_reinfection(df.loc[df[time_col] >= 29].copy()),
            "exposure_var": "AMA1R20_0",
            "description": "Post-COVID interruption subset (month_index >= 29; October 2020 onward) with AMA1 adjustment.",
        },
    }

    metadata: dict[str, object] = {
        "analysis": "exposure_sensitivity_analysis",
        "hct_mode": hct_mode,
        "hct_covariate": hct_covariate,
        "hct_label": HCT_COLUMN_LABELS.get(hct_covariate, hct_covariate),
        "covid_gap_definition": {
            "method": "month_index",
            "pre_gap_max": 23,
            "post_gap_min": 29,
            "missing_month_index_values": [24, 25, 26, 27, 28, 30],
            "note": "Raw Date strings become inconsistent after the interruption, so sensitivity was indexed by month_index.",
        },
        "models": {},
    }

    key_frames: list[pd.DataFrame] = []
    for model_name, spec in model_specs.items():
        frame = spec["frame"].copy()
        numeric_cols = [c for c in _build_numeric_cols(mapping, spec["exposure_var"]) if c in frame.columns]
        model_meta = _fit_outcomes(
            df=frame,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            time_col=time_col,
            out_dir=out_dir,
            prefix=model_name,
            include_positive_gamma=True,
        )
        metadata["models"][model_name] = {
            "description": spec["description"],
            "exposure_var": spec["exposure_var"],
            "numeric_cols": numeric_cols,
            **model_meta,
        }
        for outcome_name in ["binary", "positive", "positive_gamma", "reinfection"]:
            key_frames.append(_extract_key_rows(out_dir, model_name, outcome_name))

    key_df = pd.concat(key_frames, ignore_index=True)
    key_df.to_csv(out_dir / "sensitivity_key_terms.csv", index=False)
    positive_family_df = key_df.loc[key_df["outcome"].isin(["positive", "positive_gamma"])].copy()
    positive_family_df.to_csv(out_dir / "positive_family_key_terms.csv", index=False)
    write_json(out_dir / "metadata.json", metadata)
    _write_report(out_dir, metadata, key_df)
    return metadata


def _write_report(out_dir: Path, metadata: dict[str, object], key_df: pd.DataFrame) -> None:
    lines = [
        "# HRPII Replacement + COVID Gap Sensitivity Report",
        "",
        "## 1. 분석 목적",
        "- `HRPIIR27_0`를 `AMA1R20_0` 대신 넣어도 결론이 유지되는지 확인했다.",
        "- COVID interruption 전후(`month_index <= 23` vs `month_index >= 29`)로 표본을 나눠도 결론이 유지되는지 확인했다.",
        "- positive-density part가 `Gaussian on log1p(pPf)`에 민감한지 보기 위해, 같은 spec에서 `Gamma(log-link) on raw positive pPf`를 추가 적합했다.",
        "",
        "## 2. COVID gap 정의",
        "- 원자료에서 `month_index 24~28`과 `30`이 전 아동에서 비어 있다.",
        "- 예시로 `CA001`은 `month 23 = 2020-03-07`, `month 29 = 2020-10-01`이다.",
        "- raw `Date` 문자열은 interruption 이후 일부 시점에서 연도가 불일치하므로, 이번 sensitivity는 `Date` 텍스트가 아니라 `month_index`를 기준으로 정의했다.",
        "",
        "## 3. 모델별 표본",
    ]
    for model_name, model_meta in metadata["models"].items():
        lines.append(
            f"- `{model_name}`: binary `{model_meta['binary_rows']}` / positive-Gaussian `{model_meta['positive_rows']}` / positive-Gamma `{model_meta.get('positive_gamma_rows', 'NA')}` / reinfection-risk `{model_meta['reinfection_risk_rows']}`, exposure=`{model_meta['exposure_var']}`, gamma_method=`{model_meta.get('positive_gamma_cov_struct', 'NA')}`"
        )
    lines.extend(
        [
            "",
            "## 4. Positive-density family sensitivity",
            "- 기존 positive model은 `log1p(pPf)`를 outcome으로 한 Gaussian GEE였다.",
            "- sensitivity model은 양성 방문(`pPf > 0`)만 대상으로 raw `pPf`에 `Gamma(log link)` positive model을 적합했다.",
            "- 이 데이터에서는 `Gamma GEE`가 일부 spec에서 비정상(`NaN`) 추정치를 내기 쉬워서, 그 경우 `Gamma GLM + cluster-robust SE(StudyID)`로 자동 fallback 하도록 구현했다.",
            "- 두 모델의 계수는 모두 `exp(beta)`로 정리했으므로, 1 SD 증가당 양성 방문 내 parasite density의 상대배수(multiplier)로 읽을 수 있다.",
            "",
        ]
    )

    for model_name, exposure_var in [
        ("full_ama1", "AMA1R20_0"),
        ("full_hrpii", "HRPIIR27_0"),
        ("pre_gap_ama1", "AMA1R20_0"),
        ("post_gap_ama1", "AMA1R20_0"),
    ]:
        lines.append(f"### {model_name}: Gaussian vs Gamma")
        lines.append(f"- gamma method used: `{metadata['models'][model_name].get('positive_gamma_cov_struct', 'NA')}`")
        for term, label in [
            ("HCT_cbc_locf_within", "HCT within"),
            ("HCT_cbc_locf_between", "HCT between"),
            ("gbp_lag1_within", "GBP within"),
            ("gbp_lag1_between", "GBP between"),
            ("PLT_0", "PLT_0"),
            ("cdc_haz_baseline", "Baseline HAZ"),
            (exposure_var, exposure_var),
        ]:
            lines.append(
                f"- {label}: Gaussian `{_fmt(_read_value(key_df, model_name, 'positive', term, 'effect'))}` (p={_fmt_p(_read_value(key_df, model_name, 'positive', term, 'p_value'))}) vs Gamma `{_fmt(_read_value(key_df, model_name, 'positive_gamma', term, 'effect'))}` (p={_fmt_p(_read_value(key_df, model_name, 'positive_gamma', term, 'p_value'))})"
            )
        lines.append("")

    lines.extend(["## 5. 핵심 비교"])

    comparisons = [
        ("HRPII replacement", "full_ama1", "full_hrpii"),
        ("COVID pre vs full", "full_ama1", "pre_gap_ama1"),
        ("COVID post vs full", "full_ama1", "post_gap_ama1"),
    ]
    for title, base_model, alt_model in comparisons:
        lines.extend([f"### {title}"])
        for outcome in ["binary", "positive", "positive_gamma", "reinfection"]:
            exposure_term = "AMA1R20_0" if alt_model != "full_hrpii" else "HRPIIR27_0"
            outcome_label = POSITIVE_MODEL_LABELS.get(outcome, outcome)
            lines.extend(
                [
                    f"- {outcome_label}: GBP within `{_fmt(_read_value(key_df, base_model, outcome, 'gbp_lag1_within', 'effect'))}` -> `{_fmt(_read_value(key_df, alt_model, outcome, 'gbp_lag1_within', 'effect'))}`",
                    f"- {outcome_label}: GBP between `{_fmt(_read_value(key_df, base_model, outcome, 'gbp_lag1_between', 'effect'))}` -> `{_fmt(_read_value(key_df, alt_model, outcome, 'gbp_lag1_between', 'effect'))}`",
                    f"- {outcome_label}: exposure term `{_fmt(_read_value(key_df, alt_model, outcome, exposure_term, 'effect'))}` (p={_fmt_p(_read_value(key_df, alt_model, outcome, exposure_term, 'p_value'))})",
                ]
            )
        lines.append("")

    lines.extend(
        [
            "## 6. 해석 포인트",
            "- binary와 reinfection 모델은 그대로 logistic GEE이므로, 이번 sensitivity의 핵심은 positive-density part가 분포 가정에 얼마나 민감한지 보는 데 있다.",
            "- Gaussian과 Gamma에서 `방향(sign)`과 `대략적 크기`가 유지되면, 현재 hybrid 결론은 right-skew에 대해 비교적 안정적이라고 해석할 수 있다.",
            "- 반대로 Gaussian에서만 강하고 Gamma에서 약해지는 변수는, 양성 방문 내 오른쪽 꼬리의 영향에 더 민감한 신호로 보는 것이 안전하다.",
            "",
            "## 7. 파일",
            f"- report: [{(out_dir / 'exposure_sensitivity_report_ko.md').name}]({out_dir / 'exposure_sensitivity_report_ko.md'})",
            f"- key terms: [{(out_dir / 'sensitivity_key_terms.csv').name}]({out_dir / 'sensitivity_key_terms.csv'})",
            f"- positive-family key terms: [{(out_dir / 'positive_family_key_terms.csv').name}]({out_dir / 'positive_family_key_terms.csv'})",
        ]
    )
    with (out_dir / "exposure_sensitivity_report_ko.md").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HRPII replacement and COVID gap sensitivity analyses.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument("--output-dir", default=None, help="Directory for sensitivity outputs.")
    parser.add_argument("--hct-mode", default="cbc_locf", choices=["baseline", "cbc_locf"], help="How to represent HCT over time.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode)


if __name__ == "__main__":
    main()
