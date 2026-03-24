from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd


NS = {
    "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

DEFAULT_FULL_INPUTS = (
    "2026_new_data.xlsx",
    "2026_new.xlsx",
    "final_data_merged_with_mara.csv",
)

HCT_MODE_TO_COLUMN = {
    "baseline": "HCT_0",
    "cbc_locf": "HCT_cbc_locf",
}

HCT_COLUMN_LABELS = {
    "HCT_0": "Baseline HCT",
    "HCT_cbc_locf": "Visit-updated HCT (CBC LOCF)",
}


def analysis_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_input_path(input_path: str | Path | None = None) -> Path:
    base = analysis_root()
    if input_path is not None:
        candidate = Path(input_path)
        if not candidate.is_absolute():
            candidate = base / candidate
        return candidate

    for name in DEFAULT_FULL_INPUTS:
        candidate = base / name
        if candidate.exists():
            return candidate

    raise FileNotFoundError("No default malaria analysis input file was found.")


def make_unique_columns(columns: Sequence[object]) -> list[str]:
    counts: Counter[str] = Counter()
    unique: list[str] = []

    for idx, raw in enumerate(columns):
        label = str(raw).strip() if raw is not None else ""
        if not label:
            label = f"Unnamed_{idx}"
        suffix = counts[label]
        unique.append(label if suffix == 0 else f"{label}__dup{suffix}")
        counts[label] += 1

    return unique


def excel_col_to_index(cell_ref: str) -> int:
    match = re.match(r"([A-Z]+)", cell_ref)
    if not match:
        return 0

    idx = 0
    for char in match.group(1):
        idx = idx * 26 + (ord(char) - ord("A") + 1)
    return idx - 1


def _load_shared_strings(xlsx: ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in xlsx.namelist():
        return []

    root = ET.fromstring(xlsx.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for si in root.findall("a:si", NS):
        strings.append("".join(node.text or "" for node in si.iterfind(".//a:t", NS)))
    return strings


def _extract_cell_value(cell: ET.Element, shared_strings: Sequence[str]) -> str:
    cell_type = cell.attrib.get("t")
    value_node = cell.find("a:v", NS)
    inline_node = cell.find("a:is", NS)

    if cell_type == "s" and value_node is not None and value_node.text is not None:
        return shared_strings[int(value_node.text)]
    if cell_type == "inlineStr" and inline_node is not None:
        return "".join(node.text or "" for node in inline_node.iterfind(".//a:t", NS))
    if value_node is not None and value_node.text is not None:
        return value_node.text
    return ""


def read_xlsx_sheet(path: str | Path, sheet_name: str | None = None) -> pd.DataFrame:
    path = Path(path)

    with ZipFile(path) as xlsx:
        shared_strings = _load_shared_strings(xlsx)
        workbook = ET.fromstring(xlsx.read("xl/workbook.xml"))
        rels = ET.fromstring(xlsx.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}

        chosen_sheet = None
        for sheet in workbook.findall("a:sheets/a:sheet", NS):
            if sheet_name is None or sheet.attrib.get("name") == sheet_name:
                chosen_sheet = sheet
                break

        if chosen_sheet is None:
            available = [sheet.attrib.get("name", "") for sheet in workbook.findall("a:sheets/a:sheet", NS)]
            raise ValueError(f"Sheet '{sheet_name}' not found. Available sheets: {available}")

        rel_id = chosen_sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = rel_map[rel_id]
        sheet_path = target if target.startswith("xl/") else f"xl/{target}"
        sheet_root = ET.fromstring(xlsx.read(sheet_path))

        row_maps: list[dict[int, str]] = []
        max_col = -1
        for row in sheet_root.findall("a:sheetData/a:row", NS):
            current: dict[int, str] = {}
            for cell in row.findall("a:c", NS):
                ref = cell.attrib.get("r", "")
                col_idx = excel_col_to_index(ref) if ref else len(current)
                current[col_idx] = _extract_cell_value(cell, shared_strings)
                if col_idx > max_col:
                    max_col = col_idx
            if current:
                row_maps.append(current)

    if not row_maps:
        return pd.DataFrame()

    matrix = [[row_map.get(i, "") for i in range(max_col + 1)] for row_map in row_maps]
    header = make_unique_columns(matrix[0])
    data = matrix[1:]
    df = pd.DataFrame(data, columns=header)
    df = df.replace(r"^\s*$", np.nan, regex=True)
    return df


def maybe_numeric(series: pd.Series, threshold: float = 0.9) -> pd.Series:
    if series.dtype != object:
        return series

    cleaned = series.replace(r"^\s*$", np.nan, regex=True)
    converted = pd.to_numeric(cleaned, errors="coerce")
    observed = cleaned.notna().sum()
    if observed == 0:
        return converted
    if converted.notna().sum() / observed >= threshold:
        return converted
    return cleaned


def get_coalesced_series(df: pd.DataFrame, candidates: Sequence[str]) -> pd.Series | None:
    present = [col for col in candidates if col in df.columns]
    if not present:
        return None

    merged = df[present[0]].copy()
    for col in present[1:]:
        merged = merged.combine_first(df[col])
    return merged


def load_analysis_frame(input_path: str | Path | None = None, sheet_name: str = "final_data_merged_with_mara") -> pd.DataFrame:
    path = resolve_input_path(input_path)
    if path.suffix.lower() == ".xlsx":
        df = read_xlsx_sheet(path, sheet_name=sheet_name)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    df.columns = make_unique_columns(df.columns)
    for col in df.columns:
        df[col] = maybe_numeric(df[col])

    derived: dict[str, pd.Series] = {}
    coalesce_map = {
        "study_id": ["StudyID", "studyid"],
        "month_index": ["month", "week", "month6"],
        "sex_std": ["sex", "sex__dup1", "gender"],
        "age_baseline_std": ["Age_at_baseline", "Age_at_baseline__dup1"],
        "village_std": ["Village", "village"],
    }
    for new_name, candidates in coalesce_map.items():
        merged = get_coalesced_series(df, candidates)
        if merged is not None:
            derived[new_name] = merged
    if derived:
        df = df.assign(**derived)

    if "study_id" not in df.columns:
        raise ValueError("A study identifier column was not found.")

    df["study_id"] = df["study_id"].astype(str)
    if "month_index" in df.columns:
        df["month_index"] = pd.to_numeric(df["month_index"], errors="coerce")

    if "pPf" in df.columns:
        df["pPf"] = pd.to_numeric(df["pPf"], errors="coerce")
        df = df.assign(
            ppf_positive=(df["pPf"].fillna(0) > 0).astype(int),
            log_ppf=np.log1p(df["pPf"].clip(lower=0)),
        )

    sort_cols = ["study_id"]
    if "month_index" in df.columns:
        sort_cols.append("month_index")
    df = df.sort_values(sort_cols).reset_index(drop=True)
    df["visit_order"] = df.groupby("study_id").cumcount()

    if "month_index" in df.columns:
        theta = 2 * np.pi * df["month_index"].fillna(df["visit_order"]) / 12.0
        df = df.assign(
            season_sin12=np.sin(theta),
            season_cos12=np.cos(theta),
        )

    return df


def add_group_lags(
    df: pd.DataFrame,
    variables: Iterable[str],
    lags: Sequence[int] = (1, 2, 3),
    rolling_windows: Sequence[int] = (3,),
) -> pd.DataFrame:
    out = df.copy()
    time_col = "month_index" if "month_index" in out.columns else "visit_order"
    ordered = out.sort_values(["study_id", time_col]).copy()
    grouped = ordered.groupby("study_id", sort=False)

    for var in variables:
        if var not in ordered.columns:
            continue
        series = pd.to_numeric(ordered[var], errors="coerce")
        ordered[var] = series
        for lag in lags:
            ordered[f"{var}_lag{lag}"] = grouped[var].shift(lag)
        for window in rolling_windows:
            ordered[f"{var}_roll{window}"] = grouped[var].transform(
                lambda s, w=window: s.shift(1).rolling(window=w, min_periods=max(1, w - 1)).mean()
            )

    if "pPf" in ordered.columns:
        ordered["reinfection_event"] = (
            (grouped["ppf_positive"].shift(1) == 0) & (ordered["ppf_positive"] == 1)
        ).astype(int)
        ordered["clearance_event"] = (
            (grouped["ppf_positive"].shift(1) == 1) & (ordered["ppf_positive"] == 0)
        ).astype(int)

    return ordered.reset_index(drop=True)


def add_time_varying_hct(
    df: pd.DataFrame,
    source_col: str = "CBCe_HCT_M",
    baseline_col: str = "HCT_0",
    output_col: str = "HCT_cbc_locf",
) -> pd.DataFrame:
    out = df.copy()
    time_col = "month_index" if "month_index" in out.columns else "visit_order"
    ordered = out.sort_values(["study_id", time_col]).copy()

    observed = pd.to_numeric(ordered[source_col], errors="coerce") if source_col in ordered.columns else pd.Series(np.nan, index=ordered.index)
    seeded = observed.copy()

    if baseline_col in ordered.columns:
        baseline = pd.to_numeric(ordered[baseline_col], errors="coerce")
        first_rows = ordered.groupby("study_id", sort=False).head(1).index
        seeded.loc[first_rows] = seeded.loc[first_rows].combine_first(baseline.loc[first_rows])

    ordered[output_col] = seeded.groupby(ordered["study_id"], sort=False).ffill()
    return ordered.reset_index(drop=True)


def prepare_hct_covariate(df: pd.DataFrame, hct_mode: str = "baseline") -> tuple[pd.DataFrame, str]:
    if hct_mode not in HCT_MODE_TO_COLUMN:
        valid = ", ".join(sorted(HCT_MODE_TO_COLUMN))
        raise ValueError(f"Unsupported hct_mode '{hct_mode}'. Expected one of: {valid}.")

    out = df.copy()
    if hct_mode == "cbc_locf":
        out = add_time_varying_hct(out)

    return out, HCT_MODE_TO_COLUMN[hct_mode]


def select_covariates(
    df: pd.DataFrame,
    candidates: Sequence[str],
    max_missing: float = 0.35,
    min_unique: int = 2,
) -> list[str]:
    chosen: list[str] = []
    for col in candidates:
        if col not in df.columns:
            continue
        missing = df[col].isna().mean()
        uniques = df[col].nunique(dropna=True)
        if missing <= max_missing and uniques >= min_unique:
            chosen.append(col)
    return chosen


def build_feature_table(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str] = (),
    scale_numeric: bool = True,
    add_constant: bool = False,
) -> pd.DataFrame:
    numeric_frame = pd.DataFrame(index=df.index)
    for col in numeric_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        values = values.fillna(values.median())
        if scale_numeric:
            std = values.std(ddof=0)
            if std and not np.isnan(std):
                values = (values - values.mean()) / std
            else:
                values = values - values.mean()
        numeric_frame[col] = values

    categorical_frames: list[pd.DataFrame] = []
    for col in categorical_cols:
        filled = df[col].astype("string").fillna("Missing")
        categorical_frames.append(pd.get_dummies(filled, prefix=col, drop_first=True, dtype=float))

    parts = [numeric_frame, *categorical_frames]
    if parts:
        features = pd.concat(parts, axis=1)
    else:
        features = pd.DataFrame(index=df.index)

    if add_constant:
        features.insert(0, "const", 1.0)
    return features.astype(float)


def linear_slope(time: pd.Series, values: pd.Series) -> float:
    mask = time.notna() & values.notna()
    if mask.sum() < 2:
        return float("nan")
    x = time[mask].to_numpy(dtype=float)
    y = values[mask].to_numpy(dtype=float)
    return float(np.polyfit(x, y, deg=1)[0])


def ensure_output_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def write_json(path: str | Path, payload: dict) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
