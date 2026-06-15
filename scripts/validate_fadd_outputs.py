from __future__ import annotations

import argparse
import math
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

RAW_CSV = DATA_DIR / "FADD_xena_raw.csv"
LONG_CSV = DATA_DIR / "FADD_split_violin_long_table.csv"
SUMMARY_CSV = DATA_DIR / "FADD_split_violin_summary.csv"
COUNTS_CSV = DATA_DIR / "validation_counts.csv"
RECOMPUTED_STATS_CSV = DATA_DIR / "FADD_validation_recomputed_stats.csv"

HTML_OUT = RESULTS_DIR / "FADD_split_violin.html"
PDF_OUT = RESULTS_DIR / "FADD_split_violin.pdf"
PNG_OUT = RESULTS_DIR / "FADD_split_violin.png"

HUB = "https://toil.xenahubs.net"
EXPRESSION_DATASET = "TcgaTargetGtex_rsem_gene_tpm"
GENE_FIELD_CANDIDATES = ["FADD", "ENSG00000168040"]


@dataclass
class ValidationState:
    warnings: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    p_mismatch_cancers: list[str] = field(default_factory=list)
    star_mismatch_cancers: list[str] = field(default_factory=list)
    normal_zero_cancers: list[str] = field(default_factory=list)
    count_mismatch_cancers: list[str] = field(default_factory=list)

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"WARNING: {message}")

    def fail(self, message: str) -> None:
        self.failures.append(message)
        print(f"FAIL: {message}")

    @property
    def status(self) -> str:
        if self.failures:
            return "FAIL"
        if self.warnings:
            return "WARNING"
        return "PASS"


def human_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


def norm_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def find_column(
    columns: list[str],
    candidates: list[str],
    label: str,
    state: ValidationState,
    required: bool = True,
) -> str | None:
    normalized = {norm_name(col): col for col in columns}
    for candidate in candidates:
        key = norm_name(candidate)
        if key in normalized:
            return normalized[key]

    for candidate in candidates:
        key = norm_name(candidate)
        matches = [col for col in columns if key and key in norm_name(col)]
        if matches:
            return matches[0]

    message = f"Could not identify {label} column from candidates: {candidates}"
    if required:
        state.fail(message)
    else:
        state.warn(message)
    return None


def p_to_star(p_value: float | None) -> str:
    if p_value is None or not np.isfinite(p_value):
        return "-"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "-"


def safe_read_csv(path: Path, state: ValidationState) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path)
    except Exception as exc:
        state.fail(f"Failed to read {path}: {exc}")
        return None


def check_file_outputs(state: ValidationState) -> None:
    print("\n== File Existence ==")
    expected_files = [RAW_CSV, LONG_CSV, SUMMARY_CSV, HTML_OUT, PDF_OUT, PNG_OUT]
    for path in expected_files:
        if not path.exists():
            state.fail(f"Missing required file: {path}")
            continue
        size = path.stat().st_size
        print(f"{path}: {human_size(size)}")
        if path.suffix.lower() in {".png", ".pdf"} and size < 10 * 1024:
            state.warn(f"{path.name} is smaller than 10 KB; static plot may be incomplete.")


def validate_long_table(state: ValidationState) -> pd.DataFrame | None:
    print("\n== Long Table Structure ==")
    long_df = safe_read_csv(LONG_CSV, state)
    if long_df is None:
        return None

    required = ["sample", "cancer_type", "group", "expression"]
    missing = [col for col in required if col not in long_df.columns]
    if missing:
        state.fail(f"Long table is missing required columns: {missing}")
        return long_df

    invalid_groups = sorted(set(long_df["group"].dropna().astype(str)) - {"Tumor", "Normal"})
    if invalid_groups:
        state.fail(f"Long table contains invalid group values: {invalid_groups}")

    expression_original = long_df["expression"]
    expression_numeric = pd.to_numeric(expression_original, errors="coerce")
    non_numeric = int(expression_numeric.isna().sum() - expression_original.isna().sum())
    if non_numeric > 0:
        state.fail(f"Expression contains {non_numeric} non-numeric non-NA values.")
    if expression_numeric.notna().sum() == 0:
        state.fail("Expression is entirely NA.")
    else:
        long_df["expression"] = expression_numeric
        expr_min = float(expression_numeric.min())
        expr_max = float(expression_numeric.max())
        print(f"Rows: {len(long_df):,}")
        print(f"Expression range: min={expr_min:.6g}, max={expr_max:.6g}")

        negative_n = int((expression_numeric < 0).sum())
        over_20_n = int((expression_numeric > 20).sum())
        over_25_n = int((expression_numeric > 25).sum())
        print(
            "Expression outliers: "
            f"negative={negative_n:,}, >20={over_20_n:,}, >25={over_25_n:,}"
        )
        many_threshold = max(10, int(0.01 * len(long_df)))
        if negative_n > many_threshold:
            state.warn(f"Many expression values are negative: {negative_n:,}")
        if over_25_n > many_threshold:
            state.warn(f"Many expression values exceed 25: {over_25_n:,}")

    duplicated_rows = int(long_df.duplicated("sample").sum())
    duplicated_samples = int(long_df.loc[long_df.duplicated("sample", keep=False), "sample"].nunique())
    print(f"Duplicated sample rows: {duplicated_rows:,}")
    print(f"Unique duplicated sample IDs: {duplicated_samples:,}")
    if duplicated_rows > max(10, int(0.05 * len(long_df))):
        state.warn(
            "Long table has many repeated sample IDs. This can happen when the same "
            "normal tissue pool is mapped to multiple cancer types; check normal mapping "
            "if that was not intended."
        )

    return long_df


def compare_counts_with_summary(
    long_df: pd.DataFrame | None, state: ValidationState
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    print("\n== Sample Counts ==")
    if long_df is None or not {"cancer_type", "group"}.issubset(long_df.columns):
        state.fail("Cannot compute counts because long table is unavailable or incomplete.")
        return None, None

    counts = (
        long_df.groupby(["cancer_type", "group"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for group in ["Tumor", "Normal"]:
        if group not in counts.columns:
            counts[group] = 0
    counts = counts[["cancer_type", "Tumor", "Normal"]].copy()
    counts = counts.rename(columns={"Tumor": "tumor_n", "Normal": "normal_n"})
    counts["total_n"] = counts["tumor_n"] + counts["normal_n"]

    summary_df = safe_read_csv(SUMMARY_CSV, state)
    if summary_df is None:
        counts.to_csv(COUNTS_CSV, index=False)
        print(f"Saved counts: {COUNTS_CSV}")
        return counts, None

    summary_cancer_col = find_column(
        list(summary_df.columns), ["cancer_type", "cancer", "type"], "summary cancer type", state
    )
    tumor_col = find_column(
        list(summary_df.columns), ["tumor_n", "Tumor", "n_tumor", "T"], "summary tumor count", state
    )
    normal_col = find_column(
        list(summary_df.columns), ["normal_n", "Normal", "n_normal", "N"], "summary normal count", state
    )

    if summary_cancer_col and tumor_col and normal_col:
        summary_counts = summary_df[[summary_cancer_col, tumor_col, normal_col]].copy()
        summary_counts.columns = ["cancer_type", "summary_tumor_n", "summary_normal_n"]
        summary_counts["summary_tumor_n"] = pd.to_numeric(
            summary_counts["summary_tumor_n"], errors="coerce"
        )
        summary_counts["summary_normal_n"] = pd.to_numeric(
            summary_counts["summary_normal_n"], errors="coerce"
        )
        counts = counts.merge(summary_counts, on="cancer_type", how="outer")
        counts[["tumor_n", "normal_n", "summary_tumor_n", "summary_normal_n"]] = counts[
            ["tumor_n", "normal_n", "summary_tumor_n", "summary_normal_n"]
        ].fillna(0)
        counts["tumor_n_match"] = counts["tumor_n"].astype(int) == counts[
            "summary_tumor_n"
        ].astype(int)
        counts["normal_n_match"] = counts["normal_n"].astype(int) == counts[
            "summary_normal_n"
        ].astype(int)
        mismatched = counts.loc[
            ~(counts["tumor_n_match"] & counts["normal_n_match"]), "cancer_type"
        ].astype(str).tolist()
        if mismatched:
            state.count_mismatch_cancers = mismatched
            state.warn(f"Count mismatch with summary for cancer types: {', '.join(mismatched)}")

    counts = counts.sort_values("cancer_type").reset_index(drop=True)
    counts.to_csv(COUNTS_CSV, index=False)
    print(f"Saved counts: {COUNTS_CSV}")

    state.normal_zero_cancers = (
        counts.loc[pd.to_numeric(counts["normal_n"], errors="coerce").fillna(0) == 0, "cancer_type"]
        .astype(str)
        .tolist()
    )
    print(f"Cancer types with normal_n = 0: {state.normal_zero_cancers or 'None'}")
    return counts, summary_df


def find_raw_expression_column(raw_df: pd.DataFrame, state: ValidationState) -> str | None:
    explicit = [
        "FADD_xena_log2_tpm_plus_0.001",
        "FADD_xena_log2_tpm_0001",
        "FADD_xena_log2_tpm",
        "FADD",
    ]
    for col in explicit:
        if col in raw_df.columns:
            return col

    candidates = []
    for col in raw_df.columns:
        key = norm_name(col)
        if "fadd" not in key:
            continue
        if key in {"faddtpm", "faddexpressionlog2tpmplus1"}:
            continue
        if "expression" in key and "xena" not in key:
            continue
        if "xena" in key or "log2" in key:
            candidates.append(col)

    if candidates:
        return candidates[0]

    state.warn("Could not identify raw Xena FADD expression column; skipping conversion check.")
    return None


def check_expression_conversion(long_df: pd.DataFrame | None, state: ValidationState) -> None:
    print("\n== Expression Conversion ==")
    if long_df is None or "sample" not in long_df.columns or "expression" not in long_df.columns:
        state.fail("Cannot check expression conversion because long table is incomplete.")
        return

    raw_df = safe_read_csv(RAW_CSV, state)
    if raw_df is None:
        return
    raw_col = find_raw_expression_column(raw_df, state)
    if raw_col is None:
        return
    if "sample" not in raw_df.columns:
        state.fail("Raw table is missing sample column.")
        return

    raw_value = pd.to_numeric(raw_df[raw_col], errors="coerce")
    tpm = np.power(2.0, raw_value) - 0.001
    tpm = np.where(np.isfinite(tpm), tpm, np.nan)
    tpm = np.where(tpm < 0, 0, tpm)
    raw_recalc = raw_df[["sample"]].copy()
    raw_recalc["recalculated_expression"] = np.log2(tpm + 1)

    merged = long_df[["sample", "expression"]].merge(raw_recalc, on="sample", how="inner")
    if merged.empty:
        state.warn("No overlapping samples between raw table and long table for conversion check.")
        return

    diffs = (
        pd.to_numeric(merged["expression"], errors="coerce")
        - pd.to_numeric(merged["recalculated_expression"], errors="coerce")
    ).abs()
    max_abs_diff = float(diffs.max()) if diffs.notna().any() else math.nan
    print(f"Raw expression column: {raw_col}")
    print(f"Matched rows: {len(merged):,}")
    print(f"max_abs_diff: {max_abs_diff:.12g}")
    if np.isfinite(max_abs_diff) and max_abs_diff > 1e-6:
        state.warn(f"Expression conversion max_abs_diff exceeds 1e-6: {max_abs_diff:.12g}")


def values_close(a: float, b: float) -> bool:
    if not np.isfinite(a) and not np.isfinite(b):
        return True
    if not np.isfinite(a) or not np.isfinite(b):
        return False
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-12)


def normalize_star(value: Any) -> str:
    if pd.isna(value):
        return "-"
    text = str(value).strip()
    return text if text else "-"


def recompute_statistics(
    long_df: pd.DataFrame | None, summary_df: pd.DataFrame | None, state: ValidationState
) -> pd.DataFrame | None:
    print("\n== Recomputed Mann-Whitney Statistics ==")
    if long_df is None or not {"cancer_type", "group", "expression"}.issubset(long_df.columns):
        state.fail("Cannot recompute statistics because long table is unavailable or incomplete.")
        return None

    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        state.fail("scipy is not available; cannot run Mann-Whitney U tests.")
        return None

    rows: list[dict[str, Any]] = []
    for cancer_type in sorted(long_df["cancer_type"].dropna().astype(str).unique()):
        subset = long_df[long_df["cancer_type"].astype(str) == cancer_type]
        tumor = pd.to_numeric(
            subset.loc[subset["group"] == "Tumor", "expression"], errors="coerce"
        ).dropna()
        normal = pd.to_numeric(
            subset.loc[subset["group"] == "Normal", "expression"], errors="coerce"
        ).dropna()
        p_value = math.nan
        if len(tumor) > 0 and len(normal) > 0:
            p_value = float(mannwhitneyu(tumor, normal, alternative="two-sided").pvalue)
        rows.append(
            {
                "cancer_type": cancer_type,
                "tumor_n": int(len(tumor)),
                "normal_n": int(len(normal)),
                "p_value_recomputed": p_value,
                "p_star_recomputed": p_to_star(p_value),
            }
        )

    stats_df = pd.DataFrame(rows)
    if summary_df is not None:
        summary_cancer_col = find_column(
            list(summary_df.columns), ["cancer_type", "cancer", "type"], "summary cancer type", state
        )
        p_col = find_column(
            list(summary_df.columns),
            ["p_value", "pvalue", "p", "mannwhitney_p"],
            "summary p value",
            state,
            required=False,
        )
        star_col = find_column(
            list(summary_df.columns),
            ["p_star", "star", "significance", "sig"],
            "summary significance star",
            state,
            required=False,
        )
        if summary_cancer_col:
            keep_cols = [summary_cancer_col]
            if p_col:
                keep_cols.append(p_col)
            if star_col:
                keep_cols.append(star_col)
            summary_stats = summary_df[keep_cols].copy()
            rename_map = {summary_cancer_col: "cancer_type"}
            if p_col:
                rename_map[p_col] = "p_value_summary"
            if star_col:
                rename_map[star_col] = "p_star_summary"
            summary_stats = summary_stats.rename(columns=rename_map)
            stats_df = stats_df.merge(summary_stats, on="cancer_type", how="left")

            if "p_value_summary" in stats_df.columns:
                stats_df["p_value_summary"] = pd.to_numeric(
                    stats_df["p_value_summary"], errors="coerce"
                )
                stats_df["p_value_close"] = [
                    values_close(a, b)
                    for a, b in zip(
                        stats_df["p_value_recomputed"], stats_df["p_value_summary"]
                    )
                ]
                state.p_mismatch_cancers = stats_df.loc[
                    ~stats_df["p_value_close"], "cancer_type"
                ].astype(str).tolist()
                if state.p_mismatch_cancers:
                    state.warn(
                        "P value mismatch for cancer types: "
                        + ", ".join(state.p_mismatch_cancers)
                    )

            if "p_star_summary" in stats_df.columns:
                stats_df["p_star_summary"] = stats_df["p_star_summary"].map(normalize_star)
                stats_df["p_star_match"] = (
                    stats_df["p_star_recomputed"] == stats_df["p_star_summary"]
                )
                state.star_mismatch_cancers = stats_df.loc[
                    ~stats_df["p_star_match"], "cancer_type"
                ].astype(str).tolist()
                if state.star_mismatch_cancers:
                    state.warn(
                        "P star mismatch for cancer types: "
                        + ", ".join(state.star_mismatch_cancers)
                    )

    stats_df.to_csv(RECOMPUTED_STATS_CSV, index=False)
    print(f"Saved recomputed stats: {RECOMPUTED_STATS_CSV}")
    return stats_df


def add_local_python_packages_to_path() -> None:
    local_packages = ROOT / ".python_packages"
    if local_packages.exists():
        sys.path.insert(0, str(local_packages))


def resolve_xena_field(fields: list[str]) -> str:
    for candidate in GENE_FIELD_CANDIDATES:
        if candidate in fields:
            return candidate
    for candidate in GENE_FIELD_CANDIDATES:
        if candidate.upper().startswith("ENSG"):
            matches = [
                field for field in fields if field == candidate or field.startswith(f"{candidate}.")
            ]
            if matches:
                return matches[0]
    raise RuntimeError(f"Could not find FADD field from candidates {GENE_FIELD_CANDIDATES}")


def online_check(raw_df: pd.DataFrame | None, state: ValidationState) -> None:
    print("\n== Xena Online Check ==")
    if raw_df is None:
        raw_df = safe_read_csv(RAW_CSV, state)
    if raw_df is None:
        return

    raw_col = find_raw_expression_column(raw_df, state)
    if raw_col is None:
        return

    add_local_python_packages_to_path()
    try:
        import xenaPython as xena  # type: ignore
    except ImportError:
        state.warn("xenaPython is not available; skipping --online-check.")
        return

    samples = raw_df["sample"].dropna().astype(str).tolist()
    if len(samples) == 0:
        state.fail("Raw table has no samples for online check.")
        return
    rng = random.Random(42)
    selected = rng.sample(samples, k=min(10, len(samples)))

    try:
        fields = list(xena.dataset_field(HUB, EXPRESSION_DATASET))
        field_name = resolve_xena_field(fields)
        fetched = xena.dataset_fetch(HUB, EXPRESSION_DATASET, selected, [field_name])
    except Exception as exc:
        state.warn(f"Xena online query failed: {exc}")
        return

    queried_values = fetched[0] if fetched else []
    raw_lookup = raw_df.set_index("sample")[raw_col]
    print(f"Queried field: {field_name}")
    print("sample,cached_value,queried_value,difference")
    for sample, queried in zip(selected, queried_values):
        cached_value = pd.to_numeric(pd.Series([raw_lookup.loc[sample]]), errors="coerce").iloc[0]
        queried_value = pd.to_numeric(pd.Series([queried]), errors="coerce").iloc[0]
        diff = abs(float(cached_value) - float(queried_value))
        print(f"{sample},{cached_value:.12g},{queried_value:.12g},{diff:.12g}")
        if np.isfinite(diff) and diff > 1e-6:
            state.warn(f"Online check difference > 1e-6 for {sample}: {diff:.12g}")


def print_final_report(
    state: ValidationState,
    long_df: pd.DataFrame | None,
    counts_df: pd.DataFrame | None,
) -> None:
    print("\n== Final Validation Report ==")
    total_samples = int(len(long_df)) if long_df is not None else 0
    cancer_count = (
        int(long_df["cancer_type"].nunique()) if long_df is not None and "cancer_type" in long_df else 0
    )
    tumor_total = (
        int((long_df["group"] == "Tumor").sum())
        if long_df is not None and "group" in long_df
        else 0
    )
    normal_total = (
        int((long_df["group"] == "Normal").sum())
        if long_df is not None and "group" in long_df
        else 0
    )

    mapping_check_recommended = bool(
        state.normal_zero_cancers or state.count_mismatch_cancers
    )

    print(f"STATUS: {state.status}")
    print(f"Total long-table rows: {total_samples:,}")
    print(f"Cancer types: {cancer_count:,}")
    print(f"Tumor total rows: {tumor_total:,}")
    print(f"Normal total rows: {normal_total:,}")
    print(f"normal_n = 0 cancer types: {state.normal_zero_cancers or 'None'}")
    print(f"p value mismatch cancer types: {state.p_mismatch_cancers or 'None'}")
    print(f"star mismatch cancer types: {state.star_mismatch_cancers or 'None'}")
    print(f"Recommend re-checking normal mapping: {'YES' if mapping_check_recommended else 'NO'}")
    print(f"Warnings: {len(state.warnings)}")
    print(f"Failures: {len(state.failures)}")
    if state.warnings:
        print("\nWarnings detail:")
        for message in state.warnings:
            print(f"- {message}")
    if state.failures:
        print("\nFailures detail:")
        for message in state.failures:
            print(f"- {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate FADD split violin outputs.")
    parser.add_argument(
        "--online-check",
        action="store_true",
        help="Randomly query 10 samples from UCSC Xena and compare against cached raw values.",
    )
    args = parser.parse_args()

    state = ValidationState()
    check_file_outputs(state)
    long_df = validate_long_table(state)
    counts_df, summary_df = compare_counts_with_summary(long_df, state)
    check_expression_conversion(long_df, state)
    recompute_statistics(long_df, summary_df, state)
    raw_df = safe_read_csv(RAW_CSV, state) if args.online_check else None
    if args.online_check:
        online_check(raw_df, state)
    print_final_report(state, long_df, counts_df)

    if state.failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
