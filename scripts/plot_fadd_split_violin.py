from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable
from urllib import request

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import mannwhitneyu


HUB = "https://toil.xenahubs.net"
EXPRESSION_DATASET = "TcgaTargetGtex_rsem_gene_tpm"
PHENOTYPE_DATASET = "TcgaTargetGTEX_phenotype.txt"
CATEGORY_DATASET = "TCGA_GTEX_category.txt"
GENE = "FADD"
GENE_FIELD_CANDIDATES = {
    "FADD": ["FADD", "ENSG00000168040"],
}

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RAW_CSV = DATA_DIR / "FADD_xena_raw.csv"
LONG_CSV = DATA_DIR / "FADD_split_violin_long_table.csv"
SUMMARY_CSV = DATA_DIR / "FADD_split_violin_summary.csv"
HTML_OUT = RESULTS_DIR / "FADD_split_violin.html"
PDF_OUT = RESULTS_DIR / "FADD_split_violin.pdf"
PNG_OUT = RESULTS_DIR / "FADD_split_violin.png"
SVG_OUT = RESULTS_DIR / "FADD_split_violin.svg"
AI_SVG_OUT = RESULTS_DIR / "FADD_split_violin_ai_editable.svg"


# Edit this dictionary if you want a different GEPIA-style tumor-to-normal pairing.
cancer_to_normal_site = {
    "GBM": "Brain",
    "LGG": "Brain",
    "LUAD": "Lung",
    "LUSC": "Lung",
    "BRCA": "Breast",
    "LIHC": "Liver",
    "STAD": "Stomach",
    "COAD": "Colon",
    "READ": "Colon",
    "KIRC": "Kidney",
    "KIRP": "Kidney",
    "KICH": "Kidney",
    "PRAD": "Prostate",
    "THCA": "Thyroid",
    "PAAD": "Pancreas",
    "SKCM": "Skin",
    "BLCA": "Bladder",
    "UCEC": "Uterus",
    "UCS": "Uterus",
    "OV": "Ovary",
    "TGCT": "Testis",
    "ESCA": "Esophagus",
    "ACC": "Adrenal Gland",
    "PCPG": "Adrenal Gland",
    "CESC": "Cervix Uteri",
    "CHOL": "Liver",
    "HNSC": "Salivary Gland",
    "LAML": "Whole Blood",
    "DLBC": "Whole Blood",
    "THYM": "Thymus",
    "SARC": "Muscle",
    "UVM": "Eye",
}

tcga_category_to_code = {
    "TCGA Acute Myeloid Leukemia": "LAML",
    "TCGA Adrenocortical Cancer": "ACC",
    "TCGA Bladder Urothelial Carcinoma": "BLCA",
    "TCGA Brain Lower Grade Glioma": "LGG",
    "TCGA Breast Invasive Carcinoma": "BRCA",
    "TCGA Cervical & Endocervical Cancer": "CESC",
    "TCGA Cholangiocarcinoma": "CHOL",
    "TCGA Colon Adenocarcinoma": "COAD",
    "TCGA Diffuse Large B-Cell Lymphoma": "DLBC",
    "TCGA Esophageal Carcinoma": "ESCA",
    "TCGA Glioblastoma Multiforme": "GBM",
    "TCGA Head & Neck Squamous Cell Carcinoma": "HNSC",
    "TCGA Kidney Chromophobe": "KICH",
    "TCGA Kidney Clear Cell Carcinoma": "KIRC",
    "TCGA Kidney Papillary Cell Carcinoma": "KIRP",
    "TCGA Liver Hepatocellular Carcinoma": "LIHC",
    "TCGA Lung Adenocarcinoma": "LUAD",
    "TCGA Lung Squamous Cell Carcinoma": "LUSC",
    "TCGA Mesothelioma": "MESO",
    "TCGA Ovarian Serous Cystadenocarcinoma": "OV",
    "TCGA Pancreatic Adenocarcinoma": "PAAD",
    "TCGA Pheochromocytoma & Paraganglioma": "PCPG",
    "TCGA Prostate Adenocarcinoma": "PRAD",
    "TCGA Rectum Adenocarcinoma": "READ",
    "TCGA Sarcoma": "SARC",
    "TCGA Skin Cutaneous Melanoma": "SKCM",
    "TCGA Stomach Adenocarcinoma": "STAD",
    "TCGA Testicular Germ Cell Tumor": "TGCT",
    "TCGA Thyroid Carcinoma": "THCA",
    "TCGA Thymoma": "THYM",
    "TCGA Uterine Carcinosarcoma": "UCS",
    "TCGA Uterine Corpus Endometrioid Carcinoma": "UCEC",
    "TCGA Uveal Melanoma": "UVM",
}

normal_site_aliases = {
    "Whole Blood": ["Whole Blood", "Blood"],
}


class XenaClient:
    """Small wrapper around xenaPython, with a direct Xena JSON fallback."""

    def __init__(self, hub: str) -> None:
        self.hub = hub.rstrip("/")
        try:
            import xenaPython as xena  # type: ignore
        except ImportError:
            xena = None
        self.xena = xena

    def dataset_samples(self, dataset: str) -> list[str]:
        if self.xena is not None:
            return list(self.xena.dataset_samples(self.hub, dataset, None))

        query = """
(let [dataset %s
      limit %s]
  (query {:select [[:sampleID :samples]]
          :from [:dataset]
          :where [:= :name dataset]
          :limit limit}))
"""
        return list(self._post_query(query, [dataset, None]))

    def dataset_fields(self, dataset: str) -> list[str]:
        if self.xena is not None:
            return list(self.xena.dataset_field(self.hub, dataset))

        query = """
(let [dataset %s]
  (query {:select [:name]
          :from [:field]
          :where [:= :dataset_id
                  ["select" "id" "from" "dataset" "where" [:= :name dataset]]]}))
"""
        rows = self._post_query(query, [dataset])
        return [row[0] if isinstance(row, list) else row for row in rows]

    def dataset_fetch(
        self, dataset: str, samples: list[str], fields: list[str]
    ) -> list[list[Any]]:
        if self.xena is not None:
            return self.xena.dataset_fetch(self.hub, dataset, samples, fields)

        query = """
(let [dataset %s
      samples %s
      fields %s]
  (fetch [{:table dataset
           :columns fields
           :samples samples}]))
"""
        return self._post_query(query, [dataset, samples, fields])

    def field_codes(self, dataset: str, fields: list[str]) -> list[dict[str, Any]]:
        if self.xena is not None:
            return self.xena.field_codes(self.hub, dataset, fields)

        query = """
(let [dataset %s
      fields %s]
  (query {:select [:name :code]
          :from [:field]
          :where [:and [:= :dataset_id
                        ["select" "id" "from" "dataset" "where" [:= :name dataset]]]
                       [:in :name fields]]}))
"""
        rows = self._post_query(query, [dataset, fields])
        return [{"name": row[0], "code": row[1]} for row in rows]

    def _post_query(self, query: str, params: list[Any]) -> Any:
        body = self._format_query(query, params).encode("utf-8")
        req = request.Request(
            f"{self.hub}/data/",
            data=body,
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with request.urlopen(req, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _format_query(query: str, params: list[Any]) -> str:
        parts = [XenaClient._format_value(param) for param in params]
        return query % tuple(parts)

    @staticmethod
    def _format_value(value: Any) -> str:
        if value is None:
            return "nil"
        if isinstance(value, str):
            return json.dumps(value)
        if isinstance(value, Iterable):
            return "[" + " ".join(XenaClient._format_value(item) for item in value) + "]"
        return str(value)


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_token(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def normalize_site(value: Any) -> str:
    return normalize_token(value)


def site_keys(site: str) -> set[str]:
    aliases = normal_site_aliases.get(site, [])
    return {normalize_site(item) for item in [site, *aliases]}


def resolve_field(fields: list[str], candidates: list[str], label: str) -> str:
    normalized = {normalize_token(field): field for field in fields}
    for candidate in candidates:
        key = normalize_token(candidate)
        if key in normalized:
            return normalized[key]

    for candidate in candidates:
        if candidate.upper().startswith("ENSG"):
            matches = [
                field
                for field in fields
                if field == candidate or field.startswith(f"{candidate}.")
            ]
            if matches:
                return matches[0]

    for candidate in candidates:
        key = normalize_token(candidate)
        matches = [field for field in fields if key and key in normalize_token(field)]
        if matches:
            return matches[0]

    preview = ", ".join(fields[:20])
    raise RuntimeError(
        f"Could not find {label} field. Tried {candidates}. "
        f"First available fields: {preview}"
    )


def decode_values(values: list[Any], code: Any) -> list[Any]:
    if not code:
        return values

    if isinstance(code, str):
        labels = code.split("\t")
    elif isinstance(code, list):
        labels = [str(item) for item in code]
    else:
        return values

    decoded: list[Any] = []
    for value in values:
        if value is None:
            decoded.append(np.nan)
            continue
        if isinstance(value, str) and value.lower() == "nan":
            decoded.append(np.nan)
            continue
        try:
            idx = int(float(value))
        except (TypeError, ValueError):
            decoded.append(value)
            continue
        decoded.append(labels[idx] if 0 <= idx < len(labels) else value)
    return decoded


def codes_by_field(client: XenaClient, dataset: str, fields: list[str]) -> dict[str, Any]:
    codes: dict[str, Any] = {}
    for item in client.field_codes(dataset, fields):
        name = item.get("name")
        if name in fields:
            codes[name] = item.get("code")
    return codes


def values_frame(
    client: XenaClient, dataset: str, samples: list[str], fields: list[str]
) -> pd.DataFrame:
    fetched = client.dataset_fetch(dataset, samples, fields)
    codes = codes_by_field(client, dataset, fields)
    data = {"sample": samples}

    if len(fetched) != len(fields):
        raise RuntimeError(
            f"Unexpected Xena response for {dataset}: expected {len(fields)} "
            f"field arrays, got {len(fetched)}."
        )

    for field, values in zip(fields, fetched):
        data[field] = decode_values(values, codes.get(field))

    return pd.DataFrame(data)


def fetch_xena_data(force_fetch: bool = False) -> pd.DataFrame:
    if RAW_CSV.exists() and not force_fetch:
        print(f"Using cached raw data: {RAW_CSV}")
        return pd.read_csv(RAW_CSV)

    print("Fetching sample IDs and fields from UCSC Xena...")
    client = XenaClient(HUB)
    samples = client.dataset_samples(EXPRESSION_DATASET)
    expression_fields = client.dataset_fields(EXPRESSION_DATASET)
    phenotype_fields = client.dataset_fields(PHENOTYPE_DATASET)
    category_fields = client.dataset_fields(CATEGORY_DATASET)

    gene_field = resolve_field(
        expression_fields,
        GENE_FIELD_CANDIDATES.get(GENE, [GENE]),
        "FADD expression",
    )
    study_field = resolve_field(phenotype_fields, ["study", "_study"], "study")
    sample_type_field = resolve_field(
        phenotype_fields,
        ["sample_type", "_sample_type", "sample type"],
        "sample_type",
    )
    primary_site_field = resolve_field(
        phenotype_fields,
        ["primary_site", "_primary_site", "primary site"],
        "primary_site",
    )
    category_field = resolve_field(
        category_fields,
        ["TCGA_GTEX_main_category", "main_category", "category"],
        "TCGA_GTEX_main_category",
    )

    print(f"Fetching {GENE} expression for {len(samples):,} samples...")
    expression_df = values_frame(client, EXPRESSION_DATASET, samples, [gene_field])
    phenotype_df = values_frame(
        client,
        PHENOTYPE_DATASET,
        samples,
        [study_field, sample_type_field, primary_site_field],
    )
    category_df = values_frame(client, CATEGORY_DATASET, samples, [category_field])

    raw_df = (
        expression_df.merge(phenotype_df, on="sample", how="left")
        .merge(category_df, on="sample", how="left")
        .rename(
            columns={
                gene_field: "FADD_xena_log2_tpm_plus_0.001",
                study_field: "study",
                sample_type_field: "sample_type",
                primary_site_field: "primary_site",
                category_field: "TCGA_GTEX_main_category",
            }
        )
    )

    raw_values = pd.to_numeric(raw_df["FADD_xena_log2_tpm_plus_0.001"], errors="coerce")
    tpm = np.power(2.0, raw_values) - 0.001
    tpm = np.where(np.isfinite(tpm), tpm, np.nan)
    tpm = np.where(tpm < 0, 0, tpm)
    raw_df["FADD_tpm"] = tpm
    raw_df["FADD_expression_log2_tpm_plus_1"] = np.log2(tpm + 1)

    raw_df.to_csv(RAW_CSV, index=False)
    print(f"Saved raw cache: {RAW_CSV}")
    return raw_df


def normalize_study(row: pd.Series) -> str:
    value = str(row.get("study", "")).upper()
    sample = str(row.get("sample", "")).upper()
    if "GTEX" in value or sample.startswith("GTEX-"):
        return "GTEX"
    if "TCGA" in value or sample.startswith("TCGA-"):
        return "TCGA"
    if "TARGET" in value or sample.startswith("TARGET-"):
        return "TARGET"
    return value if value and value != "NAN" else "UNKNOWN"


def tcga_barcode_group(sample: Any) -> str | None:
    parts = str(sample).split("-")
    if len(parts) < 4:
        return None
    try:
        code = int(parts[3][:2])
    except ValueError:
        return None
    if 1 <= code <= 9:
        return "Tumor"
    if 10 <= code <= 19:
        return "Normal"
    return None


def infer_group(row: pd.Series) -> str | None:
    study = row.get("study_norm", "")
    sample_type = str(row.get("sample_type", "")).lower()

    if study == "GTEX":
        return "Normal"
    if "normal" in sample_type or "control" in sample_type:
        return "Normal"
    if "tumor" in sample_type or "metastatic" in sample_type or "cancer" in sample_type:
        return "Tumor"

    barcode_group = tcga_barcode_group(row.get("sample"))
    if barcode_group is not None:
        return barcode_group
    return None


def infer_cancer_type(value: Any) -> str | None:
    text = str(value).upper()
    if text in {"", "NAN", "NONE"}:
        return None

    text_key = normalize_token(text)
    for category_name, code in tcga_category_to_code.items():
        category_key = normalize_token(category_name)
        if text_key == category_key or category_key in text_key:
            return code

    codes = sorted(cancer_to_normal_site, key=len, reverse=True)
    codes = sorted(set([*codes, *tcga_category_to_code.values()]), key=len, reverse=True)
    tokens = re.split(r"[^A-Z0-9]+", text)
    for code in codes:
        if text == code or code in tokens:
            return code

    for code in codes:
        if re.search(rf"(^|[^A-Z0-9]){re.escape(code)}([^A-Z0-9]|$)", text):
            return code
    return None


def prepare_long_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "sample",
        "study",
        "sample_type",
        "primary_site",
        "TCGA_GTEX_main_category",
        "FADD_expression_log2_tpm_plus_1",
    }
    missing = required - set(raw_df.columns)
    if missing:
        raise RuntimeError(f"Raw data is missing required columns: {sorted(missing)}")

    df = raw_df.copy()
    df["expression"] = pd.to_numeric(
        df["FADD_expression_log2_tpm_plus_1"], errors="coerce"
    )
    df = df[df["expression"].notna()].copy()
    df["study_norm"] = df.apply(normalize_study, axis=1)
    df["source_group"] = df.apply(infer_group, axis=1)
    df["source_cancer_type"] = df["TCGA_GTEX_main_category"].apply(infer_cancer_type)
    df["primary_site_norm"] = df["primary_site"].apply(normalize_site)

    tumor_rows = df[
        (df["study_norm"] == "TCGA")
        & (df["source_group"] == "Tumor")
        & df["source_cancer_type"].notna()
    ].copy()
    tumor_rows["cancer_type"] = tumor_rows["source_cancer_type"]
    tumor_rows["group"] = "Tumor"

    normal_pool = df[df["source_group"] == "Normal"].copy()
    normal_long_frames: list[pd.DataFrame] = []
    for cancer_type, normal_site in cancer_to_normal_site.items():
        normal_site_keys = site_keys(normal_site)
        matched = normal_pool[
            normal_pool["primary_site_norm"].isin(normal_site_keys)
        ].copy()
        if matched.empty:
            continue
        matched["cancer_type"] = cancer_type
        matched["group"] = "Normal"
        normal_long_frames.append(matched)

    if normal_long_frames:
        normal_rows = pd.concat(normal_long_frames, ignore_index=True)
    else:
        normal_rows = pd.DataFrame(columns=list(df.columns) + ["cancer_type", "group"])

    long_df = pd.concat([tumor_rows, normal_rows], ignore_index=True)
    keep_columns = [
        "sample",
        "cancer_type",
        "group",
        "expression",
        "study",
        "sample_type",
        "primary_site",
        "TCGA_GTEX_main_category",
    ]
    long_df = long_df[keep_columns].copy()
    long_df["group"] = pd.Categorical(long_df["group"], ["Tumor", "Normal"], ordered=True)
    long_df = long_df.sort_values(["cancer_type", "group", "sample"]).reset_index(drop=True)
    long_df.to_csv(LONG_CSV, index=False)
    print(f"Saved long table: {LONG_CSV}")
    return long_df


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


def calculate_statistics(long_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    tumor_types = sorted(long_df.loc[long_df["group"] == "Tumor", "cancer_type"].dropna().unique())
    for cancer_type in tumor_types:
        subset = long_df[long_df["cancer_type"] == cancer_type]
        tumor = subset.loc[subset["group"] == "Tumor", "expression"].dropna()
        normal = subset.loc[subset["group"] == "Normal", "expression"].dropna()
        p_value = np.nan
        if len(tumor) > 0 and len(normal) > 0:
            p_value = mannwhitneyu(tumor, normal, alternative="two-sided").pvalue

        rows.append(
            {
                "cancer_type": cancer_type,
                "normal_site": cancer_to_normal_site.get(cancer_type, ""),
                "tumor_n": int(len(tumor)),
                "normal_n": int(len(normal)),
                "tumor_median": float(tumor.median()) if len(tumor) else np.nan,
                "normal_median": float(normal.median()) if len(normal) else np.nan,
                "p_value": p_value,
                "p_star": p_to_star(p_value),
            }
        )

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        raise RuntimeError("No TCGA tumor rows were found for plotting.")

    summary_df = summary_df.sort_values(
        ["tumor_median", "cancer_type"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)
    summary_df["x_label"] = summary_df.apply(
        lambda row: f"{row['cancer_type']}(T={row['tumor_n']} N={row['normal_n']})",
        axis=1,
    )
    summary_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved summary table: {SUMMARY_CSV}")
    return summary_df


def plot_split_violin(long_df: pd.DataFrame, summary_df: pd.DataFrame) -> go.Figure:
    label_map = dict(zip(summary_df["cancer_type"], summary_df["x_label"]))
    order = summary_df["x_label"].tolist()
    plot_df = long_df[long_df["cancer_type"].isin(label_map)].copy()
    plot_df["x_label"] = plot_df["cancer_type"].map(label_map)

    tumor_df = plot_df[plot_df["group"] == "Tumor"]
    normal_df = plot_df[plot_df["group"] == "Normal"]

    fig = go.Figure()
    fig.add_trace(
        go.Violin(
            x=tumor_df["x_label"],
            y=tumor_df["expression"],
            name="Tumor",
            side="negative",
            line_color="#D62728",
            fillcolor="rgba(214, 39, 40, 0.62)",
            opacity=0.9,
            width=0.85,
            points=False,
            box_visible=True,
            meanline_visible=False,
            spanmode="soft",
            legendgroup="Tumor",
            scalegroup="all",
        )
    )
    fig.add_trace(
        go.Violin(
            x=normal_df["x_label"],
            y=normal_df["expression"],
            name="Normal",
            side="positive",
            line_color="#1F77B4",
            fillcolor="rgba(31, 119, 180, 0.62)",
            opacity=0.9,
            width=0.85,
            points=False,
            box_visible=True,
            meanline_visible=False,
            spanmode="soft",
            legendgroup="Normal",
            scalegroup="all",
        )
    )

    y_min = float(plot_df["expression"].min())
    y_max = float(plot_df["expression"].max())
    y_span = max(y_max - y_min, 1.0)
    y_pad = y_span * 0.06

    annotation_tops = []
    for _, row in summary_df.iterrows():
        values = plot_df.loc[plot_df["cancer_type"] == row["cancer_type"], "expression"]
        top = float(values.max()) + y_pad if len(values) else y_max + y_pad
        annotation_tops.append(top)
        fig.add_annotation(
            x=row["x_label"],
            y=top,
            text=row["p_star"],
            showarrow=False,
            font={"size": 17, "color": "#222222"},
            yanchor="bottom",
        )

    fig.update_layout(
        template="plotly_white",
        width=max(1500, 42 * len(order) + 380),
        height=760,
        title={
            "text": "FADD Expression across TCGA Tumors and Matched Normal Tissues",
            "x": 0.02,
            "xanchor": "left",
        },
        xaxis={
            "title": "",
            "categoryorder": "array",
            "categoryarray": order,
            "tickangle": 45,
            "tickfont": {"size": 11},
            "showline": True,
            "linecolor": "#333333",
        },
        yaxis={
            "title": "Expression",
            "gridcolor": "#E6E6E6",
            "zeroline": False,
            "showline": True,
            "linecolor": "#333333",
            "range": [max(0, y_min - y_pad), max(annotation_tops) + y_pad * 2],
        },
        violinmode="overlay",
        legend={
            "title": "",
            "orientation": "v",
            "x": 1.01,
            "xanchor": "left",
            "y": 1.0,
            "yanchor": "top",
        },
        margin={"l": 85, "r": 140, "t": 90, "b": 170},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": "Arial, sans-serif", "color": "#222222"},
    )
    return fig


def export_figure(fig: go.Figure, long_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    fig.write_html(HTML_OUT, include_plotlyjs=True, full_html=True)
    print(f"Saved HTML: {HTML_OUT}")

    if export_static_with_matplotlib(long_df, summary_df):
        print(f"Saved PDF: {PDF_OUT}")
        print(f"Saved PNG: {PNG_OUT}")
        print(f"Saved SVG: {SVG_OUT}")
        print(f"Saved AI-editable SVG: {AI_SVG_OUT}")
        return

    if export_static_with_chrome(fig) and export_static_with_kaleido(fig):
        print(f"Saved PDF: {PDF_OUT}")
        print(f"Saved PNG: {PNG_OUT}")
        print(f"Saved SVG: {SVG_OUT}")
        if AI_SVG_OUT.exists():
            print(f"Saved AI-editable SVG: {AI_SVG_OUT}")
        return

    if export_static_with_kaleido(fig):
        print(f"Saved PDF: {PDF_OUT}")
        print(f"Saved PNG: {PNG_OUT}")
        if SVG_OUT.exists():
            print(f"Saved SVG: {SVG_OUT}")
        if AI_SVG_OUT.exists():
            print(f"Saved AI-editable SVG: {AI_SVG_OUT}")
        return

    raise RuntimeError(
        "Static image export failed. Install compatible kaleido with "
        "`pip install -r requirements.txt`, or install Chrome/Edge for the "
        "HTML rendering fallback."
    )


def find_chromium_executable() -> str | None:
    candidates = [
        shutil.which("chrome"),
        shutil.which("chrome.exe"),
        shutil.which("msedge"),
        shutil.which("msedge.exe"),
        shutil.which("chromium"),
        shutil.which("chromium.exe"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def export_static_with_chrome(fig: go.Figure) -> bool:
    browser = find_chromium_executable()
    if browser is None:
        return False

    width = int(fig.layout.width or 1600)
    height = int(fig.layout.height or 760)
    url = HTML_OUT.resolve().as_uri()

    with tempfile.TemporaryDirectory(prefix="fadd_chrome_") as user_data_dir:
        base_args = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--allow-file-access-from-files",
            "--run-all-compositor-stages-before-draw",
            "--print-to-pdf-no-header",
            f"--user-data-dir={user_data_dir}",
            f"--window-size={width},{height}",
            "--virtual-time-budget=7000",
        ]
        screenshot_cmd = [
            *base_args,
            f"--screenshot={PNG_OUT}",
            url,
        ]
        pdf_cmd = [
            *base_args,
            f"--print-to-pdf={PDF_OUT}",
            url,
        ]
        try:
            subprocess.run(
                screenshot_cmd,
                check=True,
                timeout=120,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                pdf_cmd,
                check=True,
                timeout=120,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except (subprocess.SubprocessError, OSError):
            return False

    return PNG_OUT.exists() and PDF_OUT.exists()


def export_static_with_kaleido(fig: go.Figure) -> bool:
    try:
        fig.write_image(PDF_OUT)
        fig.write_image(PNG_OUT, scale=2)
        fig.write_image(SVG_OUT)
        fig.write_image(AI_SVG_OUT)
    except Exception:
        return False
    return PNG_OUT.exists() and PDF_OUT.exists() and SVG_OUT.exists() and AI_SVG_OUT.exists()


def export_static_with_matplotlib(
    long_df: pd.DataFrame, summary_df: pd.DataFrame
) -> bool:
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        from scipy.stats import gaussian_kde
    except ImportError:
        return False

    mpl.rcParams["svg.fonttype"] = "none"
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]

    order = summary_df["cancer_type"].tolist()
    labels = summary_df["x_label"].tolist()
    label_map = dict(zip(summary_df["cancer_type"], summary_df["x_label"]))
    plot_df = long_df[long_df["cancer_type"].isin(order)].copy()
    if plot_df.empty:
        return False

    y_min = float(plot_df["expression"].min())
    y_max = float(plot_df["expression"].max())
    y_span = max(y_max - y_min, 1.0)
    y_pad = y_span * 0.08
    y_low = max(0, y_min - y_pad)
    y_high = y_max + y_pad * 2.4

    fig_width = max(16.0, 0.48 * len(order) + 5.0)
    fig, ax = plt.subplots(figsize=(fig_width, 7.6))

    colors = {"Tumor": "#D62728", "Normal": "#1F77B4"}
    sides = {"Tumor": -1, "Normal": 1}

    for xpos, cancer_type in enumerate(order):
        cancer_df = plot_df[plot_df["cancer_type"] == cancer_type]
        for group in ["Tumor", "Normal"]:
            values = cancer_df.loc[cancer_df["group"] == group, "expression"].dropna().to_numpy()
            if values.size == 0:
                continue

            side = sides[group]
            color = colors[group]
            median = float(np.median(values))

            if values.size < 2 or np.nanmax(values) == np.nanmin(values):
                ax.plot(
                    [xpos, xpos + side * 0.32],
                    [median, median],
                    color=color,
                    linewidth=2.0,
                )
                ax.scatter(
                    [xpos + side * 0.18],
                    [median],
                    color=color,
                    s=16,
                    zorder=3,
                    alpha=0.85,
                )
                continue

            grid = np.linspace(float(np.min(values)), float(np.max(values)), 220)
            try:
                density = gaussian_kde(values)(grid)
            except Exception:
                continue
            if not np.isfinite(density).any() or float(np.nanmax(density)) == 0:
                continue

            density = density / float(np.nanmax(density)) * 0.38
            ax.fill_betweenx(
                grid,
                xpos,
                xpos + side * density,
                facecolor=color,
                edgecolor=color,
                linewidth=1.0,
                alpha=0.62,
            )
            ax.plot(
                [xpos, xpos + side * 0.30],
                [median, median],
                color="#222222",
                linewidth=1.1,
            )

    annotation_by_cancer = dict(zip(summary_df["cancer_type"], summary_df["p_star"]))
    for xpos, cancer_type in enumerate(order):
        values = plot_df.loc[plot_df["cancer_type"] == cancer_type, "expression"]
        top = float(values.max()) + y_pad if len(values) else y_max + y_pad
        ax.text(
            xpos,
            top,
            annotation_by_cancer.get(cancer_type, "-"),
            ha="center",
            va="bottom",
            fontsize=14,
            color="#222222",
        )

    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylim(y_low, y_high)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Expression", fontsize=12)
    ax.set_title(
        "FADD Expression across TCGA Tumors and Matched Normal Tissues",
        loc="left",
        fontsize=14,
        pad=18,
    )
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=[
            Patch(facecolor=colors["Tumor"], edgecolor=colors["Tumor"], alpha=0.62, label="Tumor"),
            Patch(facecolor=colors["Normal"], edgecolor=colors["Normal"], alpha=0.62, label="Normal"),
        ],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
    fig.tight_layout()
    fig.savefig(PNG_OUT, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(PDF_OUT, bbox_inches="tight", facecolor="white")
    fig.savefig(SVG_OUT, bbox_inches="tight", facecolor="white")
    fig.savefig(AI_SVG_OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return (
        PNG_OUT.exists()
        and PDF_OUT.exists()
        and SVG_OUT.exists()
        and AI_SVG_OUT.exists()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch FADD expression from UCSC Xena and plot GEPIA-style split violins."
    )
    parser.add_argument(
        "--force-fetch",
        action="store_true",
        help="Ignore data/FADD_xena_raw.csv and request UCSC Xena again.",
    )
    args = parser.parse_args()

    ensure_directories()
    raw_df = fetch_xena_data(force_fetch=args.force_fetch)
    long_df = prepare_long_table(raw_df)
    summary_df = calculate_statistics(long_df)
    fig = plot_split_violin(long_df, summary_df)
    export_figure(fig, long_df, summary_df)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
