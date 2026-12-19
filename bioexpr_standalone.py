#!/usr/bin/env python3
"""Tek dosyalık gen ifadesi analiz scripti.

Argümansız çalıştırılırsa sentetik veri üretip ./bioexpr_results altına yazar:
    python3 bioexpr_standalone.py

Kendi verinle:
    python3 bioexpr_standalone.py --expression counts.csv --metadata meta.csv \
        --control control --treatment treatment --output-dir sonuclar
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy import stats

# demo veri için 80 gen: 12 artan, 12 azalan, geri kalanı yaklaşık sabit
_UP_GENES = [
    "VEGFA", "IL6", "TNF", "CXCL8", "MMP9", "FOS",
    "JUN", "STAT3", "IFNG", "CCL2", "PTGS2", "MYC",
]
_DOWN_GENES = [
    "BRCA1", "TP53", "CDKN1A", "PTEN", "RB1", "BAX",
    "CASP3", "FOXO3", "ATM", "CHEK2", "GADD45A", "TIMP1",
]
_BG_GENES = [
    "GAPDH", "ACTB", "B2M", "HPRT1", "TBP", "RPL13A", "RPLP0", "PGK1",
    "PPIA", "SDHA", "UBC", "YWHAZ", "EEF1A1", "HSP90AB1", "LDHA", "TUBA1A",
    "EGFR", "KRAS", "PIK3CA", "AKT1", "MTOR", "MAPK1", "MAPK3", "RAF1",
    "BRAF", "ERBB2", "FGFR1", "PDGFRA", "KIT", "MET", "ALK", "RET",
    "CDK2", "CDK4", "CDK6", "CCND1", "CCNE1", "CCNB1", "MKI67", "PCNA",
    "BCL2", "BCL2L1", "MCL1", "MDM2", "PARP1", "RAD51", "BRCA2", "MLH1",
    "MSH2", "MSH6", "SMAD4", "TGFB1", "CDH1", "CDH2", "VIM", "SNAI1",
]
COLORS = {"Up": "#D62728", "Down": "#1F77B4", "Not Significant": "#9AA0A6"}


def _sep_for(path: Path) -> str:
    return "\t" if path.suffix.lower() in {".tsv", ".tab", ".txt"} else ","


def load_expression(path: Path | str) -> pd.DataFrame:
    fp = Path(path)
    if not fp.exists():
        raise FileNotFoundError(f"dosya bulunamadı: {fp}")

    df = pd.read_csv(fp, sep=_sep_for(fp), index_col=0)
    if df.empty or df.shape[1] == 0:
        raise ValueError(f"ekspresyon tablosu boş: {fp}")

    df.index = df.index.astype(str).str.strip()
    df.index.name = df.index.name or "gene_id"
    df.columns = [str(c).strip() for c in df.columns]

    if df.columns.duplicated().any():
        raise ValueError(f"tekrarlanan örnek id: {list(df.columns[df.columns.duplicated()])}")

    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=0, how="all")
    if df.empty:
        raise ValueError("sayısal gen satırı bulunamadı")

    if df.isna().any().any():
        df = df.T.fillna(df.median(axis=1)).T.fillna(0.0)
    if df.index.duplicated().any():
        df = df.groupby(df.index, sort=False).mean()

    return df.astype(float)


def load_metadata(path: Path | str) -> pd.DataFrame:
    fp = Path(path)
    if not fp.exists():
        raise FileNotFoundError(f"metadata dosyası bulunamadı: {fp}")

    meta = pd.read_csv(fp, sep=_sep_for(fp))
    missing = {"sample_id", "condition"} - set(meta.columns)
    if missing:
        raise ValueError(f"metadata eksik kolon(lar): {sorted(missing)}")

    meta = meta.copy()
    meta["sample_id"] = meta["sample_id"].astype(str).str.strip()
    meta["condition"] = meta["condition"].astype(str).str.strip()
    if meta["sample_id"].duplicated().any():
        raise ValueError(f"tekrarlanan sample_id: {list(meta.loc[meta['sample_id'].duplicated(), 'sample_id'])}")
    if meta.empty:
        raise ValueError("metadata boş")

    return meta.reset_index(drop=True)


def align_data(expr_df: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    expr_cols = set(expr_df.columns)
    common = [s for s in meta["sample_id"] if s in expr_cols]
    if not common:
        raise ValueError("ekspresyon tablosu ve metadata arasında ortak örnek yok")

    missing = sorted(set(meta["sample_id"]) - expr_cols)
    if missing:
        raise ValueError(f"ekspresyon tablosunda eksik örnek(ler): {missing}")

    aligned_meta = meta[meta["sample_id"].isin(common)].set_index("sample_id").loc[common].reset_index()
    return expr_df.loc[:, common].copy(), aligned_meta


def make_demo_data(out_dir: Path, seed: int = 42, n_ctrl: int = 6, n_treat: int = 6) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    sample_ids = [f"CTRL_{i + 1}" for i in range(n_ctrl)] + [f"TREAT_{i + 1}" for i in range(n_treat)]
    conditions = ["control"] * n_ctrl + ["treatment"] * n_treat
    size_factors = rng.uniform(0.85, 1.18, size=len(sample_ids))

    rows = {}
    for gene in _UP_GENES + _DOWN_GENES + _BG_GENES:
        if gene in _UP_GENES:
            base, fc = rng.uniform(40.0, 260.0), 2.0 ** rng.uniform(1.6, 3.3)
        elif gene in _DOWN_GENES:
            base, fc = rng.uniform(180.0, 900.0), 2.0 ** rng.uniform(-3.2, -1.6)
        else:
            base, fc = rng.uniform(30.0, 1200.0), 2.0 ** rng.normal(0.0, 0.12)

        r = rng.uniform(12.0, 30.0)
        rows[gene] = [
            int(rng.negative_binomial(r, r / (r + base * sf * (fc if c == "treatment" else 1.0))))
            for sf, c in zip(size_factors, conditions)
        ]

    expr_df = pd.DataFrame.from_dict(rows, orient="index", columns=sample_ids)
    expr_df.index.name = "gene_id"
    meta_df = pd.DataFrame({
        "sample_id": sample_ids,
        "condition": conditions,
        "batch": [f"batch_{(i % 2) + 1}" for i in range(len(sample_ids))],
    })

    ep, mp = out_dir / "sample_expression.csv", out_dir / "sample_metadata.csv"
    expr_df.to_csv(ep)
    meta_df.to_csv(mp, index=False)
    return ep, mp


def preprocess(df: pd.DataFrame, method: str = "cpm_log2", min_count: float = 10.0) -> pd.DataFrame:
    need = min(2, df.shape[1])
    filt = df.loc[(df.sum(axis=1) >= min_count) & ((df >= 1.0).sum(axis=1) >= need)].copy()
    if filt.empty:
        raise ValueError("filtre sonrası hiç gen kalmadı, --min-count düşür")

    if method == "cpm_log2":
        lib = filt.sum(axis=0).astype(float).replace(0.0, np.nan)
        cpm = (filt.div(lib, axis=1) * 1_000_000.0).fillna(0.0)
        return np.log2(cpm + 1.0)
    if method == "log2":
        if (filt < -1.0).any().any():
            raise ValueError("matriste <= -1 değer var, log2 alınamaz")
        return np.log2(filt + 1.0)
    return filt


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    stds = df.std(axis=1, ddof=0).replace(0.0, np.nan)
    return df.sub(df.mean(axis=1), axis=0).div(stds, axis=0).fillna(0.0)


def bh_fdr(p_values: np.ndarray | list[float]) -> np.ndarray:
    pvals = np.asarray(p_values, dtype=float)
    n = pvals.size
    if n == 0:
        return np.array([], dtype=float)

    clean = np.where(np.isnan(pvals), 1.0, np.clip(pvals, 0.0, 1.0))
    order = np.argsort(clean)
    adj = clean[order] * (n / np.arange(1, n + 1, dtype=float))
    # monotonluk için sondan başa kümülatif minimum
    adj = np.clip(np.minimum.accumulate(adj[::-1])[::-1], 0.0, 1.0)

    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


def run_de(
    norm_df: pd.DataFrame,
    meta: pd.DataFrame,
    control: str,
    treatment: str,
    log2fc_thr: float = 1.0,
    fdr_thr: float = 0.05,
) -> pd.DataFrame:
    ctrl_ids = meta.loc[meta["condition"] == control, "sample_id"].tolist()
    treat_ids = meta.loc[meta["condition"] == treatment, "sample_id"].tolist()
    if len(ctrl_ids) < 2 or len(treat_ids) < 2:
        raise ValueError(f"her grupta en az 2 örnek olmalı ({control}: {len(ctrl_ids)}, {treatment}: {len(treat_ids)})")

    ctrl = norm_df.loc[:, ctrl_ids].to_numpy(dtype=float)
    treat = norm_df.loc[:, treat_ids].to_numpy(dtype=float)
    mean_c, mean_t = ctrl.mean(axis=1), treat.mean(axis=1)
    log2fc = mean_t - mean_c

    t_stats = np.zeros(len(norm_df), dtype=float)
    p_vals = np.ones(len(norm_df), dtype=float)
    for i in range(len(norm_df)):
        c_row, t_row = ctrl[i], treat[i]
        if np.var(c_row, ddof=1) == 0.0 and np.var(t_row, ddof=1) == 0.0:
            if not np.isclose(mean_t[i], mean_c[i]):
                t_stats[i] = np.inf if mean_t[i] > mean_c[i] else -np.inf
                p_vals[i] = 0.0
            continue
        res = stats.ttest_ind(t_row, c_row, equal_var=False, nan_policy="omit")
        t_stats[i] = 0.0 if np.isnan(res.statistic) else float(res.statistic)
        p_vals[i] = 1.0 if np.isnan(res.pvalue) else float(res.pvalue)

    fdr = bh_fdr(p_vals)
    reg = np.where(
        (fdr <= fdr_thr) & (log2fc >= log2fc_thr), "Up",
        np.where((fdr <= fdr_thr) & (log2fc <= -log2fc_thr), "Down", "Not Significant"),
    )

    out = pd.DataFrame({
        "gene_id": norm_df.index,
        "mean_control": mean_c,
        "mean_treatment": mean_t,
        "log2_fold_change": log2fc,
        "t_statistic": t_stats,
        "p_value": p_vals,
        "fdr": fdr,
        "neg_log10_fdr": -np.log10(np.clip(fdr, 1e-300, 1.0)),
        "regulation": reg,
        "_abs_fc": np.abs(log2fc),
    })
    return out.sort_values(by=["fdr", "_abs_fc"], ascending=[True, False]).drop(columns=["_abs_fc"]).reset_index(drop=True)


def sample_qc(raw_df: pd.DataFrame, norm_df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    cmap = dict(zip(meta["sample_id"], meta["condition"]))
    return pd.DataFrame([{
        "sample_id": s,
        "condition": cmap.get(s, "unknown"),
        "total_counts": float(raw_df[s].sum()),
        "detected_genes": int((raw_df[s] > 0).sum()),
        "norm_mean": float(norm_df[s].mean()),
        "norm_median": float(norm_df[s].median()),
        "norm_std": float(norm_df[s].std(ddof=1)) if len(norm_df[s]) > 1 else 0.0,
    } for s in raw_df.columns])


def compute_pca(norm_df: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    if norm_df.shape[1] < 2:
        raise ValueError("PCA için en az 2 örnek lazım")

    x = norm_df.T.to_numpy(dtype=float)
    x_c = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x_c, full_matrices=False)
    var = (s ** 2) / max(x_c.shape[0] - 1, 1)
    ratio = np.zeros_like(var) if var.sum() == 0.0 else var / var.sum()

    k = min(2, u.shape[1])
    scores = u[:, :k] * s[:k]
    pca_df = pd.DataFrame({"sample_id": norm_df.columns})
    for i in range(k):
        pca_df[f"PC{i + 1}"] = scores[:, i]
    return pca_df.merge(meta, on="sample_id", how="left"), ratio[:k]


def plot_volcano(de_df: pd.DataFrame, path: Path, log2fc_thr: float, fdr_thr: float, top_n: int = 10) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9, 6.5))

    for status in ("Not Significant", "Down", "Up"):
        sub = de_df[de_df["regulation"] == status]
        if sub.empty:
            continue
        is_sig = status != "Not Significant"
        ax.scatter(
            sub["log2_fold_change"], sub["neg_log10_fdr"],
            c=COLORS[status], label=f"{status} ({len(sub)})",
            alpha=0.82 if is_sig else 0.55, s=42 if is_sig else 28,
            edgecolors="white" if is_sig else "none", linewidths=0.4,
        )

    ax.axhline(-np.log10(max(fdr_thr, 1e-300)), color="#444444", ls="--", lw=1.0)
    ax.axvline(log2fc_thr, color="#444444", ls="--", lw=1.0)
    ax.axvline(-log2fc_thr, color="#444444", ls="--", lw=1.0)

    for _, row in de_df[de_df["regulation"] != "Not Significant"].head(top_n).iterrows():
        ax.annotate(
            str(row["gene_id"]), xy=(row["log2_fold_change"], row["neg_log10_fdr"]),
            xytext=(5, 4), textcoords="offset points", fontsize=8, fontweight="bold", color="#222222",
        )

    ax.set_title("Volcano Plot", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("log2 Fold Change (Treatment vs Control)", fontsize=11)
    ax.set_ylabel("-log10(FDR)", fontsize=11)
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_heatmap(norm_df: pd.DataFrame, de_df: pd.DataFrame, meta: pd.DataFrame, path: Path, top_n: int = 25) -> Path:
    sns.set_theme(style="white", context="notebook")
    genes = de_df["gene_id"].head(min(top_n, len(de_df))).tolist()
    meta_s = meta.sort_values(by=["condition", "sample_id"]).reset_index(drop=True)
    samples = meta_s["sample_id"].tolist()

    z_df = zscore_rows(norm_df.loc[genes, samples])
    conds = meta_s["condition"].unique().tolist()
    pal = sns.color_palette("Set2", n_colors=max(len(conds), 2))
    cmap_c = {c: pal[i] for i, c in enumerate(conds)}

    fig, (ax_bar, ax_hm) = plt.subplots(
        2, 1, figsize=(10.5, max(6.0, 0.28 * len(genes) + 2.0)),
        gridspec_kw={"height_ratios": [0.35, 10], "hspace": 0.04},
    )
    for i, c in enumerate(meta_s["condition"]):
        ax_bar.axvspan(i, i + 1, color=cmap_c[c], lw=0)
    ax_bar.set_xlim(0, len(samples))
    ax_bar.set_yticks([])
    ax_bar.set_xticks([])
    ax_bar.set_title(f"Top {len(genes)} Genes (Z-score)", fontsize=13, fontweight="bold", pad=26)
    ax_bar.legend(
        handles=[Patch(facecolor=cmap_c[c], label=c) for c in conds],
        loc="lower center", bbox_to_anchor=(0.5, 1.05), ncol=len(conds), frameon=False, fontsize=9,
    )

    sns.heatmap(
        z_df, ax=ax_hm, cmap="RdBu_r", center=0.0, vmin=-2.5, vmax=2.5,
        cbar_kws={"label": "Row Z-score", "shrink": 0.75},
        xticklabels=True, yticklabels=True, linewidths=0.3, linecolor="#F0F0F0",
    )
    ax_hm.set_xlabel("Samples", fontsize=11)
    ax_hm.set_ylabel("Genes", fontsize=11)
    ax_hm.tick_params(axis="x", rotation=40, labelsize=9)
    ax_hm.tick_params(axis="y", rotation=0, labelsize=8.5)
    fig.subplots_adjust(left=0.14, right=0.92, top=0.88, bottom=0.15)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pca(pca_df: pd.DataFrame, ratio: np.ndarray, path: Path) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    conds = pca_df["condition"].unique().tolist()
    pal = sns.color_palette("Set1", n_colors=max(len(conds), 2))
    has_pc2 = "PC2" in pca_df.columns

    for i, c in enumerate(conds):
        sub = pca_df[pca_df["condition"] == c]
        ax.scatter(
            sub["PC1"], sub["PC2"] if has_pc2 else np.zeros(len(sub)),
            color=pal[i], label=f"{c} (n={len(sub)})",
            s=110, edgecolors="white", linewidths=0.9, alpha=0.92,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                str(row["sample_id"]),
                xy=(row["PC1"], row["PC2"] if has_pc2 else 0.0),
                xytext=(6, 5), textcoords="offset points", fontsize=8, color="#333333",
            )

    pc1 = ratio[0] * 100.0 if len(ratio) >= 1 else 0.0
    pc2 = ratio[1] * 100.0 if len(ratio) >= 2 else 0.0
    ax.set_xlabel(f"PC1 ({pc1:.1f}%)", fontsize=11)
    ax.set_ylabel(f"PC2 ({pc2:.1f}%)", fontsize=11)
    ax.set_title("PCA", fontsize=14, fontweight="bold", pad=12)
    ax.legend(title="Condition", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_distribution(norm_df: pd.DataFrame, meta: pd.DataFrame, path: Path) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    meta_s = meta.sort_values(by=["condition", "sample_id"]).reset_index(drop=True)
    long_df = norm_df.loc[:, meta_s["sample_id"].tolist()].melt(var_name="sample_id", value_name="expression")
    long_df = long_df.merge(meta_s[["sample_id", "condition"]], on="sample_id", how="left")

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    sns.boxplot(
        data=long_df, x="sample_id", y="expression", hue="condition",
        dodge=False, palette="Set2", ax=ax, linewidth=1.0, fliersize=2.5,
    )
    ax.set_title("Expression Distribution per Sample", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Sample", fontsize=11)
    ax.set_ylabel("Normalized Expression", fontsize=11)
    ax.tick_params(axis="x", rotation=40, labelsize=9)
    ax.legend(title="Condition", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Kayıt yok._"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells = [
            (f"{v:.3e}" if 0 < abs(v) < 1e-3 else f"{v:.4f}") if isinstance(v, float) else str(v)
            for v in (row[c] for c in df.columns)
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    out_dir: Path,
    de_df: pd.DataFrame,
    qc_df: pd.DataFrame,
    plots: dict[str, Path],
    params: dict[str, Any],
) -> Path:
    report_path = out_dir / "analysis_report.md"
    n_up = int((de_df["regulation"] == "Up").sum())
    n_down = int((de_df["regulation"] == "Down").sum())
    n_ns = int((de_df["regulation"] == "Not Significant").sum())
    show = ["gene_id", "mean_control", "mean_treatment", "log2_fold_change", "p_value", "fdr"]

    top_up = de_df[de_df["regulation"] == "Up"].sort_values(["fdr", "log2_fold_change"], ascending=[True, False])[show].head(10)
    top_down = de_df[de_df["regulation"] == "Down"].sort_values(["fdr", "log2_fold_change"], ascending=[True, True])[show].head(10)

    lines = [
        "# Gen İfadesi Analiz Raporu", "",
        "## Parametreler", "",
        f"- Kontrol / uygulama: `{params['control']}` vs `{params['treatment']}`",
        f"- Normalizasyon: `{params['norm']}` (min count: `{params['min_count']}`)",
        f"- Eşikler: `|log2FC| >= {params['log2fc']}`, `FDR <= {params['fdr']}`",
        f"- Gen sayısı: `{params['n_genes_raw']}` -> filtre sonrası `{len(de_df)}`",
        f"- Örnek sayısı: `{len(qc_df)}`", "",
        "## Özet", "",
        "| Durum | Adet |", "| --- | --- |",
        f"| Up | {n_up} |", f"| Down | {n_down} |", f"| Not Significant | {n_ns} |",
        f"| Toplam | {len(de_df)} |", "",
        "### Artan genler (ilk 10)", "", _md_table(top_up), "",
        "### Azalan genler (ilk 10)", "", _md_table(top_down), "",
        "## Örnek QC özeti", "", _md_table(qc_df), "",
        "## Grafikler", "",
    ]
    titles = {"volcano": "Volcano Plot", "heatmap": "Heatmap", "pca": "PCA", "distribution": "İfade Dağılımı"}
    for key, p in plots.items():
        t = titles.get(key, key)
        lines.extend([f"### {t}", "", f"![{t}]({p.name})", ""])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tek dosyalık gen ifadesi analiz scripti")
    parser.add_argument("--expression", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--control", default="control")
    parser.add_argument("--treatment", default="treatment")
    parser.add_argument("--output-dir", default="bioexpr_results")
    parser.add_argument("--norm", choices=["cpm_log2", "log2", "none"], default="cpm_log2")
    parser.add_argument("--log2fc", type=float, default=1.0)
    parser.add_argument("--fdr", type=float, default=0.05)
    parser.add_argument("--min-count", type=float, default=10.0)
    parser.add_argument("--top-n", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.expression is None or args.metadata is None:
        if args.expression is not None or args.metadata is not None:
            parser.error("--expression ve --metadata ikisi birlikte verilmeli (veya ikisini de boş bırak)")
        expr_path, meta_path = make_demo_data(out_dir / "demo_data", seed=args.seed)
        print(f"girdi verilmedi, demo veri üretildi -> {out_dir / 'demo_data'}")
    else:
        expr_path, meta_path = Path(args.expression), Path(args.metadata)

    raw_df, meta_df = align_data(load_expression(expr_path), load_metadata(meta_path))
    norm_df = preprocess(raw_df, method=args.norm, min_count=args.min_count)
    de_df = run_de(norm_df, meta_df, args.control, args.treatment, args.log2fc, args.fdr)
    qc_df = sample_qc(raw_df, norm_df, meta_df)
    pca_df, ratio = compute_pca(norm_df, meta_df)

    de_df.to_csv(out_dir / "differential_expression.csv", index=False)
    qc_df.to_csv(out_dir / "sample_summary.csv", index=False)

    plots = {
        "volcano": plot_volcano(de_df, out_dir / "volcano_plot.png", args.log2fc, args.fdr),
        "heatmap": plot_heatmap(norm_df, de_df, meta_df, out_dir / "heatmap_top_genes.png", args.top_n),
        "pca": plot_pca(pca_df, ratio, out_dir / "pca_plot.png"),
        "distribution": plot_distribution(norm_df, meta_df, out_dir / "expression_distribution.png"),
    }
    report = write_report(out_dir, de_df, qc_df, plots, {
        "control": args.control, "treatment": args.treatment, "norm": args.norm,
        "min_count": args.min_count, "log2fc": args.log2fc, "fdr": args.fdr,
        "n_genes_raw": raw_df.shape[0],
    })

    n_up = int((de_df["regulation"] == "Up").sum())
    n_down = int((de_df["regulation"] == "Down").sum())
    print(f"bitti -> {out_dir}/ ({len(de_df)} gen: {n_up} up, {n_down} down)")
    print(f"rapor -> {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
