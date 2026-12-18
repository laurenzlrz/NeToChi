#!/usr/bin/env python3
"""
LaTeX tables for the clustering comparison: one table per metric and graph family
(Mosaic and Noisy Mosaic). One row per clustering algorithm, one column per input
instance. Each cell shows the mean over seeds with the standard deviation as a
small subscript, and is shaded by the mean (darker = better).

Metrics (see METRICS below):
    - clustering accuracy (higher is better, shown in %)
    - core distance difference: average absolute difference between the core
      distances in the mapping and in the ground truth, over all unique neuron
      pairs (lower is better)

Columns are grouped in two header levels:
    connection probability p -> number of neurons
All tables use the same row order, so they can be compared directly.

Rows and columns are created dynamically from whatever is in the CSV.

Input: CSV without header, one row per measurement:
    method, instance, seed, metric, value
e.g.
    KaMinPar_RandomAddressAssigner_Opt,Mosaic_1024n_2R_4l_64N_0.5p,1,Accuracy (Clustering),1.0
    KaMinPar_RandomAddressAssigner_Opt,Mosaic_1024n_2R_4l_64N_0.5p,1,Core Dist. Diff. (Clustering),0.0

Usage: set the variables in the CONFIGURATION block below, then run
    python make_clustering_table.py

In the LaTeX preamble you need:
    \\usepackage[table]{xcolor}   % instead of \\usepackage{xcolor}; provides \\cellcolor
    \\usepackage{booktabs}
    \\usepackage{graphicx}        % \\resizebox, used only if a table is wider than the text
Then e.g.:
    \\input{tables/clustering_accuracy_mosaic}
    \\input{tables/clustering_core_dist_mosaic}
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

CSV_FILES = ["../../results/clustering_evaluation/evaluation_results.csv"]   # one or more result CSV files
OUT_DIR = "../../results/clustering_evaluation/tables"            # folder for the generated tables

STD_STYLE = "subscript"       # "subscript": 97.3 with a small ±2.9 below right,
                              # "inline": 97.3 ± 2.9, "none": mean only
SORT = "mean"                 # row order: "mean" (by SORT_METRIC, best first) or "name"
SORT_METRIC = "accuracy"      # key in METRICS that defines the row order of all tables
BOLD_BEST = True              # bold the best mean per column
SHOW_LEVELS = False           # show the number of routing levels next to each input size
MAKE_PDF = True               # also compile every table to a PDF in OUT_DIR/pdf (needs pdflatex)

# Graph families: family name in the data -> (file suffix, text for the caption)
FAMILIES = {
    "Mosaic": ("mosaic", "the Mosaic graphs"),
    "Noisy Mosaic": ("noisy_mosaic", "the noisy Mosaic graphs"),
}

# One entry per metric. For every metric and family, a table is written to
#   OUT_DIR/clustering_<key>_<family suffix>.tex   with label  tab:clustering_<key>_<suffix>
METRICS = {
    "accuracy": dict(
        match="accuracy",            # substring of the metric name in the CSV (case-insensitive)
        higher_is_better=True,
        percent=True,                # show 97.3 instead of 0.973
        mean_decimals=1,
        std_decimals=1,
        vmin=0.0, vmax=1.0,          # color range; None = from the data (all families)
        caption="Clustering accuracy in \\% on {family}",
    ),
    "core_dist": dict(
        match="core dist",
        higher_is_better=False,
        percent=False,
        mean_decimals=2,
        std_decimals=2,
        vmin=0.0, vmax=None,
        caption=("Core distance difference on {family}, i.e.\\ the average absolute "
                 "difference between the core distances in the mapping and in the ground "
                 "truth over all unique neuron pairs (lower is better)"),
    ),
}

# Shared end of every caption.
CAPTION_TAIL = (": mean over seeds, with the standard deviation as subscript. Cells are "
                "shaded by the mean (darker is better); the best mean per instance is "
                "shown in bold.")

# Display names; unknown methods keep their raw name.
DISPLAY = {
    "KaMinPar": "KaMinPar",
    "KaMinParBottomUp": "KaMinPar (BU)",
    "KaHyPar": "KaHyPar",
    "KaHyParBottomUp": "KaHyPar (BU)",
    "KaHyParHyperedges": "KaHyPar-HE",
    "KaHyParHyperedgesBottomUp": "KaHyPar-HE (BU)",
    "Spectral": "Spectral",
    "QAP": "QAP",
    "HCD": "HCD",
    "hSBM": "hSBM",
    "Random": "Random",
    "MysoreMETIS": "METIS",
    "SpectralTreeClusterer": "Spectral",
    "HCDFill": "HCD",
    "hSBMFill": "hSBM",
    "METIS": "METIS (Mysore et al.)",
}

# Sequential blue ramp (light -> dark) used for the cell shading.
RAMP = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
        "#2370cd", "#1757ac", "#0e3d7e"]

INSTANCE_RE = re.compile(
    r"^(?P<noisy>Noisy_)?Mosaic_(?P<n>\d+)n_(?P<R>\d+)R_(?P<levels>\d+)l_(?P<core>\d+)N"
    r"_(?P<p>[\d.]+)p(?:_(?P<eps>[\d.]+)eps)?$")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def method_name(raw: str) -> str:
    """'KaMinPar_RandomAddressAssigner_Opt' -> 'KaMinPar'."""
    return str(raw).split("_")[0]


def load(paths):
    df = pd.concat([pd.read_csv(p, header=None,
                                names=["raw_method", "instance", "seed", "metric", "value"])
                    for p in paths], ignore_index=True)
    df["method"] = df["raw_method"].map(method_name)

    # Assign each row to a metric key.
    def key(m):
        ml = str(m).lower()
        for k, cfg in METRICS.items():
            if cfg["match"].lower() in ml:
                return k
        return None

    df["mkey"] = df["metric"].map(key)
    unknown = df["mkey"].isna()
    if unknown.any():
        print("Ignoring metrics:", sorted(df.loc[unknown, "metric"].unique()), file=sys.stderr)
    df = df[~unknown]

    parsed = df["instance"].str.extract(INSTANCE_RE)
    bad = parsed["n"].isna()
    if bad.any():
        print("Skipping unrecognized instances:", sorted(df.loc[bad, "instance"].unique()),
              file=sys.stderr)
    df = pd.concat([df, parsed], axis=1)[~bad].copy()
    df["family"] = np.where(df["noisy"].notna(), "Noisy Mosaic", "Mosaic")
    df["n"] = df["n"].astype(int)
    df["levels"] = df["levels"].astype(int)
    df["p"] = df["p"].astype(float)
    df["value"] = df["value"].astype(float)
    return df


def columns(df):
    """Ordered list of (family, p, n, levels, core, instance)."""
    df = df.assign(core=df["core"].astype(int))
    cols = (df[["family", "p", "n", "levels", "core", "instance"]].drop_duplicates()
            .sort_values(["family", "p", "n"]))
    return list(cols[["family", "p", "n", "levels", "core", "instance"]]
                .itertuples(index=False))


def span(values, unit=""):
    """[16, 32, 64] -> '16--64'; [64] -> '64'."""
    lo, hi = min(values), max(values)
    return f"{lo}{unit}" if lo == hi else f"{lo}--{hi}{unit}"


def size_note(cols):
    """Caption sentence explaining the column headers, built from the data, e.g.
    'Column headers give the total number of neurons. Instances with 128--512 neurons
    use 3 router levels (8 cores of 16--64 neurons), ...'"""
    parts = []
    for levels in sorted({c.levels for c in cols}):
        group = [c for c in cols if c.levels == levels]
        ns = sorted({c.n for c in group})
        cores = sorted({c.n // c.core for c in group})
        sizes = sorted({c.core for c in group})
        parts.append(f"instances with {span(ns)} neurons use {levels} router levels "
                     f"({span(cores)} cores of {span(sizes)} neurons each)")
    if not parts:
        return ""
    sentence = "; ".join(parts)
    if len(parts) > 1:
        sentence = "; ".join(parts[:-1]) + ", and " + parts[-1]
    return (" Column headers give the total number of neurons; "
            + sentence + ".")


def rows(stats):
    """Row order shared by all tables."""
    methods = stats["method"].unique().tolist()
    sort_stats = stats[stats["mkey"] == SORT_METRIC]
    if SORT == "name" or sort_stats.empty:
        methods = sorted(methods, key=str.lower)
    else:
        means = sort_stats.groupby("method")["mean"].mean()
        means = means if METRICS[SORT_METRIC]["higher_is_better"] else -means
        ranked = means.sort_values(ascending=False).index.tolist()
        methods = ranked + sorted(set(methods) - set(ranked), key=str.lower)
    if "Random" in methods:  # baseline always last
        methods.remove("Random")
        methods.append("Random")
    return methods


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

def hex_to_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def shade(t):
    """Color for t in [0, 1] (0 = lightest); returns (hex color, use white text?)."""
    t = float(np.clip(t, 0, 1))
    pos = t * (len(RAMP) - 1)
    i = int(np.floor(pos))
    j = min(i + 1, len(RAMP) - 1)
    rgb = hex_to_rgb(RAMP[i]) * (1 - (pos - i)) + hex_to_rgb(RAMP[j]) * (pos - i)
    luminance = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255
    return "{:02X}{:02X}{:02X}".format(*rgb.round().astype(int)), luminance < 0.5


def tex_escape(s):
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&")
            .replace("%", r"\%").replace("_", r"\_").replace("#", r"\#"))


def runs(values):
    """Group consecutive equal values: [(value, start, length), ...]."""
    out = []
    for i, v in enumerate(values):
        if out and out[-1][0] == v:
            out[-1][2] += 1
        else:
            out.append([v, i, 1])
    return out


def fmt_cell(mean, std, cfg, is_best, white):
    """Cell text: mean (bold if best) plus the std in the chosen style."""
    scale = 100 if cfg["percent"] else 1
    txt = f"{mean * scale:.{cfg['mean_decimals']}f}"
    if is_best:
        txt = f"\\textbf{{{txt}}}"
    if STD_STYLE != "none" and not np.isnan(std):  # std undefined for a single seed
        s = f"{std * scale:.{cfg['std_decimals']}f}"
        if STD_STYLE == "subscript":
            # small and muted, so the mean is read first
            mute = "D6E4F5" if white else "6B6B6B"
            txt += f"\\textsubscript{{\\textcolor[HTML]{{{mute}}}{{$\\pm${s}}}}}"
        else:
            txt += f"\\,$\\pm$\\,{s}"
    if white:
        txt = f"\\textcolor{{white}}{{{txt}}}"
    return txt


def build_table(stats, cols, methods, cfg, vmin, vmax, caption, label):
    lookup = stats.set_index(["method", "instance"])
    scale = 100 if cfg["percent"] else 1
    ncol = len(cols)
    first = 2  # LaTeX column index of the first data column

    lines = []
    a = lines.append
    a("% Generated by make_clustering_table.py -- needs \\usepackage[table]{xcolor},"
      " booktabs, graphicx")
    a("\\begin{table}[ht]")
    a("\\centering")
    a("\\footnotesize")
    a("\\setlength{\\tabcolsep}{3pt}")
    a("\\renewcommand{\\arraystretch}{1.25}")
    # Typeset the table into a box first; shrink it only if it is wider than the text.
    a("\\ifdefined\\clusteringtablebox\\else\\newsavebox{\\clusteringtablebox}\\fi")
    a("\\sbox{\\clusteringtablebox}{%")
    a("\\begin{tabular}{l" + "c" * ncol + "}")
    a("\\toprule")

    # Header level 1: p
    p_runs = runs([(c.family, c.p) for c in cols])
    a(" & " + " & ".join(f"\\multicolumn{{{l}}}{{c}}{{$p = {v[1]:g}$}}"
                         for v, _, l in p_runs) + " \\\\")
    a(" ".join(f"\\cmidrule(lr){{{first + s}-{first + s + l - 1}}}" for _, s, l in p_runs))

    # Header level 2: input size
    size_cells = [f"{c.n}" + (f" ({c.levels}\\,lvl)" if SHOW_LEVELS else "") for c in cols]
    a("Algorithm & " + " & ".join(size_cells) + " \\\\")
    a("\\midrule")

    # Best mean per column (compared after rounding, so ties are all bold)
    best = {}
    if BOLD_BEST:
        for c in cols:
            sub = stats[stats["instance"] == c.instance]["mean"]
            if len(sub):
                v = sub.max() if cfg["higher_is_better"] else sub.min()
                best[c.instance] = round(v * scale, cfg["mean_decimals"])

    for m in methods:
        cells = [tex_escape(DISPLAY.get(m, m))]
        for c in cols:
            if (m, c.instance) not in lookup.index:
                cells.append("--")
                continue
            r = lookup.loc[(m, c.instance)]
            mean, std = r["mean"], r["std"]
            is_best = BOLD_BEST and (round(mean * scale, cfg["mean_decimals"])
                                     == best.get(c.instance))
            t = 0.0 if vmax == vmin else (mean - vmin) / (vmax - vmin)
            if not cfg["higher_is_better"]:
                t = 1 - t  # darker is better for every metric
            color, white = shade(t)
            cells.append(f"\\cellcolor[HTML]{{{color}}}"
                         + fmt_cell(mean, std, cfg, is_best, white))
        if m == "Random":
            a("\\midrule")
        a(" & ".join(cells) + " \\\\")

    a("\\bottomrule")
    a("\\end{tabular}}%")
    a("\\ifdim\\wd\\clusteringtablebox>\\linewidth")
    a("  \\resizebox{\\linewidth}{!}{\\usebox{\\clusteringtablebox}}%")
    a("\\else")
    a("  \\usebox{\\clusteringtablebox}%")
    a("\\fi")
    a(f"\\caption{{{caption}}}")
    a(f"\\label{{{label}}}")
    a("\\end{table}")
    return "\n".join(lines) + "\n"


def main():
    df = load(CSV_FILES)
    if df.empty:
        sys.exit("No rows for any of the configured metrics.")
    stats = (df.groupby(["mkey", "method", "instance"])["value"]
             .agg(mean="mean", std="std", count="count").reset_index())
    all_cols = columns(df)
    methods = rows(stats)  # same row order in every table
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for mkey, cfg in METRICS.items():
        m_stats = stats[stats["mkey"] == mkey]
        if m_stats.empty:
            print(f"no data for metric '{mkey}', skipped")
            continue
        # Same color range for all families of a metric.
        vmin = m_stats["mean"].min() if cfg["vmin"] is None else cfg["vmin"]
        vmax = m_stats["mean"].max() if cfg["vmax"] is None else cfg["vmax"]

        for family, (suffix, family_text) in FAMILIES.items():
            cols = [c for c in all_cols if c.family == family]
            f_stats = m_stats[m_stats["instance"].isin([c.instance for c in cols])]
            if f_stats.empty:
                print(f"no {family} data for metric '{mkey}', skipped")
                continue
            cols = [c for c in cols if c.instance in set(f_stats["instance"])]
            f_methods = [m for m in methods if m in set(f_stats["method"])]
            caption = (cfg["caption"].format(family=family_text) + CAPTION_TAIL
                       + size_note(cols))
            label = f"tab:clustering_{mkey}_{suffix}"
            tex = build_table(f_stats, cols, f_methods, cfg, vmin, vmax, caption, label)
            out = out_dir / f"clustering_{mkey}_{suffix}.tex"
            out.write_text(tex)
            written.append(out)
            print(f"wrote {out}: {len(f_methods)} algorithms x {len(cols)} instances, "
                  f"seeds per cell: {sorted(f_stats['count'].unique().tolist())}")

    if MAKE_PDF and written:
        try:
            from netochi.result_processing.tex_tables_to_pdf import tables_to_pdf
        except ImportError:  # run as a plain script from this folder
            from tex_tables_to_pdf import tables_to_pdf
        tables_to_pdf(written)


if __name__ == "__main__":
    main()
