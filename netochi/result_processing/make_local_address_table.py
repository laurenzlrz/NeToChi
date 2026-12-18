#!/usr/bin/env python3
"""
LaTeX tables for the local address assignment comparison: for a fixed clusterer, the local
address assignment algorithms are compared by the fraction of inconsistent edges.

One table per metric, clusterer and graph family (Mosaic and Noisy Mosaic). One row per local
address assignment algorithm, one column per input instance. Each cell shows the mean over seeds
with the standard deviation as a small subscript, and is shaded by the mean (darker = better).

Columns are grouped in two header levels:
    connection probability p -> number of neurons
All tables of a clusterer use the same row order, so they can be compared directly.
Rows, columns and clusterers are created dynamically from whatever is in the CSV.

Input: CSV with header, one row per measurement:
    mapper,input_id,seed,metric,value
The mapper name is <clusterer>_<address assigner>_<slice assigner>, e.g.
    BottomUpkaHyParClusterFunction_KL_CONSTRAINED_BISECTION_Opt
    -> clusterer "BottomUpkaHyParClusterFunction", address assigner "KL_CONSTRAINED_BISECTION"
(the address assigner may itself contain underscores).

Usage: set the variables in the CONFIGURATION block below, then run
    python -m netochi.result_processing.make_local_address_table

In the LaTeX preamble you need:
    \\usepackage[table]{xcolor}   % instead of \\usepackage{xcolor}; provides \\cellcolor
    \\usepackage{booktabs}
    \\usepackage{graphicx}        % \\resizebox, used only if a table is wider than the text
Then e.g.:
    \\input{tables/local_address_inconsistency_kahypar_bu_mosaic}
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "local_address_evaluation"
CSV_FILES = [RESULTS_DIR / "evaluation_results.csv"]   # one or more result CSV files
OUT_DIR = RESULTS_DIR / "tables"                       # folder for the generated tables

STD_STYLE = "subscript"       # "subscript": 3.9 with a small ±0.4 below right,
                              # "inline": 3.9 ± 0.4, "none": mean only
SORT = "mean"                 # row order: "mean" (by SORT_METRIC, best first) or "name"
SORT_METRIC = "inconsistency" # key in METRICS that defines the row order of all tables
BOLD_BEST = True              # bold the best mean per column
SHOW_LEVELS = False           # show the number of routing levels next to each input size
BASELINE = "RandomAddressAssigner"  # address assigner drawn last, below a rule (None: no baseline)
MAKE_PDF = True               # also compile every table to a PDF in OUT_DIR/pdf (needs pdflatex)
MAKE_PLOTS = True             # also draw line plots (one per p) for every table, in RESULTS_DIR/plots
PLOT_FORMATS = ["pdf", "png"]
PLOT_YLABEL = {"inconsisten": "inconsistent edges [%]", "time": "time [s]"}  # by METRICS "match"

# Graph families: family name in the data -> (file suffix, text for the caption)
FAMILIES = {
    "Mosaic": ("mosaic", "the Mosaic graphs"),
    "Noisy Mosaic": ("noisy_mosaic", "the noisy Mosaic graphs"),
}

# One entry per metric. For every metric, clusterer and family, a table is written to
#   OUT_DIR/local_address_<key>_<clusterer suffix>_<family suffix>.tex
# with label  tab:local_address_<key>_<clusterer suffix>_<family suffix>
METRICS = {
    "inconsistency": dict(
        match="inconsisten",         # substring of the metric name in the CSV (case-insensitive)
        higher_is_better=False,
        percent=True,                # show 3.9 instead of 0.039
        mean_decimals=1,
        std_decimals=1,
        vmin=0.0, vmax=None,         # color range; None = from the data (all clusterers and families)
        caption=("Fraction of inconsistent edges in \\% of the local address assignment "
                 "algorithms with the {clusterer} clustering on {family} (lower is better)"),
    ),
    # "time": dict(
    #     match="time",
    #     higher_is_better=False,
    #     percent=False,
    #     mean_decimals=2,
    #     std_decimals=2,
    #     vmin=0.0, vmax=None,
    #     caption=("Runtime in seconds of the mapping with the {clusterer} clustering and the "
    #              "respective local address assignment algorithm on {family}"),
    # ),
}

# Shared end of every caption.
CAPTION_TAIL = (": mean over seeds, with the standard deviation as subscript. Cells are "
                "shaded by the mean (darker is better); the best mean per instance is "
                "shown in bold.")

# Display names of the local address assigners; unknown ones keep their raw name.
ASSIGNER_DISPLAY = {
    "KL_CONSTRAINED_BISECTION": "KL",
    "PipageRoundingAssigner": "Pipage",
    "CoFanInAddressAssigner": "CoFanIn",
    "PCA": "PCA",
    "RandomAddressAssigner": "Random",
}

# Clusterers: raw name -> (display name for the caption, suffix for file name and label).
# Unknown clusterers use their raw name for both.
CLUSTERER_DISPLAY = {
    "KaMinPar": ("KaMinPar", "kaminpar"),
    "KaMinParBottomUp": ("bottom-up KaMinPar", "kaminpar_bu"),
    "BottomUpkaMinParClusterFunction": ("bottom-up KaMinPar", "kaminpar_bu"),
    "KaHyPar": ("KaHyPar", "kahypar"),
    "KaHyParBottomUp": ("bottom-up KaHyPar", "kahypar_bu"),
    "BottomUpkaHyParClusterFunction": ("bottom-up KaHyPar", "kahypar_bu"),
    "KaHyParHyperedges": ("KaHyPar-HE", "kahypar_he"),
    "KaHyParHyperedgesBottomUp": ("bottom-up KaHyPar-HE", "kahypar_he_bu"),
    "BottomUpkaHyParHyperedgesClusterFunction": ("bottom-up KaHyPar-HE", "kahypar_he_bu"),
    "MysoreMETIS": ("METIS", "metis"),
    "SpectralTreeClusterer": ("spectral", "spectral"),
    "QAP": ("QAP", "qap"),
    "HCDFill": ("HCD", "hcd"),
    "hSBMFill": ("hSBM", "hsbm"),
    "Random": ("random", "random"),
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

def split_mapper(raw: str):
    """'BottomUpkaHyParClusterFunction_KL_CONSTRAINED_BISECTION_Opt'
    -> ('BottomUpkaHyParClusterFunction', 'KL_CONSTRAINED_BISECTION')."""
    parts = str(raw).split("_")
    if len(parts) < 3:
        return str(raw), str(raw)
    return parts[0], "_".join(parts[1:-1])


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df.rename(columns={"mapper": "raw_method", "input_id": "instance"})
    split = df["raw_method"].map(split_mapper)
    df["clusterer"] = split.str[0]
    df["method"] = split.str[1]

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
    """Caption sentence explaining the column headers, built from the data."""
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
    return " Column headers give the total number of neurons; " + sentence + "."


def rows(stats):
    """Row order shared by all tables of one clusterer."""
    methods = stats["method"].unique().tolist()
    sort_stats = stats[stats["mkey"] == SORT_METRIC]
    if SORT == "name" or sort_stats.empty:
        methods = sorted(methods, key=str.lower)
    else:
        means = sort_stats.groupby("method")["mean"].mean()
        means = means if METRICS[SORT_METRIC]["higher_is_better"] else -means
        ranked = means.sort_values(ascending=False).index.tolist()
        methods = ranked + sorted(set(methods) - set(ranked), key=str.lower)
    if BASELINE in methods:  # baseline always last
        methods.remove(BASELINE)
        methods.append(BASELINE)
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
    a("% Generated by make_local_address_table.py -- needs \\usepackage[table]{xcolor},"
      " booktabs, graphicx")
    a("\\begin{table}[ht]")
    a("\\centering")
    a("\\footnotesize")
    a("\\setlength{\\tabcolsep}{3pt}")
    a("\\renewcommand{\\arraystretch}{1.25}")
    # Typeset the table into a box first; shrink it only if it is wider than the text.
    a("\\ifdefined\\localaddresstablebox\\else\\newsavebox{\\localaddresstablebox}\\fi")
    a("\\sbox{\\localaddresstablebox}{%")
    a("\\begin{tabular}{l" + "c" * ncol + "}")
    a("\\toprule")

    # Header level 1: p
    p_runs = runs([(c.family, c.p) for c in cols])
    a(" & " + " & ".join(f"\\multicolumn{{{l}}}{{c}}{{$p = {v[1]:g}$}}"
                         for v, _, l in p_runs) + " \\\\")
    a(" ".join(f"\\cmidrule(lr){{{first + s}-{first + s + l - 1}}}" for _, s, l in p_runs))

    # Header level 2: input size
    size_cells = [f"{c.n}" + (f" ({c.levels}\\,lvl)" if SHOW_LEVELS else "") for c in cols]
    a("Address assignment & " + " & ".join(size_cells) + " \\\\")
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
        cells = [tex_escape(ASSIGNER_DISPLAY.get(m, m))]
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
        if m == BASELINE and len(methods) > 1:
            a("\\midrule")
        a(" & ".join(cells) + " \\\\")

    a("\\bottomrule")
    a("\\end{tabular}}%")
    a("\\ifdim\\wd\\localaddresstablebox>\\linewidth")
    a("  \\resizebox{\\linewidth}{!}{\\usebox{\\localaddresstablebox}}%")
    a("\\else")
    a("  \\usebox{\\localaddresstablebox}%")
    a("\\fi")
    a(f"\\caption{{{caption}}}")
    a(f"\\label{{{label}}}")
    a("\\end{table}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Line plots
# ---------------------------------------------------------------------------

# Categorical palette (fixed order, never cycled); the baseline is drawn in neutral grey.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ASSIGNER_ORDER = ["KL_CONSTRAINED_BISECTION", "CoFanInAddressAssigner", "PipageRoundingAssigner", "PCA"]
BASELINE_COLOR = "#8a8984"
TEXT_PRIMARY = "#1f1e1c"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"


def assigner_colors(methods):
    """Colour per address assigner: ASSIGNER_ORDER first, then unknown ones, baseline grey.
    Colour follows the assigner, so it is the same in every plot."""
    ordered = [m for m in ASSIGNER_ORDER if m in methods]
    ordered += sorted(m for m in methods if m not in ordered and m != BASELINE)
    if len(ordered) > len(SERIES_COLORS):
        print(f"Warning: more than {len(SERIES_COLORS)} address assigners; the rest are drawn in grey.",
              file=sys.stderr)
    colors = {m: SERIES_COLORS[i] for i, m in enumerate(ordered[:len(SERIES_COLORS)])}
    return {m: colors.get(m, BASELINE_COLOR) for m in methods}


def plot_lines(stats, cols, methods, cfg, name, out_dir):
    """One line plot per connection probability p: x = number of neurons, y = metric,
    one line per address assigner (mean over seeds, error bars = +/- 1 std).
    All plots of one table share the y range. Returns the written files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scale = 100 if cfg["percent"] else 1
    col_of = {c.instance: c for c in cols}
    data = stats.assign(p=stats["instance"].map(lambda i: col_of[i].p),
                        n=stats["instance"].map(lambda i: col_of[i].n))
    colors = assigner_colors(methods)
    ymax = float(((data["mean"] + data["std"].fillna(0)) * scale).max()) * 1.05
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for p in sorted(data["p"].unique()):
        d = data[data["p"] == p]
        sizes = sorted(d["n"].unique())
        fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
        fig.patch.set_facecolor(SURFACE)
        for m in methods:  # legend in table order (best first)
            dm = d[d["method"] == m].sort_values("n")
            if dm.empty:
                continue
            c = colors[m]
            ax.errorbar(dm["n"], dm["mean"] * scale, yerr=dm["std"].fillna(0) * scale, fmt="none",
                        ecolor=c, elinewidth=1.2, capsize=3, capthick=1.2, alpha=0.8,
                        zorder=1 if m == BASELINE else 2)
            ax.plot(dm["n"], dm["mean"] * scale, color=c, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=ASSIGNER_DISPLAY.get(m, m),
                    zorder=1 if m == BASELINE else 3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(n) for n in sizes])
        ax.minorticks_off()
        ax.set_ylim(0, ymax if ymax > 0 else 1)
        ax.set_facecolor(SURFACE)
        ax.set_xlabel("total neurons", fontsize=9, color=TEXT_SECONDARY)
        ax.set_ylabel(PLOT_YLABEL.get(cfg["match"], "value"), fontsize=9, color=TEXT_SECONDARY)
        ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9,
                  labelcolor=TEXT_PRIMARY)
        for ext in PLOT_FORMATS:
            out = out_dir / f"{name}_p{p:g}.{ext}"
            fig.savefig(out, dpi=200, facecolor=SURFACE)
            written.append(out)
            print(f"wrote {out}")
        plt.close(fig)
    return written


def main():
    df = load(CSV_FILES)
    if df.empty:
        sys.exit("No rows for any of the configured metrics.")
    stats = (df.groupby(["mkey", "clusterer", "method", "instance"])["value"]
             .agg(mean="mean", std="std", count="count").reset_index())
    all_cols = columns(df)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for mkey, cfg in METRICS.items():
        m_stats = stats[stats["mkey"] == mkey]
        if m_stats.empty:
            print(f"no data for metric '{mkey}', skipped")
            continue
        # Same color range for all clusterers and families of a metric.
        vmin = m_stats["mean"].min() if cfg["vmin"] is None else cfg["vmin"]
        vmax = m_stats["mean"].max() if cfg["vmax"] is None else cfg["vmax"]

        for clusterer in m_stats["clusterer"].unique():
            c_name, c_suffix = CLUSTERER_DISPLAY.get(clusterer, (clusterer, clusterer))
            c_stats = m_stats[m_stats["clusterer"] == clusterer]
            methods = rows(stats[stats["clusterer"] == clusterer])  # same row order for all families

            for family, (suffix, family_text) in FAMILIES.items():
                cols = [c for c in all_cols if c.family == family]
                f_stats = c_stats[c_stats["instance"].isin([c.instance for c in cols])]
                if f_stats.empty:
                    print(f"no {family} data for metric '{mkey}' and clusterer '{clusterer}', skipped")
                    continue
                cols = [c for c in cols if c.instance in set(f_stats["instance"])]
                f_methods = [m for m in methods if m in set(f_stats["method"])]
                caption = (cfg["caption"].format(clusterer=tex_escape(c_name), family=family_text)
                           + CAPTION_TAIL + size_note(cols))
                name = f"local_address_{mkey}_{c_suffix}_{suffix}"
                tex = build_table(f_stats, cols, f_methods, cfg, vmin, vmax, caption, f"tab:{name}")
                out = out_dir / f"{name}.tex"
                out.write_text(tex)
                written.append(out)
                print(f"wrote {out}: {len(f_methods)} address assigners x {len(cols)} instances, "
                      f"seeds per cell: {sorted(f_stats['count'].unique().tolist())}")
                if MAKE_PLOTS:
                    plot_lines(f_stats, cols, f_methods, cfg, name, out_dir.parent / "plots")

    if MAKE_PDF and written:
        try:
            from netochi.result_processing.tex_tables_to_pdf import tables_to_pdf
        except ImportError:  # run as a plain script from this folder
            from tex_tables_to_pdf import tables_to_pdf
        tables_to_pdf(written)


if __name__ == "__main__":
    main()
