#!/usr/bin/env python3
"""
LaTeX tables (and optional line plots) comparing complete mappers by the fraction of
inconsistent edges.

One table per metric and graph family (Mosaic, Noisy Mosaic, sWTA, ER). One row per mapper, one
column per input instance. Each cell shows the mean over seeds with the standard deviation as a
small subscript, and is shaded by the mean (darker = better). The best mean per column is bold.

Columns: Mosaic and Noisy Mosaic are grouped by the connection probability p, then sorted by the
number of neurons; sWTA and ER have one header row with the number of neurons.
Which mappers and instances are shown is set in the CONFIGURATION block (MAPPERS, EXTRA_MAPPERS,
INSTANCES); everything else in the CSV is ignored.

Input: CSV with header, one row per measurement:
    mapper,input_id,seed,metric,value

Usage: set the variables in the CONFIGURATION block below, then run
    python -m netochi.result_processing.make_mapping_table

In the LaTeX preamble you need:
    \\usepackage[table]{xcolor}   % instead of \\usepackage{xcolor}; provides \\cellcolor
    \\usepackage{booktabs}
    \\usepackage{graphicx}        % \\resizebox, used only if a table is wider than the text
Then e.g.:
    \\input{tables/mapping_inconsistency_mosaic}
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from netochi.result_processing.make_local_address_table import shade, tex_escape, runs, span
except ImportError:  # run as a plain script from this folder
    from make_local_address_table import shade, tex_escape, runs, span

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
CSV_FILES = [REPO_ROOT / "evaluation_results.csv"]     # one or more result CSV files
RESULTS_DIR = REPO_ROOT / "results" / "mapping_evaluation"
OUT_DIR = RESULTS_DIR / "tables"                       # folder for the generated tables

STD_STYLE = "subscript"       # "subscript": 3.9 with a small ±0.4 below right,
                              # "inline": 3.9 ± 0.4, "none": mean only
SORT = "mean"                 # row order: "mean" (by SORT_METRIC, best first, over all families)
                              # or "config" (the order of MAPPERS + EXTRA_MAPPERS)
SORT_METRIC = "inconsistency" # key in METRICS that defines the row order of all tables
BOLD_BEST = True              # bold the best mean per column
BASELINES = ["SwtaMapper", "RandomMapper"]  # mappers drawn last, below a rule, in this order
BASELINE_COLOR_MAPPER = "RandomMapper"      # drawn in neutral grey in the plots
MAKE_PDF = True               # also compile every table to a PDF in OUT_DIR/pdf (needs pdflatex)
MAKE_PLOTS = True             # also draw line plots for every table, in RESULTS_DIR/plots
PLOT_FORMATS = ["pdf", "png"]

# Mappers shown in every table: raw name in the CSV -> display name.
MAPPERS = {
    "BottomUpkaHyParClusterFunction_KL_CONSTRAINED_BISECTION_Opt": "KaHyPar-BU + KL",
    "Feedback_BottomUpkaHyParClusterFunction_KL_CONSTRAINED_BISECTION_R5_PairKL": "Feedback (KaHyPar-BU + KL)",
    "Feedback_Random_RandomAddressAssigner_R5_PairKL": "Feedback (Random)",
    "TheoreticalBoundsMapper": "Theoretical Bounds",
    "RandomMapper": "Random",
}
# Additional mappers per family (family name as in FAMILIES): raw name -> display name.
EXTRA_MAPPERS = {
    "sWTA": {"SwtaMapper": "sWTA mapper"},
}

# Reference values per family, drawn as extra baseline rows (no seeds, so no std and not
# eligible for bold): family -> {row name: {p: {number of neurons: value}}}. Use p = None for
# families without p. Instances without a value show --.
REFERENCE_ROWS = {
    "Noisy Mosaic": {
        # analytic values from netochi/compute_noisy_upper_bound.py (epsilon = 0.1)
        "Upper bound": {0.5: {128: 0.311, 256: 0.308, 512: 0.307, 1024: 0.466, 2048: 0.465},
                        1.0: {128: 0.184, 256: 0.182, 512: 0.181, 1024: 0.303, 2048: 0.303}},
    },
}
REFERENCE_CAPTION = {
    "Mosaic": " The optimum is $0\\%$ on all instances.",
    "Noisy Mosaic": " Upper bound: expected fraction of inconsistent edges of the planted mapping "
                    "(Section~\\ref{sec:reference_values}); for $p = 1$, this value is optimal.",
    "sWTA": " The sWTA mapper uses knowledge of how the graphs were generated and serves as a "
            "reference, not as a competitor.",
}

# Instances per family, in any order (columns are sorted by p, then number of neurons).
_MOSAIC = [
    "Mosaic_128n_2R_3l_16N_0.5p", "Mosaic_256n_2R_3l_32N_0.5p", "Mosaic_512n_2R_3l_64N_0.5p",
    "Mosaic_1024n_2R_4l_64N_0.5p", "Mosaic_2048n_2R_4l_128N_0.5p",
    "Mosaic_128n_2R_3l_16N_1.0p", "Mosaic_256n_2R_3l_32N_1.0p", "Mosaic_512n_2R_3l_64N_1.0p",
    "Mosaic_1024n_2R_4l_64N_1.0p", "Mosaic_2048n_2R_4l_128N_1.0p",
]
NOISY_EPS = 0.1               # the noisy instance ids end in _<eps>eps
INSTANCES = {
    "Mosaic": _MOSAIC,
    "Noisy Mosaic": [f"Noisy_{i}_{NOISY_EPS:g}eps" for i in _MOSAIC],
    "sWTA": ["sWTA_128n_8c_16N", "sWTA_256n_8c_32N", "sWTA_512n_8c_64N",
             "sWTA_1024n_16c_64N", "sWTA_2048n_16c_128N"],
    "ER": ["ER_128n_0.15354330708661418p", "ER_256n_0.15490196078431373p",
           "ER_512n_0.15557729941291584p", "ER_1024n_0.09335288367546432p",
           "ER_2048n_0.09355153883732291p"],
}

# Graph families: family name -> (file suffix, text for the caption, extra caption sentence)
FAMILIES = {
    "Mosaic": ("mosaic", "the feasible planted graphs", ""),
    "Noisy Mosaic": ("noisy_mosaic", "the noisy planted graphs", ""),
    "sWTA": ("swta", "the sWTA graphs", ""),
    "ER": ("er", "the Erd\\H{o}s--R\\'enyi graphs", ""),
}

# Families with their own full caption (replaces caption + CAPTION_TAIL + size note).
# Placeholders: {family}, {seeds}, {size_note}.
FAMILY_CAPTION = {
    "ER": ("Fraction of inconsistent edges in \\% of the mappers on {family}: mean over {seeds} "
           "seeds, with the standard deviation as subscript. Cells are shaded by the mean (darker "
           "is better). The edge probability of each ER graph is chosen such that its expected "
           "number of edges equals that of a planted graph with $p = 0.5$ on the same hardware "
           "{size_note}"),
}

# One entry per metric. For every metric and family, a table is written to
#   OUT_DIR/mapping_<key>_<family suffix>.tex   with label  tab:mapping_<key>_<family suffix>
METRICS = {
    "inconsistency": dict(
        match="inconsisten",         # substring of the metric name in the CSV (case-insensitive)
        higher_is_better=False,
        percent=True,                # show 3.9 instead of 0.039
        mean_decimals=1,
        std_decimals=1,
        vmin=0.0, vmax=None,         # color range; None = from the data (all families)
        caption="Fraction of inconsistent edges in \\% of the mappers on {family}",
    ),
    # "time": dict(
    #     match="time",
    #     higher_is_better=False,
    #     percent=False,
    #     mean_decimals=1,
    #     std_decimals=1,
    #     vmin=0.0, vmax=None,
    #     caption="Runtime in seconds of the mappers on {family}",
    # ),
}

# Shared end of every caption ({seeds} is filled in from the data).
CAPTION_TAIL = (": mean over {seeds} seeds, with the standard deviation as subscript. Cells are "
                "shaded by the mean (darker is better).")

# Instance id patterns per family; named groups n (neurons) and optionally p, levels, core, cores.
INSTANCE_RE = {
    "Mosaic": re.compile(r"^Mosaic_(?P<n>\d+)n_\d+R_(?P<levels>\d+)l_(?P<core>\d+)N_(?P<p>[\d.]+)p$"),
    "Noisy Mosaic": re.compile(r"^Noisy_Mosaic_(?P<n>\d+)n_\d+R_(?P<levels>\d+)l_(?P<core>\d+)N"
                               r"_(?P<p>[\d.]+)p_[\d.]+eps$"),
    "sWTA": re.compile(r"^sWTA_(?P<n>\d+)n_(?P<cores>\d+)c_(?P<core>\d+)N$"),
    "ER": re.compile(r"^ER_(?P<n>\d+)n_(?P<p>[\d.eE-]+)p$"),
}
GROUP_BY_P = {"Mosaic", "Noisy Mosaic"}  # families whose columns are grouped by p

# Sequential blue ramp (light -> dark) used for the cell shading (same as the other tables).
RAMP_TEXT_MUTED = ("D6E4F5", "6B6B6B")  # std colour on dark / light cells


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def mapper_names(family):
    return {**MAPPERS, **EXTRA_MAPPERS.get(family, {})}


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)

    def key(m):
        ml = str(m).lower()
        for k, cfg in METRICS.items():
            if cfg["match"].lower() in ml:
                return k
        return None

    df["mkey"] = df["metric"].map(key)
    df = df[df["mkey"].notna()].copy()
    df["value"] = df["value"].astype(float)

    dup = df.duplicated(["mapper", "input_id", "seed", "metric"], keep=False)
    if dup.any():
        print(f"Warning: {dup.sum()} rows are repeated measurements (same mapper, input, seed and "
              f"metric); they are all averaged.", file=sys.stderr)

    parts = []
    for family, ids in INSTANCES.items():
        sub = df[df["input_id"].isin(ids) & df["mapper"].isin(mapper_names(family))].copy()
        sub["family"] = family
        parts.append(sub)
        missing = sorted(set(ids) - set(df["input_id"]))
        if missing:
            print(f"{family}: no data at all for {missing}", file=sys.stderr)
    return pd.concat(parts, ignore_index=True)


def columns(family):
    """Ordered list of column dicts (instance, n, p, levels, core, cores) of a family."""
    cols = []
    for inst in INSTANCES[family]:
        m = INSTANCE_RE[family].match(inst)
        if m is None:
            print(f"{family}: cannot parse instance '{inst}', skipped", file=sys.stderr)
            continue
        g = m.groupdict()
        cols.append(dict(instance=inst, n=int(g["n"]),
                         p=float(g["p"]) if g.get("p") else None,
                         levels=int(g["levels"]) if g.get("levels") else None,
                         core=int(g["core"]) if g.get("core") else None,
                         cores=int(g["cores"]) if g.get("cores") else None))
    group = family in GROUP_BY_P
    return sorted(cols, key=lambda c: ((c["p"] if group else 0), c["n"]))


def size_note(family, cols):
    """Caption sentence explaining the column headers, built from the instance ids."""
    if family in GROUP_BY_P:
        parts = []
        for levels in sorted({c["levels"] for c in cols}):
            group = [c for c in cols if c["levels"] == levels]
            ns = sorted({c["n"] for c in group})
            cores = sorted({c["n"] // c["core"] for c in group})
            sizes = sorted({c["core"] for c in group})
            parts.append(f"instances with {span(ns)} neurons use {levels} router levels "
                         f"({span(cores)} cores of {span(sizes)} neurons each)")
        if not parts:
            return ""
        sentence = parts[0] if len(parts) == 1 else "; ".join(parts[:-1]) + ", and " + parts[-1]
        return " " + sentence[0].upper() + sentence[1:] + "."
    if family == "ER":
        txt = ", ".join(f"$p = {c['p']:.3f}$ for {c['n']}" for c in cols)
        return f"({txt} neurons)."  # used in FAMILY_CAPTION["ER"]
    return ""


def row_order(stats, family):
    """Mappers of a family in table order; shared order across families, baseline last."""
    names = mapper_names(family)
    present = [m for m in names if m in set(stats.loc[stats["family"] == family, "mapper"])]
    if SORT == "mean":
        s = stats[stats["mkey"] == SORT_METRIC]
        # rank by the mean over the family's instances that every present mapper has, so that
        # missing instances do not distort the order
        f = s[s["family"] == family]
        common = set.intersection(*[set(f.loc[f["mapper"] == m, "instance"]) for m in present]) \
            if present else set()
        f = f[f["instance"].isin(common)] if common else f
        means = f.groupby("mapper")["mean"].mean()
        if METRICS[SORT_METRIC]["higher_is_better"]:
            means = -means
        present = sorted(present, key=lambda m: means.get(m, np.inf))
    return [m for m in present if m not in BASELINES] + [m for m in BASELINES if m in present]


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

def fmt_cell(mean, std, cfg, is_best, white):
    scale = 100 if cfg["percent"] else 1
    txt = f"{mean * scale:.{cfg['mean_decimals']}f}"
    if is_best:
        txt = f"\\textbf{{{txt}}}"
    if STD_STYLE != "none" and not np.isnan(std):
        s = f"{std * scale:.{cfg['std_decimals']}f}"
        if STD_STYLE == "subscript":
            mute = RAMP_TEXT_MUTED[0] if white else RAMP_TEXT_MUTED[1]
            txt += f"\\textsubscript{{\\textcolor[HTML]{{{mute}}}{{$\\pm${s}}}}}"
        else:
            txt += f"\\,$\\pm$\\,{s}"
    if white:
        txt = f"\\textcolor{{white}}{{{txt}}}"
    return txt


def build_table(stats, family, cols, mappers, cfg, vmin, vmax, caption, label):
    lookup = stats.set_index(["mapper", "instance"])
    names = mapper_names(family)
    scale = 100 if cfg["percent"] else 1
    ncol = len(cols)
    first = 2  # LaTeX column index of the first data column

    lines = []
    a = lines.append
    a("% Generated by make_mapping_table.py -- needs \\usepackage[table]{xcolor}, booktabs, graphicx")
    a("\\begin{table}[ht]")
    a("\\centering")
    a("\\footnotesize")
    a("\\setlength{\\tabcolsep}{3pt}")
    a("\\renewcommand{\\arraystretch}{1.25}")
    a("\\ifdefined\\mappingtablebox\\else\\newsavebox{\\mappingtablebox}\\fi")
    a("\\sbox{\\mappingtablebox}{%")
    a("\\begin{tabular}{l" + "c" * ncol + "}")
    a("\\toprule")

    if family in GROUP_BY_P:
        p_runs = runs([c["p"] for c in cols])
        a(" & " + " & ".join(f"\\multicolumn{{{l}}}{{c}}{{$p = {v:g}$}}" for v, _, l in p_runs)
          + " \\\\")
        a(" ".join(f"\\cmidrule(lr){{{first + s}-{first + s + l - 1}}}" for _, s, l in p_runs))
    else:
        a(" & " + f"\\multicolumn{{{ncol}}}{{c}}{{Number of neurons}} \\\\")
        a(f"\\cmidrule(lr){{{first}-{first + ncol - 1}}}")
    a("Mapper & " + " & ".join(str(c["n"]) for c in cols) + " \\\\")
    a("\\midrule")

    best = {}
    if BOLD_BEST:
        for c in cols:
            sub = stats.loc[stats["instance"] == c["instance"], "mean"]
            if len(sub):
                v = sub.max() if cfg["higher_is_better"] else sub.min()
                best[c["instance"]] = round(v * scale, cfg["mean_decimals"])

    def data_row(m):
        cells = [tex_escape(names.get(m, m))]
        for c in cols:
            if (m, c["instance"]) not in lookup.index:
                cells.append("--")
                continue
            r = lookup.loc[(m, c["instance"])]
            mean, std = r["mean"], r["std"]
            is_best = BOLD_BEST and round(mean * scale, cfg["mean_decimals"]) == best.get(c["instance"])
            t = 0.0 if vmax == vmin else (mean - vmin) / (vmax - vmin)
            if not cfg["higher_is_better"]:
                t = 1 - t
            color, white = shade(t)
            cells.append(f"\\cellcolor[HTML]{{{color}}}" + fmt_cell(mean, std, cfg, is_best, white))
        return " & ".join(cells) + " \\\\"

    def reference_row(name, values):
        """Reference values (e.g. an upper bound): italic, unshaded, never bold."""
        cells = [tex_escape(name)]
        for c in cols:
            v = values.get(c["p"] if family in GROUP_BY_P else None, {}).get(c["n"])
            cells.append("--" if v is None else f"\\textit{{{v * scale:.{cfg['mean_decimals']}f}}}")
        return " & ".join(cells) + " \\\\"

    # Mappers first; below a rule the reference rows, then the baseline mappers.
    main_rows = [m for m in mappers if m not in BASELINES]
    baseline_lines = ([reference_row(n, v) for n, v in REFERENCE_ROWS.get(family, {}).items()]
                      + [data_row(m) for m in mappers if m in BASELINES])
    for m in main_rows:
        a(data_row(m))
    if main_rows and baseline_lines:
        a("\\midrule")
    for line in baseline_lines:
        a(line)

    a("\\bottomrule")
    a("\\end{tabular}}%")
    a("\\ifdim\\wd\\mappingtablebox>\\linewidth")
    a("  \\resizebox{\\linewidth}{!}{\\usebox{\\mappingtablebox}}%")
    a("\\else")
    a("  \\usebox{\\mappingtablebox}%")
    a("\\fi")
    a(f"\\caption{{{caption}}}")
    a(f"\\label{{{label}}}")
    a("\\end{table}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Line plots (same design as main_evaluation_plotter_presentation.py)
# ---------------------------------------------------------------------------

# mapper -> (color, linestyle, marker, hollow marker); the label is the display name from
# MAPPERS / EXTRA_MAPPERS. Lines and legend entries are drawn in this order.
PLOT_STYLE = {
    "BottomUpkaHyParClusterFunction_KL_CONSTRAINED_BISECTION_Opt": ("#184774", "-", "o", False),
    "TheoreticalBoundsMapper": ("#E97132", "--", "^", True),
    "Feedback_Random_RandomAddressAssigner_R5_PairKL": ("#196B24", "-", "s", False),
    "Feedback_BottomUpkaHyParClusterFunction_KL_CONSTRAINED_BISECTION_R5_PairKL": ("#4EA72E", "--", "s", True),
    "SwtaMapper": ("#1F1F1F", ":", "_", False),
    "RandomMapper": ("#A6A6A6", "-", "D", False),
}
FALLBACK_STYLE = ("#7F7F7F", "-.", "v", True)       # mappers not listed in PLOT_STYLE
REFERENCE_STYLE = ("#1F1F1F", ":", "_")             # reference rows, e.g. the upper bound
REFERENCE_PLOT_LABEL = {"Upper bound": "Upper bound on optimum"}
PLOT_YLIM = {"inconsistency": (0, 0.9)}             # per METRICS key, in data units; None = auto
PLOT_YLABEL = {"inconsistency": "Inconsistencies", "time": "Runtime in seconds"}
LEGEND_NCOL = 3
PLOT_RC = {
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#E3E3E3",
    "axes.edgecolor": "#BFBFBF",
    "axes.labelcolor": "#404040",
    "xtick.color": "#404040",
    "ytick.color": "#404040",
}


def plot_lines(stats, family, cols, mappers, mkey, cfg, name, out_dir):
    """One line plot per p (or one plot for sWTA / ER): x = number of neurons (evenly spaced),
    y = metric, one line per mapper (mean over seeds, error bars = +/- 1 std, clipped to
    [0, 1] for fractions). Returns the written files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    names = mapper_names(family)
    col_of = {c["instance"]: c for c in cols}
    data = stats.assign(n=stats["instance"].map(lambda i: col_of[i]["n"]),
                        p=stats["instance"].map(lambda i: col_of[i]["p"] if family in GROUP_BY_P else None))
    order = [m for m in PLOT_STYLE if m in mappers] + [m for m in mappers if m not in PLOT_STYLE]
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    groups = sorted(data["p"].dropna().unique()) if family in GROUP_BY_P else [None]
    # ER: show the edge probability below the number of neurons
    p_of_n = {c["n"]: c["p"] for c in cols} if family == "ER" else {}

    for p in groups:
        d = data if p is None else data[data["p"] == p]
        sizes = sorted(d["n"].unique())
        xpos = {n: i for i, n in enumerate(sizes)}  # evenly spaced = log2 scale for 128..2048
        with plt.rc_context(PLOT_RC):
            fig, ax = plt.subplots(figsize=(8, 4.8))
            for m in order:
                dm = d[d["mapper"] == m].sort_values("n")
                if dm.empty:
                    continue
                color, ls, marker, hollow = PLOT_STYLE.get(m, FALLBACK_STYLE)
                x = [xpos[n] for n in dm["n"]]
                y = dm["mean"].to_numpy(float)
                std = dm["std"].fillna(0).to_numpy(float)
                lo, hi = y - std, y + std
                if cfg["percent"]:
                    lo, hi = np.clip(lo, 0, None), np.clip(hi, None, 1)
                ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=color, elinewidth=1.5,
                            capsize=4, capthick=1.5, zorder=1)
                ax.plot(x, y, label=names.get(m, m), color=color, linestyle=ls, linewidth=2.25,
                        marker=marker, markersize=8, markeredgewidth=1.5,
                        markerfacecolor="white" if hollow else color, markeredgecolor=color, zorder=2)
            for ref_name, values in REFERENCE_ROWS.get(family, {}).items():
                ref = values.get(p, {})
                xs = [n for n in sizes if n in ref]
                if xs:
                    color, ls, marker = REFERENCE_STYLE
                    ax.plot([xpos[n] for n in xs], [ref[n] for n in xs], color=color, linestyle=ls,
                            linewidth=2, marker=marker, markersize=14, markeredgewidth=2,
                            label=REFERENCE_PLOT_LABEL.get(ref_name, ref_name), zorder=1)
            ax.set_xticks(range(len(sizes)))
            ax.set_xticklabels([f"{n}\np = {p_of_n[n]:.3f}" if n in p_of_n else str(n) for n in sizes])
            ax.set_xlabel("Number of neurons")
            ax.set_ylabel(PLOT_YLABEL.get(mkey, mkey))
            if PLOT_YLIM.get(mkey):
                ax.set_ylim(*PLOT_YLIM[mkey])
            else:
                ax.set_ylim(bottom=0)
            if cfg["percent"]:
                ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=LEGEND_NCOL, frameon=False)
            stem = name if p is None else f"{name}_p{p:g}"
            for ext in PLOT_FORMATS:
                out = out_dir / f"{stem}.{ext}"
                fig.savefig(out, dpi=200, bbox_inches="tight")
                written.append(out)
                print(f"wrote {out}")
            plt.close(fig)
    return written

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    df = load(CSV_FILES)
    if df.empty:
        sys.exit("No rows for the configured mappers, instances and metrics.")
    stats = (df.groupby(["mkey", "family", "mapper", "input_id"])["value"]
             .agg(mean="mean", std="std", count="count").reset_index()
             .rename(columns={"input_id": "instance"}))
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for mkey, cfg in METRICS.items():
        m_stats = stats[stats["mkey"] == mkey]
        if m_stats.empty:
            print(f"no data for metric '{mkey}', skipped")
            continue
        vmin = m_stats["mean"].min() if cfg["vmin"] is None else cfg["vmin"]
        vmax = m_stats["mean"].max() if cfg["vmax"] is None else cfg["vmax"]
        scale = 100 if cfg["percent"] else 1

        for family, (suffix, family_text, extra) in FAMILIES.items():
            f_stats = m_stats[m_stats["family"] == family]
            if f_stats.empty:
                print(f"no {family} data for metric '{mkey}', skipped")
                continue
            cols = [c for c in columns(family) if c["instance"] in set(f_stats["instance"])]
            mappers = row_order(stats, family)
            for m in mapper_names(family):
                if m not in mappers:
                    print(f"{family}: no data for mapper '{m}', row left out", file=sys.stderr)
            seeds = sorted(f_stats["count"].unique().tolist())
            seed_txt = str(seeds[0]) if len(seeds) == 1 else f"{seeds[0]}--{seeds[-1]}"
            if family in FAMILY_CAPTION:
                caption = FAMILY_CAPTION[family].format(family=family_text, seeds=seed_txt,
                                                        size_note=size_note(family, cols))
            else:
                caption = (cfg["caption"].format(family=family_text)
                           + CAPTION_TAIL.format(seeds=seed_txt) + size_note(family, cols) + extra
                           + REFERENCE_CAPTION.get(family, ""))
            name = f"mapping_{mkey}_{suffix}"
            tex = build_table(f_stats, family, cols, mappers, cfg, vmin, vmax, caption, f"tab:{name}")
            out = out_dir / f"{name}.tex"
            out.write_text(tex)
            written.append(out)
            print(f"wrote {out}: {len(mappers)} mappers x {len(cols)} instances, seeds per cell: {seeds}")
            if MAKE_PLOTS:
                plot_lines(f_stats, family, cols, mappers, mkey, cfg, name, RESULTS_DIR / "plots")

    if MAKE_PDF and written:
        try:
            from netochi.result_processing.tex_tables_to_pdf import tables_to_pdf
        except ImportError:
            from tex_tables_to_pdf import tables_to_pdf
        tables_to_pdf(written)


if __name__ == "__main__":
    main()
