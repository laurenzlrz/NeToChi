#!/usr/bin/env python3
"""
Compiles generated LaTeX tables (e.g. from make_clustering_table.py or make_local_address_table.py)
into one small PDF per table, so they can be looked at without a LaTeX document.

Each table is wrapped in a standalone document with the packages the tables need
([table]xcolor, booktabs, graphicx, caption) and compiled with pdflatex. The table is set at
TEXT_WIDTH, so a table that is too wide is shrunk exactly as it would be in a document with that
text width. The caption is included. PDFs are written to a "pdf" folder next to the .tex files.

Needs pdflatex (e.g. from MacTeX / TeX Live) on the PATH.

Usage:
    python -m netochi.result_processing.tex_tables_to_pdf results/clustering_evaluation/tables
    python -m netochi.result_processing.tex_tables_to_pdf some_table.tex other_table.tex
or from Python:
    from netochi.result_processing.tex_tables_to_pdf import tables_to_pdf
    tables_to_pdf([Path("table.tex")])
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, List

TEXT_WIDTH = "15cm"    # text width of your document; wider tables are shrunk to it

WRAPPER = r"""\documentclass[border=8pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[table]{xcolor}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{caption}
\makeatletter
%% A float cannot live in a standalone document: turn the table environment into a fixed-width
%% box that still accepts \caption.
\renewenvironment{table}[1][]{\def\@captype{table}\begin{minipage}{%(width)s}\centering}{\end{minipage}}
\makeatother
\begin{document}
\input{%(table)s}
\end{document}
"""


def find_pdflatex() -> str:
    exe = shutil.which("pdflatex") or (
        "/Library/TeX/texbin/pdflatex" if Path("/Library/TeX/texbin/pdflatex").exists() else None)
    if exe is None:
        raise FileNotFoundError("pdflatex not found - install MacTeX / TeX Live or add it to the PATH.")
    return exe


def tables_to_pdf(tex_files: Iterable[Path], out_dir: Path | None = None) -> List[Path]:
    """Compiles each table to <out_dir or its folder/pdf>/<name>.pdf; returns the written PDFs.
    A table that fails to compile is reported and skipped."""
    pdflatex = find_pdflatex()
    written = []
    for tex in tex_files:
        tex = Path(tex).resolve()
        target_dir = Path(out_dir) if out_dir else tex.parent / "pdf"
        target_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            wrapper = Path(tmp) / f"{tex.stem}.tex"
            # \input needs forward slashes and no spaces in the path; copy the table next to the wrapper
            shutil.copy(tex, Path(tmp) / "table_body.tex")
            wrapper.write_text(WRAPPER % {"width": TEXT_WIDTH, "table": "table_body"})
            proc = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", wrapper.name],
                                  cwd=tmp, capture_output=True, text=True)
            pdf = wrapper.with_suffix(".pdf")
            if proc.returncode != 0 or not pdf.exists():
                errors = [line for line in proc.stdout.splitlines() if line.startswith("!")]
                print(f"pdflatex failed for {tex.name}: {' | '.join(errors) or 'see log'}", file=sys.stderr)
                continue
            out = target_dir / pdf.name
            shutil.copy(pdf, out)
            written.append(out)
            print(f"wrote {out}")
    return written


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    files: List[Path] = []
    for arg in sys.argv[1:]:
        path = Path(arg)
        files += sorted(path.glob("*.tex")) if path.is_dir() else [path]
    if not files:
        sys.exit("No .tex files found.")
    tables_to_pdf(files)


if __name__ == "__main__":
    main()
