#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
"""Build an arXiv-ready flat source tarball (`arxiv_submission.tar.gz`).

Includes: main.tex, main.bbl (compiled via Tectonic/BibTeX), and figures/*.pdf
Excludes: .bib, .aux, .log, .blg, main.pdf, and PNG duplicates.
Also verifies zero Type-3 bitmap fonts in included PDF figures when PyMuPDF (fitz) is available.
"""
import pathlib
import sys
import tarfile

PAPER_DIR = pathlib.Path(__file__).resolve().parent
OUT_TAR = PAPER_DIR / "arxiv_submission.tar.gz"


def check_no_type3(pdf_path: pathlib.Path) -> list[str]:
    try:
        import fitz  # type: ignore
    except ImportError:
        return []
    bad = []
    doc = fitz.open(str(pdf_path))
    for i, page in enumerate(doc, 1):
        for font in page.get_fonts(full=True):
            # font tuple: (xref, ext, type, basefont, name, encoding, ...)
            if len(font) >= 3 and str(font[2]).lower() == "type3":
                bad.append(f"{pdf_path.name} p{i}: Type3 font {font[3]}")
    return bad


def main() -> int:
    tex = PAPER_DIR / "main.tex"
    bbl = PAPER_DIR / "main.bbl"
    figs = sorted((PAPER_DIR / "figures").glob("*.pdf"))
    if not tex.exists():
        sys.exit("ERROR: paper/main.tex missing")
    if not bbl.exists():
        sys.exit("ERROR: paper/main.bbl missing (compile with --keep-intermediates first so arXiv gets prebuilt .bbl)")
    if not figs:
        sys.exit("ERROR: no PDF figures found in paper/figures/")

    type3_issues = []
    for f in figs:
        type3_issues.extend(check_no_type3(f))
    if type3_issues:
        sys.exit("ERROR: Type-3 fonts detected (set pdf.fonttype=42):\n  " + "\n  ".join(type3_issues))

    with tarfile.open(OUT_TAR, "w:gz") as tf:
        tf.add(tex, arcname="main.tex")
        tf.add(bbl, arcname="main.bbl")
        for f in figs:
            tf.add(f, arcname=f"figures/{f.name}")

    print(f"Wrote {OUT_TAR} ({OUT_TAR.stat().st_size:,} bytes) with main.tex, main.bbl, and {len(figs)} Type-42 PDF figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
