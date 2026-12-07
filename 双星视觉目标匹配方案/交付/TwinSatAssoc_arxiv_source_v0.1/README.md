# TwinSatAssoc manuscript

English research draft, 3 November 2026. The main document is `main.tex`.
The project uses the standard LaTeX `article` class and PDF figures.

## Build

With a LaTeX installation containing the packages imported by `main.tex`:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

Without latexmk, run from the source directory:

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The source archive includes `main.bbl`, the BibTeX bibliography source, and
all four PDF figures. It excludes dataset images, temporary compilation files,
and inspection renders. Local compilation has been checked with TeX Live 2025.
Compilation on the arXiv service and acceptance by its moderators have not been tested.

## Scope and pending metadata

The manuscript describes the existing `4.0.0-research` synthetic dataset.
It distinguishes assumed camera/radiometric parameters from real-device validation,
algorithm input from evaluator truth, and end-to-end results from oracle diagnostics.
No new baseline experiment was run during manuscript formatting.

Author: Chengxi Zhang, Jiangnan University. Contact: dongfangxy@163.com.
Before submission, complete the repository, archive/DOI, licenses, contributions,
declarations, and acknowledgements.
The paper retains these placeholders because the corresponding facts are unconfirmed.
Public distribution of this manuscript does not grant a license to the dataset or code.

The current evaluation has ten test orbit families. Family-level uncertainty intervals,
stronger association baselines, and external physical validation remain research work;
the paper states these limits rather than inventing missing results.

## Figures and checks

`build_assets.py` reads the adjacent frozen dataset directory to regenerate the
four English figures. The PDF figures are already included, so this script and the
dataset are unnecessary for compiling the paper.

`build/package_and_check.py` creates the source archive and records content hashes
and a small audit of headline dataset and baseline numbers. Its report is an integrity
check, not an independent rerun of image generation or the association experiments.
The latest title-page inspection render is kept at `build/author_update_page1.png`.
Earlier inspection renders and temporary compilation files were removed during cleanup.
