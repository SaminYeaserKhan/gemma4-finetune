# The IEEE paper

**The paper being written is in [`draft/`](draft/)**: the team's own text in LaTeX, with
review notes in `draft/REVISION_GUIDE.md` and Canva templates for the diagrams.

Everything below describes the files in this folder, which are a complete AI-drafted
revision kept as a **reference**. It is not the submission.

```
paper/
  main.tex                  the reference version (IEEEtran, two-column)
  references.bib            the bibliography
  Paper_IEEE_revised.pdf    compiled from main.tex
  Paper_IEEE_revised.docx   the same text for Word / Google Docs
  figures/
    preamble.tex            colours and packages for the diagrams
    fig_architecture.tex    Fig. 1  on the device / external / what crosses between
    fig_gate.tex            Fig. 2  the ranking the gate produces
    fig_flow.tex            Fig. 3  all 1,319 questions, with correct and incorrect counts
    fig_verifiers.pdf       Fig. 4  recall, false-rejection rate, precision
    fig_cost.pdf            Fig. 5  accuracy against external tokens
    fig_latency.pdf         Fig. 6  latency breakdown
```

## Overleaf

**New Project -> Upload Project** with a zip of this folder. Compiler pdfLaTeX, main
document `main.tex`. IEEEtran and TikZ ship with Overleaf.

## Google Docs

Upload `Paper_IEEE_revised.docx` to Drive and open it with Google Docs. The figures and
Algorithm 1 are images there; edit their sources here. If the text is edited in Docs,
copy the change back into `main.tex`, or the two versions will drift apart.

## Changing a figure

Figs. 1-3 are drawn by hand in TikZ. Every count in Fig. 3 is printed by the script below;
do not round them. Figs. 4-6 are generated from the result files, never edited:

```powershell
python experiments/plot_paper_figures.py
```

## Rebuilding

```powershell
cd paper; latexmk -pdf main.tex; cd ..
python scripts/build_paper_docx.py --csl ieee.csl
```

`ieee.csl` is the IEEE style from https://github.com/citation-style-language/styles.
