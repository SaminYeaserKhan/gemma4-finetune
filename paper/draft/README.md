# Working draft

```
main.tex              setup, title, authors; the \fix{...} tags are defined here
sections/             one file per section, in the team's own words
REVISION_GUIDE.md     what each red tag means, and suggested segments
references.bib        corrected bibliography
figures/              the images the paper uses
canva_templates/      editable diagrams to import into Canva
```

**Overleaf:** zip this folder, then New Project -> Upload Project. Compiler pdfLaTeX.

## Diagrams: Canva round trip

1. In Canva, upload a file from `canva_templates/` and open it as a design. Each box, label and
   arrow is a separate object. Check the fonts and arrows after importing.
2. Edit. The page is twice the printed size, so keep text at 14 pt or larger.
   **Do not change the page size**, and do not change the counts in Fig. 3.
3. Share -> Download -> **PDF Print**, without crop marks. PDF stays sharp in print. If you need an
   image, use PNG at the largest size.
4. Save it in `figures/` under the same name. Nothing in the LaTeX has to change.

| Template | Save as | Printed width |
|---|---|---|
| `fig1_architecture.pptx` | `fig1_architecture.pdf` | one column |
| `fig2_gate.pptx` | `fig2_gate.pdf` | one column |
| `fig3_flow.pptx` | `fig3_flow.pdf` | full page |

If you export PNG, delete the PDF of the same name, because LaTeX picks the PDF first.

The three charts (`fig_verifiers`, `fig_cost`, `fig_latency`) are drawn from the result files by
`experiments/plot_paper_figures.py`. Change them there and not in Canva, so the bars stay exact.
