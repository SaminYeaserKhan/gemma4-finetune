"""Build paper/Paper_IEEE_revised.docx from paper/main.tex.

    latexmk -pdf main.tex                      (inside paper/, for main.aux)
    python scripts/build_paper_docx.py --csl ieee.csl

The LaTeX is the source of truth; this makes a two-column Word copy that opens in
Google Docs. Needs pandoc, pdflatex, pdftoppm, python-docx, and the IEEE citation
style from github.com/citation-style-language/styles (ieee.csl).
"""

from __future__ import annotations

import argparse
import copy
import re
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PAPER = Path(__file__).resolve().parent.parent / "paper"
FIGS = PAPER / "figures"
COLUMN, PAGE = 3.4, 7.05
ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def run(*cmd, cwd=None, env=None):
    subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, check=True,
                   stdout=subprocess.DEVNULL)


def render_figures(tmp: Path, algorithm: str) -> None:
    """Every figure as PNG: Word cannot hold TikZ, and embeds PDF badly."""
    import os
    env = {**os.environ, "TEXINPUTS": f".:{PAPER}:"}
    bodies = {n: rf"\input{{figures/{n}}}" for n in ("fig_architecture", "fig_gate", "fig_flow")}
    bodies["algorithm"] = rf"\begin{{minipage}}{{3.45in}}\footnotesize {algorithm}\end{{minipage}}"
    for name, body in bodies.items():
        (tmp / f"{name}.tex").write_text(
            "\\documentclass[border=1pt]{standalone}\n\\usepackage{times,amsmath,amssymb}\n"
            "\\usepackage[noend]{algpseudocode}\n\\algrenewcommand\\algorithmicrequire{\\textbf{Input:}}\n"
            "\\algrenewcommand\\algorithmicensure{\\textbf{Output:}}\n"
            "\\algrenewcommand\\algorithmicindent{1em}\n\\input{figures/preamble}\n"
            f"\\begin{{document}}{body}\\end{{document}}", encoding="utf-8")
        run("pdflatex", "-interaction=nonstopmode", f"{name}.tex", cwd=tmp, env=env)
        run("pdftoppm", "-r", 400, "-png", "-singlefile", f"{name}.pdf", name, cwd=tmp)
    for name in ("fig_verifiers", "fig_cost", "fig_latency"):
        run("pdftoppm", "-r", 400, "-png", "-singlefile", FIGS / f"{name}.pdf", tmp / name)


def simplify(tex: str, aux: str) -> tuple[str, str]:
    """Reduce main.tex to what pandoc reads: resolve references, name figures."""
    labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{(.*?)\}\{\d+\}", aux))
    labels = {k: re.sub(r"\\mbox \{(.*?)\}|[{}]|\\unhbox \\voidb@x ", r"\1", v) for k, v in labels.items()}
    tex = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({labels[m[1]]})", tex)
    tex = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m[1]], tex)
    algorithm = re.search(r"\\begin\{algorithmic\}.*?\\end\{algorithmic\}", tex, re.S)[0]
    algorithm = re.sub(r"\\label\{[^}]+\}", "", algorithm)
    title = re.search(r"\\begin\{algorithm\}.*?\\caption\{(.*?)\}\n", tex, re.S)[1]
    tex = re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}",
                 lambda _: "\\begin{figure}\\includegraphics{algorithm.png}"
                           f"\\caption{{ALGO {title}}}\\end{{figure}}", tex, flags=re.S)
    tex = re.sub(r"(?:\\resizebox\{\\columnwidth\}\{!\}\{)?\\input\{figures/(fig_\w+)\}\}?",
                 r"\\includegraphics{\1.png}", tex)
    tex = re.sub(r"\\includegraphics\[[^\]]*\]\{(fig_\w+)\.pdf\}", r"\\includegraphics{\1.png}", tex)
    tex = tex.replace("figure*", "figure").replace(r"\input{figures/preamble}", "")
    tex = re.sub(r"\\textcolor\{\w+\}\{\\ding\{51\}\}", "✓", tex)
    tex = re.sub(r"\\textcolor\{\w+\}\{\\ding\{55\}\}", "✗", tex)
    tex = re.sub(r"\\shortstack\[r\]\{(.*?)\\\\(.*?)\}", r"\1 \2", tex)
    tex = re.sub(r"\\(cmidrule)\([^)]*\)\{[^}]*\}", "", tex)
    tex = re.sub(r"\\begin\{equation\}(.*?)\\label\{([^}]+)\}\s*\\end\{equation\}",
                 lambda m: f"\\[{m[1].strip()} \\qquad ({labels[m[2]]})\\]", tex, flags=re.S)
    tex = re.sub(r"\$\\mathbf\{\+(\d+)\}\$", r"\\textbf{+\1}", tex)
    tex = re.sub(r"\$([+-])([\d.]+)\$", lambda m: m[1].replace("-", "\u2212") + m[2], tex)
    tex = tex.replace(r"\bstctlcite{IEEEexample:BSTcontrol}", "")
    return tex, algorithm


# Inline math becomes ordinary italic text, which survives a trip through Google Docs;
# only the two displayed equations stay equation objects.
MATH_FILTER = """
function Math(el)
  if el.mathtype ~= "InlineMath" then return nil end
  local html = pandoc.write(pandoc.Pandoc({pandoc.Para({el})}), "html", {html_math_method = "plain"})
  return pandoc.read(html, "html").blocks[1].content
end
"""


def set_columns(sect, count: int) -> None:
    cols = sect.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect.append(cols)
    for key in list(cols.attrib):
        del cols.attrib[key]
    cols.set(qn("w:num"), str(count))
    cols.set(qn("w:space"), "288")


def end_section_after(paragraph, base, count: int) -> None:
    """Close a continuous section with `count` columns at this paragraph."""
    sect = copy.deepcopy(base)
    kind = sect.find(qn("w:type"))
    if kind is None:
        kind = OxmlElement("w:type")
        sect.insert(0, kind)
    kind.set(qn("w:val"), "continuous")
    set_columns(sect, count)
    paragraph._p.get_or_add_pPr().append(sect)


def fmt(p, size, align=None, before=0, after=0, indent=None, bold=None, italic=None, caps=None):
    f = p.paragraph_format
    f.space_before, f.space_after, f.line_spacing = Pt(before), Pt(after), 1.0
    f.first_line_indent = Inches(indent) if indent is not None else None
    if align is not None:
        p.alignment = align
    for r in p.runs:
        r.font.size, r.font.color.rgb = Pt(size), RGBColor(0, 0, 0)
        if r.font.name != "Courier New":
            r.font.name = "Times New Roman"
            r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")
        for attr, value in (("bold", bold), ("italic", italic), ("small_caps", caps)):
            if value is not None:
                setattr(r.font, attr, value)


def prefix(p, text, **style):
    """Insert a run at the start of a paragraph."""
    r = p.add_run(text)
    for key, value in style.items():
        setattr(r.font, key, value)
    first = p._p.find(qn("w:r"))
    first.addprevious(r._r)


def rule(table) -> None:
    """IEEE table rules: top, below header, bottom. No vertical lines."""
    pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        e = OxmlElement(f"w:{edge}")
        for k, v in (("val", "single"), ("sz", "8"), ("color", "000000")):
            e.set(qn(f"w:{k}"), v)
        borders.append(e)
    pr.append(borders)


def fit_table(table, width: float) -> None:
    """Fix the table to the column width, sharing it by the longest text in each column."""
    grid = table._tbl.tblGrid.findall(qn("w:gridCol"))
    need = [3] * len(grid)
    for row in table._tbl.tr_lst:
        at = 0
        for tc in row.tc_lst:
            span = tc.grid_span
            if span == 1:
                need[at] = max(need[at], len("".join(t.text or "" for t in tc.iter(qn("w:t")))) + 1.5)
            at += span
    share = [int(width * 1440 * n / sum(need)) for n in need]
    pr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout", "w:tblCellMar"):
        for old in pr.findall(qn(tag)):
            pr.remove(old)
    size = OxmlElement("w:tblW")
    size.set(qn("w:w"), str(sum(share))); size.set(qn("w:type"), "dxa")
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
    margin = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "30"); e.set(qn("w:type"), "dxa"); margin.append(e)
    for e in (size, layout, margin):
        pr.append(e)
    for col, w in zip(grid, share):
        col.set(qn("w:w"), str(w))
    for row in table._tbl.tr_lst:
        at = 0
        for tc in row.tc_lst:
            tc.width = Inches(sum(share[at:at + tc.grid_span]) / 1440)
            at += tc.grid_span


def style_document(doc: Document, authors: str, affiliation: list[str], abstract, keywords) -> None:
    C, J = WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.JUSTIFY
    base = doc.sections[0]
    base.page_width, base.page_height = Inches(8.5), Inches(11)
    base.top_margin, base.bottom_margin = Inches(0.75), Inches(1.0)
    base.left_margin = base.right_margin = Inches(0.7)
    sect = doc.element.body.sectPr
    set_columns(sect, 2)
    template = copy.deepcopy(sect)

    h1 = h2 = figure = table_no = 0
    refs = False
    for p in list(doc.paragraphs):
        style, text = p.style.name, p.text
        has_image = bool(p._p.findall(".//" + qn("w:drawing")))
        if style == "Title":
            fmt(p, 24, C, after=8, bold=False)
        elif style == "Heading 1":
            if text == "References":
                refs, label = True, ""
            else:
                h1, h2, label = h1 + 1, 0, f"{ROMAN[h1 + 1]}. "
            prefix(p, label)
            fmt(p, 10, C, before=9, after=4, bold=False, caps=True)
        elif style == "Heading 2":
            h2 += 1
            prefix(p, f"{chr(64 + h2)}. ")
            fmt(p, 10, before=7, after=3, bold=False, italic=True)
        elif has_image:
            fmt(p, 10, C, before=6, after=2, indent=0)
            p.paragraph_format.keep_with_next = True
        elif style == "Image Caption":
            if text.startswith("ALGO "):
                p.runs[0].text = p.runs[0].text.replace("ALGO ", "", 1)
                prefix(p, "Algorithm 1. ", bold=True)
            else:
                figure += 1
                prefix(p, f"Fig. {figure}. ")
            fmt(p, 8, J, after=8, italic=False)
        elif style == "Table Caption":
            table_no += 1
            prefix(p, f"TABLE {ROMAN[table_no]}. ")
            fmt(p, 8, C, before=6, after=3, italic=False)
            p.paragraph_format.keep_with_next = True
        elif style == "Bibliography" or refs:
            fmt(p, 8, J, after=1)
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.25)
        elif p._p.pPr is not None and p._p.pPr.numPr is not None:
            fmt(p, 10, J, after=2)
        else:
            fmt(p, 10, J, after=0, indent=0.14)

    for table in doc.tables:
        rule(table)
        fit_table(table, COLUMN)
        table.alignment = 1
        for i, row in enumerate(table.rows):
            for cell in row.cells:
                for p in cell.paragraphs:
                    fmt(p, 7.5, before=1, after=1)

        after = table._tbl.getnext()
        for p in doc.paragraphs:
            if p._p is after and not p.paragraph_format.space_before:
                p.paragraph_format.space_before = Pt(6)

    # Images: column width, or page width for the data-flow figure.
    wide = None
    for p in doc.paragraphs:
        for extent in p._p.iter(qn("wp:extent")):
            descr = next(p._p.iter(qn("pic:cNvPr"))).get("descr", "") + next(
                p._p.iter(qn("pic:cNvPr"))).get("name", "")
            blip = next(p._p.iter(qn("a:blip"))).get(qn("r:embed"))
            image = doc.part.related_parts[blip].image
            width = COLUMN
            if image.px_width > 2200:
                width, wide = PAGE, p
            cx, cy = int(Inches(width)), int(Inches(width) * image.px_height / image.px_width)
            for node in [extent, *p._p.iter(qn("a:ext"))]:
                if node.get("cx"):
                    node.set("cx", str(cx)); node.set("cy", str(cy))

    # Front matter, then the switch to two columns.
    title = next(p for p in doc.paragraphs if p.style.name == "Title")
    anchor = title
    for i, line in enumerate([authors, *affiliation]):
        q = copy.deepcopy(title._p)
        anchor._p.addnext(q)
        new = [p for p in doc.paragraphs if p._p is q][0]
        for r in new.runs[1:]:
            r._r.getparent().remove(r._r)
        for br in new.runs[0]._r.findall(qn("w:br")):
            new.runs[0]._r.remove(br)
        new.runs[0].text = line
        new.style = doc.styles["Normal"]
        fmt(new, 11 if i == 0 else 10, C, after=2 if i < len(affiliation) else 10, bold=False, italic=i in (1, 2))
        anchor = new
    end_section_after(anchor, template, 1)
    for label, text in (("Index Terms", keywords), ("Abstract", abstract)):
        p = doc.add_paragraph()
        p.add_run(f"{label}—").italic = True
        p.add_run(text)
        fmt(p, 9, J, after=4, indent=0.14, bold=True)
        anchor._p.addnext(p._p)

    # Full-width figure sits in its own one-column section.
    if wide is not None:
        body = [p for p in doc.paragraphs]
        at = next(i for i, p in enumerate(body) if p._p is wide._p)
        end_section_after(body[at - 1], template, 2)
        end_section_after(body[at + 1], template, 1)
    kind = sect.find(qn("w:type"))
    if kind is None:
        kind = OxmlElement("w:type"); sect.insert(0, kind)
    kind.set(qn("w:val"), "continuous")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csl", required=True)
    parser.add_argument("--aux", default=str(PAPER / "main.aux"))
    parser.add_argument("--output", default=str(PAPER / "Paper_IEEE_revised.docx"))
    args = parser.parse_args()

    source = (PAPER / "main.tex").read_text(encoding="utf-8")
    tex, algorithm = simplify(source, Path(args.aux).read_text(encoding="utf-8"))
    plain = lambda s: subprocess.run(["pandoc", "-f", "latex", "-t", "plain", "--wrap=none"], input=s,
                                     capture_output=True, text=True, check=True).stdout.strip()
    abstract = plain(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)[1])
    keywords = plain(re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, re.S)[1])
    authors = re.search(r"\\IEEEauthorblockN\{(.*?)\}", source, re.S)[1]
    block = re.search(r"\\IEEEauthorblockA\{(.*?)\}\n\}", source, re.S)[1]
    affiliation = [re.sub(r"\\textit\{(.*?)\}", r"\1", x).strip() for x in block.split("\\\\")]
    tex = re.sub(r"\\author\{.*?\n\}\n", "", tex, flags=re.S)
    tex = re.sub(r"\\begin\{abstract\}.*?\\end\{IEEEkeywords\}", "", tex, flags=re.S)
    tex = tex.replace("\\bibliographystyle{IEEEtran}\n\\bibliography{references}", "\\section{References}")

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        render_figures(tmp, algorithm)
        (tmp / "main.tex").write_text(tex, encoding="utf-8")
        bib = (PAPER / "references.bib").read_text(encoding="utf-8")
        bib = re.sub(r"@IEEEtranBSTCTL\{.*?\n\}\n", "", bib, flags=re.S)
        (tmp / "math.lua").write_text(MATH_FILTER, encoding="utf-8")
        (tmp / "refs.bib").write_text(bib, encoding="utf-8")
        run("pandoc", "main.tex", "--lua-filter", "math.lua", "--citeproc", "--bibliography", "refs.bib", "--csl",
            Path(args.csl).resolve(), "-o", "raw.docx", cwd=tmp)
        doc = Document(tmp / "raw.docx")
        style_document(doc, authors, affiliation, abstract, keywords)
        doc.save(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
