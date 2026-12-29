"""Editable templates for the three diagrams, as PowerPoint files that Canva can import.

    python scripts/build_canva_templates.py

Each file is one page at twice the printed size, so 16 pt here prints as 8 pt.
Every box, label and arrow is a separate object. The counts in Fig. 3 come from
experiments/plot_paper_figures.py and must stay exact.
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent.parent / "paper" / "draft" / "canva_templates"
BLUE, BLUE_FILL, ORANGE, ORANGE_FILL = "1F5FAE", "EAF2FC", "C8500F", "FEF1E8"
INK, GREEN, RED, WHITE = "222222", "0B6B1C", "B3261E", "FFFFFF"
rgb = RGBColor.from_string


class Page:
    def __init__(self, width, height):
        self.deck = Presentation()
        self.deck.slide_width, self.deck.slide_height = Inches(width), Inches(height)
        self.slide = self.deck.slides.add_slide(self.deck.slide_layouts[6])

    def _write(self, shape, lines, size, color, align):
        frame = shape.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        frame.margin_left = frame.margin_right = Inches(0.05)
        frame.margin_top = frame.margin_bottom = Inches(0.02)
        for i, line in enumerate(lines):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.alignment = align
            for text, bold, tint in ([line] if isinstance(line, tuple) else line):
                r = p.add_run()
                r.text, r.font.bold, r.font.size, r.font.name = text, bold, Pt(size), "Arial"
                r.font.color.rgb = rgb(tint or color)

    def box(self, name, x, y, w, h, lines, line=BLUE, fill=WHITE, size=16, color=INK,
            dashed=False, square=False, align=PP_ALIGN.CENTER):
        kind = MSO_SHAPE.RECTANGLE if square else MSO_SHAPE.ROUNDED_RECTANGLE
        s = self.slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
        if not square:
            s.adjustments[0] = min(0.12, 0.08 / min(w, h))
        s.name, s.shadow.inherit = name, False
        s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
        s.line.color.rgb, s.line.width = rgb(line), Pt(1.75)
        if dashed:
            s.line.dash_style = MSO_LINE.DASH
        self._write(s, lines, size, color, align)
        return s

    def text(self, name, x, y, w, h, lines, size=14, color=INK, align=PP_ALIGN.CENTER):
        s = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        s.name = name
        self._write(s, lines, size, color, align)

    def line(self, name, *points, color="444444", width=1.75, head=True):
        """Straight segments through the points; the last one carries the arrowhead."""
        for i, (a, b) in enumerate(zip(points, points[1:])):
            c = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, *(Inches(v) for v in (*a, *b)))
            c.name = f"{name} {i + 1}"
            c.line.color.rgb, c.line.width = rgb(color), Pt(width)
            if head and i == len(points) - 2:
                ln = c.line._get_or_add_ln()
                ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))

    def save(self, name):
        for ref in self.slide._element.iter(qn("a:effectRef")):
            ref.set("idx", "0")  # the default theme puts a shadow on everything
        self.deck.save(OUT / name)
        print(f"wrote paper/draft/canva_templates/{name}")


B = lambda t, c=None: (t, True, c)
N = lambda t, c=None: (t, False, c)
counts = lambda ok, bad: [N(f"✓ {ok}", GREEN), N("   "), N(f"✗ {bad}", RED)]


def architecture():
    p = Page(7.0, 4.7)
    p.box("Device zone", 0.05, 0.05, 6.9, 2.55, [], fill=BLUE_FILL)
    p.text("Device label", 0.12, 0.08, 2.6, 0.32, [B("ON THE DEVICE", BLUE)], align=PP_ALIGN.LEFT)
    p.box("External zone", 0.05, 3.3, 6.9, 1.35, [], line=ORANGE, fill=ORANGE_FILL, dashed=True)
    p.text("External label", 0.12, 3.32, 2.6, 0.32, [B("EXTERNAL", ORANGE)], align=PP_ALIGN.LEFT)
    p.box("Solver", 0.2, 0.95, 1.65, 1.0, [B("Solver"), N("Gemma-4-E2B"), N("4-bit + LoRA")], size=14)
    p.box("Majority vote", 2.75, 0.5, 1.75, 0.6, [B("Majority vote")])
    p.box("Gate", 2.75, 1.5, 1.75, 1.0, [B("Gate"), N("disagreement,"), N("then confidence")], size=14)
    p.box("Answer", 5.35, 0.5, 1.45, 0.6, [B("Answer", WHITE)], fill=BLUE)
    p.box("Solver retry", 5.35, 1.65, 1.45, 0.75, [B("Solver"), N("up to 2 retries")], size=14)
    p.box("Supervisor", 1.55, 3.7, 5.3, 0.85,
          [[B("Supervisor"), N(" (Qwen3.5-9B): checks the work")], N("Never sees the correct answer")],
          line=ORANGE)
    p.line("Solver to vote", (1.85, 1.45), (2.3, 1.45), (2.3, 0.8), (2.75, 0.8))
    p.line("Solver to gate", (2.3, 1.45), (2.3, 2.0), (2.75, 2.0))
    p.text("3 samples", 1.3, 0.48, 1.0, 0.32, [N("3 samples")])
    p.line("Vote to answer", (4.5, 0.8), (5.35, 0.8))
    p.text("settled", 4.5, 0.47, 0.85, 0.3, [N("settled")])
    p.line("Retry to answer", (6.07, 1.65), (6.07, 1.1))
    p.line("Gate to supervisor", (3.62, 2.5), (3.62, 3.7), color=ORANGE, width=2.5)
    p.text("Escalated", 1.45, 2.66, 2.1, 0.56, [N("question + solution"), N("(30% of questions)")])
    p.line("Supervisor to retry", (6.07, 3.7), (6.07, 2.4), color=ORANGE, width=2.5)
    p.text("Hint", 4.55, 2.78, 1.45, 0.32, [N("verdict + hint")])
    p.save("fig1_architecture.pptx")


def gate():
    p = Page(7.0, 2.35)
    scale, y, h = 6.9 / 1319, 0.6, 0.55
    x0, cut, a, b, end = 0.05, 0.05 + 396 * scale, 0.05 + 492 * scale, 0.05 + 892 * scale, 6.95
    p.box("All differ, escalated", x0, y, cut - x0, h, [B("all differ: 492")], line=ORANGE, fill="F3A777", square=True)
    p.box("All differ, over budget", cut, y, a - cut, h, [N("96")], line=ORANGE, fill=ORANGE_FILL, square=True)
    p.box("Two agree", a, y, b - a, h, [B("two agree: 400")], fill="C5DAF3", square=True)
    p.box("All agree", b, y, end - b, h, [B("all agree: 427")], fill=BLUE_FILL, square=True)
    p.text("Escalated", x0, 0.15, cut - x0, 0.32, [N("escalated: first 396")])
    p.line("Budget", (cut, 0.12), (cut, 1.3), color="000000", width=2.5, head=False)
    p.text("Budget label", cut + 0.05, 0.15, 2.4, 0.32, [N("30% budget ends here")], align=PP_ALIGN.LEFT)
    p.text("Note 1", x0, 1.25, a - x0, 0.56, [N("least confident first"), N("20% correct")])
    p.text("Note 2", a, 1.25, b - a, 0.56, [N("59% correct,"), N("70% after vote")])
    p.text("Note 3", b, 1.25, end - b, 0.56, [N("vote unanimous"), N("94% correct")])
    p.line("Axis", (x0, 1.95), (end, 1.95))
    p.text("Axis label", x0, 1.98, 6.9, 0.32, [N("gate order: least trusted to most trusted")])
    p.save("fig2_gate.pptx")


def flow():
    p = Page(14.32, 4.15)
    w, h = 2.2, 0.95
    xs = [0.06 + i * (14.2 - w) / 4 for i in range(5)]
    top, low = 0.08, 1.95
    p.box("Start", xs[0], top, w, h, [[B("1,319"), N(" questions")], N("3 samples each")], fill=BLUE_FILL)
    p.box("All differ", xs[1], top, w, h, [[B("492"), N(" all differ")], counts(99, 393)], fill=BLUE_FILL)
    p.box("Supervisor", xs[2], top, w, h, [[B("396"), N(" to supervisor")], counts(71, 325)],
          line=ORANGE, fill=ORANGE_FILL, dashed=True)
    p.box("First retry", xs[3], top, w, h, [[B("332"), N(" retry with hint")], counts(124, 208)], fill=BLUE_FILL)
    p.box("Second check", xs[4], top, w, h, [[B("332"), N(" re-checked")], counts(124, 208)],
          line=ORANGE, fill=ORANGE_FILL, dashed=True)
    ends = [("827", " keep majority", 680, 147), ("96", " keep 1st answer", 28, 68),
            ("64", " keep 1st answer", 40, 24), ("85", " keep 1st retry", 70, 15),
            ("247", " keep 2nd retry", 85, 162)]
    for x, (n, label, ok, bad) in zip(xs, ends):
        p.box(n + label, x, low, w, h, [[B(n), N(label)], counts(ok, bad)])
        p.line(n + " to total", (x + w / 2, low + h), (x + w / 2, 3.45))
    for i, label in enumerate(("split", "gate", "reject", "")):
        p.line(f"Top {i + 1}", (xs[i] + w, top + h / 2), (xs[i + 1], top + h / 2))
        if label:
            p.text(label, xs[i] + w - 0.05, top + 0.12, xs[i + 1] - xs[i] - w, 0.32, [N(label)])
    for i, label in enumerate(("2 or 3 agree", "over budget", "accept")):
        p.line(f"Down {i + 1}", (xs[i] + w / 2, top + h), (xs[i] + w / 2, low))
        p.text(label, xs[i] + w / 2 + 0.05, 1.33, 1.3, 0.32, [N(label)], align=PP_ALIGN.LEFT)
    p.line("Down 5", (xs[4] + w / 2, top + h), (xs[4] + w / 2, low))
    p.text("reject", xs[4] + w / 2 + 0.05, 1.33, 0.9, 0.32, [N("reject")], align=PP_ALIGN.LEFT)
    p.line("Accept retry", (xs[4] + 0.5, top + h), (xs[4] + 0.5, 1.5), (xs[3] + w / 2, 1.5), (xs[3] + w / 2, low))
    p.text("accept retry", xs[3] + w / 2 + 0.2, 1.15, 1.3, 0.32, [N("accept")])
    p.box("Total", 0.06, 3.45, 14.2, 0.6, [B("903 correct (68.46%), 416 incorrect", WHITE)], fill=BLUE, size=18)
    p.save("fig3_flow.pptx")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    architecture(); gate(); flow()
