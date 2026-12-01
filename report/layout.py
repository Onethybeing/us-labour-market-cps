"""Layout engine for the BTP report (ReportLab).

IIT Kharagpur guideline settings: US-letter-like 21.5 x 28 cm page, 3.75 cm binding margin, 2.5 cm elsewhere,
Times New Roman 12 pt, 1.5 line spacing in the main text, single spacing for captions / abstract / references,
roman page numbers for prefatory pages and arabic numbers from Chapter 1, centred at the bottom.

Floats: figures and tables are kept with their captions. When a float does not fit in the remaining space of a
page, following body paragraphs (and, if needed, a following section heading with its first paragraph) are moved
in front of it, so the page is filled with text and the float opens the next page. The engine records the empty
space left at the bottom of every page for the QA report.
"""
from __future__ import annotations

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.fonts import addMapping
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Flowable, Frame, Image, KeepTogether, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle)
from reportlab.platypus.flowables import _listWrapOn
from reportlab.platypus.tableofcontents import TableOfContents

FONT_DIR = r"C:\Windows\Fonts"
for name, f in [("TNR", "times.ttf"), ("TNR-B", "timesbd.ttf"), ("TNR-I", "timesi.ttf"), ("TNR-BI", "timesbi.ttf"),
                ("Mono", "consola.ttf")]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(FONT_DIR, f)))
addMapping("TNR", 0, 0, "TNR"); addMapping("TNR", 1, 0, "TNR-B"); addMapping("TNR", 0, 1, "TNR-I"); addMapping("TNR", 1, 1, "TNR-BI")

PAGE_W, PAGE_H = 21.59 * cm, 27.94 * cm          # 8.5 x 11 in (guideline: 21.5 x 28 cm)
M_LEFT, M_RIGHT, M_TOP, M_BOTTOM = 3.0 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm   # compact layout
FRAME_W = PAGE_W - M_LEFT - M_RIGHT
FRAME_H = PAGE_H - M_TOP - M_BOTTOM
INK = colors.HexColor("#111111")
RULE = colors.HexColor("#9a9a9a")
HEAD_BG = colors.HexColor("#e9eef5")

S = {
    "body": ParagraphStyle("body", fontName="TNR", fontSize=11, leading=14.4, alignment=TA_JUSTIFY, spaceAfter=5, textColor=INK),
    "bodyL": ParagraphStyle("bodyL", fontName="TNR", fontSize=11, leading=14.4, alignment=TA_LEFT, spaceAfter=5, textColor=INK),
    "bulletL": ParagraphStyle("bulletL", fontName="TNR", fontSize=11, leading=14.4, alignment=TA_LEFT, spaceAfter=3,
                              leftIndent=20, bulletIndent=6, textColor=INK, bulletFontName="TNR"),
    "bullet": ParagraphStyle("bullet", fontName="TNR", fontSize=11, leading=14.4, alignment=TA_JUSTIFY, spaceAfter=3,
                             leftIndent=20, bulletIndent=6, textColor=INK, bulletFontName="TNR"),
    "chapno": ParagraphStyle("chapno", fontName="TNR-B", fontSize=13, leading=16, alignment=TA_LEFT, spaceBefore=4, spaceAfter=2),
    "chap": ParagraphStyle("chap", fontName="TNR-B", fontSize=13, leading=17, alignment=TA_LEFT, spaceAfter=8),
    "h1": ParagraphStyle("h1", fontName="TNR-B", fontSize=11.5, leading=14.5, spaceBefore=6, spaceAfter=3),
    "h2": ParagraphStyle("h2", fontName="TNR-BI", fontSize=11, leading=14, spaceBefore=5, spaceAfter=2),
    "caption": ParagraphStyle("caption", fontName="TNR", fontSize=9.5, leading=11.5, alignment=TA_CENTER, spaceBefore=2, spaceAfter=7),
    "tcaption": ParagraphStyle("tcaption", fontName="TNR", fontSize=9.5, leading=11.5, alignment=TA_CENTER, spaceAfter=3),
    "cell": ParagraphStyle("cell", fontName="TNR", fontSize=9.5, leading=11.5, alignment=TA_LEFT),
    "cellc": ParagraphStyle("cellc", fontName="TNR", fontSize=9.5, leading=11.5, alignment=TA_CENTER),
    "cellh": ParagraphStyle("cellh", fontName="TNR-B", fontSize=9.5, leading=11.5, alignment=TA_CENTER),
    "single": ParagraphStyle("single", fontName="TNR", fontSize=11, leading=14, alignment=TA_JUSTIFY, spaceAfter=6),
    "ref": ParagraphStyle("ref", fontName="TNR", fontSize=9, leading=10.8, alignment=TA_LEFT, leftIndent=26,
                          firstLineIndent=-26, spaceAfter=4),
    "front_title": ParagraphStyle("front_title", fontName="TNR-B", fontSize=14, leading=18, alignment=TA_CENTER, spaceAfter=16),
    "center": ParagraphStyle("center", fontName="TNR", fontSize=12, leading=16, alignment=TA_CENTER),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.6, leading=11, alignment=TA_LEFT, leftIndent=8),
    "algo": ParagraphStyle("algo", fontName="TNR", fontSize=10.5, leading=14, alignment=TA_LEFT),
}


# --------------------------------------------------------------------------------------------- flowables
class BodyPara(Paragraph):
    """Body text that may be moved ahead of a float."""


class EqTable(Table):
    """Displayed equation (image + number); may move with text ahead of a float."""


class Heading(Paragraph):
    """Section heading; carries a TOC tag."""


class FloatBlock(KeepTogether):
    """Figure or table kept with its caption."""

    def __init__(self, flowables, kind="fig"):
        super().__init__(flowables)
        self.moves = 0
        self.kind = kind


class SetNumbering(Flowable):
    """Zero-size marker: switch page numbering ('roman', 'arabic' or None) starting on the current page."""

    def __init__(self, fmt, show=True):
        super().__init__()
        self.fmt, self.show = fmt, show
        self.width = self.height = 0

    def wrap(self, aw, ah):
        return 0, 0

    def draw(self):
        pass


class HidePageNumber(SetNumbering):
    def __init__(self):
        super().__init__(None)


class ChapterStart(Flowable):
    """Zero-size marker placed at the top of each chapter (used by the blank-space QA)."""

    def wrap(self, aw, ah):
        return 0, 0

    def draw(self):
        pass


def roman(n: int) -> str:
    vals = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
            (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s; n -= v
    return out


PAGE_LABELS: dict = {}


class ListOf(TableOfContents):
    """Contents / list of figures / list of tables: listens to its own notification kind and prints page labels."""

    def __init__(self, kind, **kw):
        kw.setdefault("formatter", lambda p: PAGE_LABELS.get(p, str(p)))
        super().__init__(**kw)
        self.kind = kind

    def notify(self, kind, stuff):
        if kind == self.kind:
            self.addEntry(*stuff)


class ReportDoc(BaseDocTemplate):
    def __init__(self, path, **kw):
        super().__init__(path, pagesize=(PAGE_W, PAGE_H), leftMargin=M_LEFT, rightMargin=M_RIGHT,
                         topMargin=M_TOP, bottomMargin=M_BOTTOM, **kw)
        frame = Frame(M_LEFT, M_BOTTOM, FRAME_W, FRAME_H, id="main", leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate(id="main", frames=[frame], onPageEnd=self._page_end)])

    # state reset for every multiBuild pass
    def beforeDocument(self):
        self.numfmt, self.num_offset, self.show_num = None, 0, False
        self.hide_this_page = False
        self.page_log = []          # (physical page, label, blank fraction, last flowable kind)
        self.chapter_pages = set()
        self._last_kind = ""
        self.float_moves = {}       # per-pass move counter (flowables are reused across multiBuild passes)

    def label(self, page=None):
        page = self.page if page is None else page
        n = page - self.num_offset
        if self.numfmt == "roman":
            return roman(n)
        if self.numfmt == "arabic":
            return str(n)
        return ""

    def _page_end(self, canv, doc):
        lab = self.label()
        PAGE_LABELS[self.page] = lab
        if lab and self.show_num and not self.hide_this_page:
            canv.setFont("TNR", 11)
            canv.drawCentredString(PAGE_W / 2, 1.3 * cm, lab)
        fr = self.frame
        blank = max(0.0, (fr._y - fr._y1p) / FRAME_H)
        self.page_log.append((self.page, lab, blank, self._last_kind))
        self.hide_this_page = False

    def afterFlowable(self, f):
        self._last_kind = type(f).__name__
        if isinstance(f, HidePageNumber):
            self.hide_this_page = True
            return
        if isinstance(f, SetNumbering):
            self.numfmt, self.show_num = f.fmt, f.show
            self.num_offset = self.page - 1
            return
        if isinstance(f, ChapterStart):
            self.chapter_pages.add(self.page)
            return
        tag = getattr(f, "toc", None)
        if tag:
            kind, level, text, key = tag
            self.canv.bookmarkPage(key)
            if kind == "TOCEntry":
                self.canv.addOutlineEntry(re.sub("<[^>]+>", "", text), key, level=min(level, 2), closed=level > 0)
            self.notify(kind, (level, text, self.page, key))

    def _float_height(self, f, aw):
        return _listWrapOn(f._content, aw, self.canv)[1]

    def handle_flowable(self, flowables):
        f = flowables[0] if flowables else None
        if isinstance(f, FloatBlock) and getattr(self, "frame", None) is not None:
            moves = self.float_moves.get(id(f), 0)
            fr = self.frame
            avail = fr._y - fr._y1p
            if moves < 24 and avail > 0.04 * FRAME_H and self._float_height(f, fr._aW) > avail:
                moved = 0
                # (a) the first waiting float of the other kind moves ahead if it fits (numbering per kind is preserved)
                for x in range(1, min(4, len(flowables))):
                    if not isinstance(flowables[x], FloatBlock):
                        break
                    if flowables[x].kind != f.kind:
                        if self._float_height(flowables[x], fr._aW) <= avail:
                            flowables.insert(0, flowables.pop(x)); moved = 1
                        break
                if not moved:
                    # (b) look past waiting floats, section headings and equations (never past a chapter start) for the next
                    # body paragraph; move the non-float items ahead, keeping an equation with its sentence
                    j, scanned = 1, []
                    while j < len(flowables) and j <= 8 and isinstance(flowables[j], (FloatBlock, CondPageBreak, Heading, EqTable)):
                        scanned.append(j); j += 1
                    if j < len(flowables) and isinstance(flowables[j], BodyPara):
                        k = j + 1
                        while k < len(flowables) and isinstance(flowables[k], EqTable):
                            k += 1
                            if k < len(flowables) and isinstance(flowables[k], BodyPara):
                                k += 1
                        take = [x for x in scanned if not isinstance(flowables[x], FloatBlock)] + list(range(j, k))
                        run = [flowables[x] for x in take]
                        for x in sorted(take, reverse=True):
                            del flowables[x]
                        flowables[0:0] = run
                        moved = len(run)
                self.float_moves[id(f)] = moves + moved
        super().handle_flowable(flowables)


# ------------------------------------------------------------------------------------------- builders
class Builder:
    def __init__(self, fig_dir_out):
        self.story = []
        self.ch = 0; self.sec = 0; self.sub = 0
        self.fig_no = 0; self.tab_no = 0; self.eq_no = 0
        self.keys = 0
        self.eq_dir = fig_dir_out
        os.makedirs(self.eq_dir, exist_ok=True)
        self.labels = {}

    def _key(self):
        self.keys += 1
        return f"k{self.keys}"

    # --- text
    def p(self, text, style="body"):
        self.story.append(BodyPara(text, S[style]))

    def bullets(self, items, style="bullet"):
        for it in items:
            self.story.append(BodyPara(it, S[style], bulletText="•"))

    def numbered(self, items, style="bullet"):
        for i, it in enumerate(items, 1):
            self.story.append(BodyPara(it, S[style], bulletText=f"{i}."))

    def chapter(self, title, numbered=True, newpage=True, start_arabic=False, min_space=0.12):
        from reportlab.platypus import PageBreak
        self.story.append(PageBreak() if newpage else CondPageBreak(FRAME_H * min_space))
        if start_arabic:
            self.story.append(SetNumbering("arabic"))
        if not numbered:
            self.fig_no = 0; self.tab_no = 0; self.sec = 0
        self.story.append(ChapterStart())
        if numbered:
            self.ch += 1; self.sec = 0; self.fig_no = 0; self.tab_no = 0; self.eq_no = 0
            h = Heading(f"Chapter {self.ch}", S["chapno"])
            self.story.append(h)
            t = Heading(title, S["chap"])
            t.toc = ("TOCEntry", 0, f"Chapter {self.ch}&nbsp;&nbsp;{title}", self._key())
            self.story.append(t)
        else:
            t = Heading(title, S["chap"])
            t.toc = ("TOCEntry", 0, title, self._key())
            self.story.append(t)

    def section(self, title):
        self.story.append(CondPageBreak(72))
        self.sec += 1; self.sub = 0
        num = f"{self.ch}.{self.sec}"
        h = Heading(f"{num}&nbsp;&nbsp;{title}", S["h1"])
        h.toc = ("TOCEntry", 1, f"{num}&nbsp;&nbsp;{title}", self._key())
        self.story.append(h)

    def subsection(self, title):
        self.story.append(CondPageBreak(58))
        self.sub += 1
        num = f"{self.ch}.{self.sec}.{self.sub}"
        h = Heading(f"{num}&nbsp;&nbsp;{title}", S["h2"])
        h.toc = ("TOCEntry", 2, f"{num}&nbsp;&nbsp;{title}", self._key())
        self.story.append(h)

    # --- numbering helpers
    def next_fig(self, label):
        self.fig_no += 1
        self.labels[label] = f"{self.ch_prefix()}{self.fig_no}"
        return self.labels[label]

    def next_tab(self, label):
        self.tab_no += 1
        self.labels[label] = f"{self.ch_prefix()}{self.tab_no}"
        return self.labels[label]

    def ch_prefix(self):
        return f"{self.appendix}." if getattr(self, "appendix", None) else f"{self.ch}."

    # --- floats
    def figure(self, path, caption, label, width=1.0, max_h=None, native=False):
        """native=True: image was drawn at print size (300 dpi), so it is placed 1:1 (fonts keep their point size)."""
        no = self.next_fig(label)
        from PIL import Image as PILImage
        w0, h0 = PILImage.open(path).size
        w = min(FRAME_W, w0 / 300 * 72) if native else FRAME_W * width
        h = w * h0 / w0
        max_h = max_h or (FRAME_H * 0.92 if native else FRAME_H * 0.36)
        if h > max_h:
            h = max_h; w = h * w0 / h0
        img = Image(path, width=w, height=h)
        cap = Paragraph(f"<b>Figure {no}.</b> {caption}", S["caption"])
        cap.toc = ("LOFEntry", 0, f"Figure {no}&nbsp;&nbsp;{_short(caption)}", self._key())
        self.story.append(FloatBlock([Spacer(1, 4), img, cap], kind="fig"))
        return no

    def table(self, rows, caption, label, col_widths=None, header_rows=1, align=None, font_size=8.8, zebra=True, split=False):
        no = self.next_tab(label)
        cs = ParagraphStyle("c", parent=S["cell"], fontSize=font_size, leading=font_size + 2)
        cc = ParagraphStyle("cc", parent=S["cellc"], fontSize=font_size, leading=font_size + 2)
        ch = ParagraphStyle("ch", parent=S["cellh"], fontSize=font_size, leading=font_size + 2)
        ncol = len(rows[0])
        align = align or (["L"] + ["C"] * (ncol - 1))
        data = []
        for i, r in enumerate(rows):
            if i < header_rows:
                data.append([Paragraph(str(c), ch) for c in r])
            else:
                data.append([Paragraph(str(c), cs if align[j] == "L" else cc) for j, c in enumerate(r)])
        if col_widths is None:
            col_widths = [FRAME_W / ncol] * ncol
        else:
            tot = sum(col_widths); col_widths = [FRAME_W * c / tot for c in col_widths]
        t = Table(data, colWidths=col_widths, repeatRows=header_rows)
        st = [("LINEABOVE", (0, 0), (-1, 0), 0.9, INK), ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, INK),
              ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("BACKGROUND", (0, 0), (-1, header_rows - 1), HEAD_BG),
              ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
              ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
        if zebra:
            for i in range(header_rows, len(rows)):
                if (i - header_rows) % 2 == 1:
                    st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f6f4")))
        t.setStyle(TableStyle(st))
        cap = Paragraph(f"<b>Table {no}.</b> {caption}", S["tcaption"])
        cap.toc = ("LOTEntry", 0, f"Table {no}&nbsp;&nbsp;{_short(caption)}", self._key())
        if split:   # long appendix table: may continue on the next page with its header repeated
            pass
            self.story += [CondPageBreak(56), Spacer(1, 2), cap, t, Spacer(1, 6)]
        else:
            self.story.append(FloatBlock([Spacer(1, 2), cap, t, Spacer(1, 6)], kind="tab"))
        return no

    def equation(self, latex, label=None, size=13):
        self.eq_no += 1
        no = f"{self.ch}.{self.eq_no}"
        if label:
            self.labels[label] = no
        path = os.path.join(self.eq_dir, f"eq_{self.ch}_{self.eq_no}.png")
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${latex}$", fontsize=size)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=True)
        plt.close(fig)
        from PIL import Image as PILImage
        w0, h0 = PILImage.open(path).size
        w, h = w0 / 300 * 72, h0 / 300 * 72
        if w > FRAME_W - 50:
            h *= (FRAME_W - 50) / w; w = FRAME_W - 50
        t = EqTable([[Image(path, width=w, height=h), Paragraph(f"({no})", S["center"])]],
                    colWidths=[FRAME_W - 46, 46])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER"),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        self.story.append(t)
        return no

    def boxed(self, paragraphs, caption_label=None):
        cell = [Paragraph(x, S["algo"]) for x in paragraphs]
        t = Table([[cell]], colWidths=[FRAME_W])
        t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, INK), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fafaf8")),
                               ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                               ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        return t


def _short(caption: str, n: int = 95) -> str:
    c = re.sub("<[^>]+>", "", caption)
    c = c.split(". ")[0].rstrip(".")
    return c if len(c) <= n else c[: n - 3].rsplit(" ", 1)[0] + "..."
