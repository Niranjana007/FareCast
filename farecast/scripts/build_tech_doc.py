"""Build the FareCast technical document (PDF).

Every number in the document is read from generated artefacts (data_quality.json,
results.json, the processed Parquet file and a live pytest run), so the document
always matches the code and data it describes.

Usage:
    python scripts/build_tech_doc.py               # runs the test suite and embeds the result
    python scripts/build_tech_doc.py --skip-tests  # faster; omits the live test result
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from fpdf import FPDF, FontFace  # noqa: E402
from fpdf.enums import XPos, YPos  # noqa: E402

from farecast import analysis, anomalies, config  # noqa: E402

OUT = ROOT / "FareCast_Technical_Documentation.pdf"
SHOTS = ROOT / "docs" / "screenshots"
FONTS = Path("C:/Windows/Fonts")

# Sky palette (RGB)
SKY_DEEP = (10, 77, 140)
SKY = (30, 143, 225)
SKY_MID = (93, 183, 245)
SKY_LIGHT = (191, 228, 251)
SKY_PALE = (234, 246, 255)
SUN = (255, 200, 69)
TEXT = (14, 42, 71)
GREY = (110, 130, 155)
WHITE = (255, 255, 255)
GREEN = (46, 158, 106)
RED = (217, 83, 79)

PLANE = [(0, -10), (1.6, -9.4), (2, -8), (2, -2), (10, 3), (10, 5.5), (2, 3), (2, 7), (4.5, 9), (4.5, 10.5),
         (0, 9.5), (-4.5, 10.5), (-4.5, 9), (-2, 7), (-2, 3), (-10, 5.5), (-10, 3), (-2, -2), (-2, -8), (-1.6, -9.4)]


def money(v: float) -> str:
    return f"\u20b9{v:,.0f}"


_CODE_RE = re.compile(r"`([^`]+)`")
_ITALIC_RE = re.compile(r"(?<![*\w])\*([^*\n]+?)\*(?![*\w])")


def md(text: str) -> str:
    """Adapt light Markdown to fpdf2's dialect: `code` -> plain text, *x* -> __x__ (italic)."""
    return _ITALIC_RE.sub(r"__\1__", _CODE_RE.sub(r"\1", text))


def _trim_screenshot(path: Path) -> Path:
    """Crop the empty background below the last content row (main area only)."""
    from PIL import Image, ImageChops
    out = path.parent / "_trimmed" / path.name
    out.parent.mkdir(exist_ok=True)
    with Image.open(path) as im:
        im = im.convert("RGB")
        main = im.crop((310, 0, im.width, im.height))
        bg = Image.new("RGB", main.size, main.getpixel((main.width - 5, main.height - 5)))
        box = ImageChops.difference(main, bg).point(lambda v: 255 if v > 12 else 0).getbbox()
        bottom = min(im.height, (box[3] + 28) if box else im.height)
        im.crop((0, 0, im.width, max(bottom, 400))).save(out, optimize=True)
    return out


# =============================================================================== PDF class
class Doc(FPDF):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_margins(18, 18, 18)
        self.set_auto_page_break(True, margin=18)
        if (FONTS / "segoeui.ttf").exists():
            self.add_font("Body", "", str(FONTS / "segoeui.ttf"))
            self.add_font("Body", "B", str(FONTS / "segoeuib.ttf"))
            self.add_font("Body", "I", str(FONTS / "segoeuii.ttf"))
            self.add_font("Body", "BI", str(FONTS / "segoeuib.ttf"))
            self.add_font("Mono", "", str(FONTS / "consola.ttf"))
            self.add_font("Mono", "B", str(FONTS / "consolab.ttf"))
            self.body_font, self.mono_font = "Body", "Mono"
        else:  # pragma: no cover - non-Windows fallback (ASCII only)
            self.body_font, self.mono_font = "Helvetica", "Courier"
        self.section_title = ""
        self.cover = True
        self.set_title("FareCast - Technical Documentation")
        self.set_author("FareCast project")
        self.set_subject("Flight price intelligence and predictive analytics")

    # ----------------------------------------------------------------- page furniture
    def header(self):
        if self.cover:
            return
        self.set_fill_color(*SKY)
        self.rect(0, 0, self.w, 3, "F")
        self.set_xy(18, 7)
        self.set_font(self.body_font, "B", 8.5)
        self.set_text_color(*SKY)
        self.cell(0, 5, "FareCast \u00b7 Technical Documentation", new_x=XPos.LMARGIN)
        self.set_xy(18, 7)
        self.set_font(self.body_font, "", 8.5)
        self.set_text_color(*GREY)
        self.cell(0, 5, self.section_title, align="R")
        self.set_draw_color(*SKY_LIGHT)
        self.set_line_width(0.3)
        self.line(18, 13, self.w - 18, 13)
        self.set_y(18)

    def footer(self):
        if self.cover:
            return
        self.set_y(-12)
        self.set_font(self.body_font, "", 8)
        self.set_text_color(*GREY)
        self.cell(0, 5, f"Page {self.page_no()}", align="R")
        self.set_x(18)
        self.cell(0, 5, "FareCast v1.0 \u00b7 historical data, Feb\u2013Mar 2022 \u00b7 not live prices")

    # ----------------------------------------------------------------- text helpers
    def h1(self, num: str, title: str):
        self.section_title = f"{num}  {title}"  # set before add_page so the header shows it
        if getattr(self, "skip_next_page", False):
            self.skip_next_page = False  # page already opened by the ToC placeholder
        else:
            self.add_page()
        self.start_section(f"{num}. {title}", level=0)
        self.set_font(self.body_font, "B", 22)
        self.set_text_color(*SKY_DEEP)
        self.cell(0, 12, f"{num}  {title}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        y = self.get_y() + 1
        self.set_draw_color(*SKY)
        self.set_line_width(1.2)
        self.set_dash_pattern(dash=3, gap=1.6)
        self.line(18, y, 70, y)
        self.set_dash_pattern()
        self.set_line_width(0.2)
        self.ln(6)

    def h2(self, title: str, toc: bool = True):
        if self.will_page_break(22):
            self.add_page()
        self.ln(2)
        if toc:
            self.start_section(title, level=1)
        self.set_font(self.body_font, "B", 13)
        self.set_text_color(*SKY)
        self.cell(0, 8, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(0.5)

    def h3(self, title: str):
        if self.will_page_break(14):
            self.add_page()
        self.set_font(self.body_font, "B", 10.5)
        self.set_text_color(*SKY_DEEP)
        self.cell(0, 6, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def para(self, text: str, size: float = 10, color=TEXT, style: str = ""):
        self.set_font(self.body_font, style, size)
        self.set_text_color(*color)
        self.multi_cell(0, size * 0.52, md(text), markdown=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1.6)

    def bullets(self, items: list[str], size: float = 10, indent: float = 4):
        self.set_font(self.body_font, "", size)
        self.set_text_color(*TEXT)
        for it in items:
            y = self.get_y()
            if self.will_page_break(6):
                self.add_page()
                y = self.get_y()
            self.set_fill_color(*SKY)
            self.ellipse(18 + indent - 2.6, y + 1.9, 1.5, 1.5, "F")
            self.set_x(18 + indent)
            self.multi_cell(self.w - 36 - indent, size * 0.52, md(it), markdown=True,
                            new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(0.8)
        self.ln(1)

    def numbered(self, items: list[str], size: float = 10):
        self.set_font(self.body_font, "", size)
        for i, it in enumerate(items, 1):
            if self.will_page_break(8):
                self.add_page()
            y = self.get_y()
            self.set_fill_color(*SKY)
            self.ellipse(18, y + 0.2, 5, 5, "F")
            self.set_font(self.body_font, "B", 8)
            self.set_text_color(*WHITE)
            self.set_xy(18, y + 0.4)
            self.cell(5, 4.6, str(i), align="C")
            self.set_font(self.body_font, "", size)
            self.set_text_color(*TEXT)
            self.set_xy(25, y)
            self.multi_cell(self.w - 43, size * 0.52, md(it), markdown=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(1.2)
        self.ln(1)

    def callout(self, text: str, kind: str = "info", title: str | None = None):
        colors = {"info": (SKY, SKY_PALE), "warn": ((201, 138, 0), (255, 248, 230)),
                  "ok": (GREEN, (238, 249, 243)), "note": (SKY_DEEP, (240, 245, 251))}
        edge, fill = colors[kind]
        self.set_font(self.body_font, "", 9.5)
        w = self.w - 36
        body = md((f"**{title}**\n" if title else "") + text)
        lines = self.multi_cell(w - 10, 5, body, markdown=True, dry_run=True, output="LINES")
        h = len(lines) * 5 + 6
        if self.will_page_break(h + 2):
            self.add_page()
        x, y = 18, self.get_y()
        self.set_fill_color(*fill)
        self.rect(x, y, w, h, "F")
        self.set_fill_color(*edge)
        self.rect(x, y, 1.6, h, "F")
        self.set_xy(x + 6, y + 3)
        self.set_text_color(*TEXT)
        self.multi_cell(w - 10, 5, body, markdown=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_y(y + h + 3)

    def code(self, text: str, size: float = 8.6):
        self.set_font(self.mono_font, "", size)
        lines = text.strip("\n").split("\n")
        h = len(lines) * size * 0.46 + 5
        if self.will_page_break(h):
            self.add_page()
        x, y = 18, self.get_y()
        self.set_fill_color(240, 246, 252)
        self.set_draw_color(*SKY_LIGHT)
        self.rect(x, y, self.w - 36, h, "DF")
        self.set_text_color(20, 50, 85)
        self.set_xy(x + 3, y + 2.5)
        for ln in lines:
            self.set_x(x + 3)
            self.cell(0, size * 0.46, ln, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_y(y + h + 3)

    def tbl(self, headers: list[str], rows: list[list], widths: list[float] | None = None,
              align: list[str] | None = None, size: float = 8.8, highlight_row: int | None = None):
        self.set_font(self.body_font, "", size)
        self.set_text_color(*TEXT)
        self.set_draw_color(*SKY_LIGHT)
        heading = FontFace(emphasis="BOLD", color=WHITE, fill_color=SKY_DEEP)
        total = self.w - 36
        widths = widths or [total / len(headers)] * len(headers)
        scale = total / sum(widths)
        widths = [w * scale for w in widths]
        with self.table(col_widths=widths, text_align=align or "LEFT", headings_style=heading,
                        line_height=size * 0.55, padding=1.4, cell_fill_mode="NONE",
                        borders_layout="HORIZONTAL_LINES", width=total) as t:
            r = t.row()
            for h in headers:
                r.cell(h)
            for i, row in enumerate(rows):
                # explicit per-row fills (fpdf2's ROWS mode reuses whatever fill colour was last set)
                style = (FontFace(emphasis="BOLD", fill_color=(255, 241, 205)) if i == highlight_row
                         else FontFace(fill_color=SKY_PALE if i % 2 == 0 else WHITE))
                r = t.row(style=style)
                for c in row:
                    r.cell(_CODE_RE.sub(r"\1", str(c)))
        self.ln(3)

    # ----------------------------------------------------------------- drawing helpers
    def plane(self, cx, cy, scale, angle_deg, color=WHITE):
        a = math.radians(angle_deg)
        pts = [(cx + scale * (x * math.cos(a) - y * math.sin(a)), cy + scale * (x * math.sin(a) + y * math.cos(a)))
               for x, y in PLANE]
        self.set_fill_color(*color)
        self.polygon(pts, style="F")

    def cloud(self, x, y, s=1.0, color=WHITE):
        self.set_fill_color(*color)
        self.ellipse(x, y + 4 * s, 22 * s, 9 * s, "F")
        self.ellipse(x + 8 * s, y, 18 * s, 13 * s, "F")
        self.ellipse(x + 18 * s, y + 4 * s, 18 * s, 9 * s, "F")

    def box(self, x, y, w, h, title, lines=(), fill=SKY_PALE, edge=SKY, title_color=SKY_DEEP, size=8):
        self.set_fill_color(*fill)
        self.set_draw_color(*edge)
        self.set_line_width(0.4)
        self.rect(x, y, w, h, "DF", round_corners=True, corner_radius=2)
        self.set_xy(x + 2, y + 1.6)
        self.set_font(self.body_font, "B", size + 0.8)
        self.set_text_color(*title_color)
        self.cell(w - 4, 4.6, title, align="C")
        self.set_font(self.body_font, "", size)
        self.set_text_color(*TEXT)
        yy = y + 6.6
        for ln in lines:
            self.set_xy(x + 2, yy)
            self.cell(w - 4, size * 0.47, ln, align="C")
            yy += size * 0.47
        self.set_line_width(0.2)

    def arrow(self, x1, y1, x2, y2, color=SKY, width=0.6, dashed=False):
        self.set_draw_color(*color)
        self.set_line_width(width)
        if dashed:
            self.set_dash_pattern(dash=1.6, gap=1.2)
        self.line(x1, y1, x2, y2)
        self.set_dash_pattern()
        ang = math.atan2(y2 - y1, x2 - x1)
        L, W = 2.6, 1.4
        p1 = (x2 - L * math.cos(ang) + W * math.sin(ang), y2 - L * math.sin(ang) - W * math.cos(ang))
        p2 = (x2 - L * math.cos(ang) - W * math.sin(ang), y2 - L * math.sin(ang) + W * math.cos(ang))
        self.set_fill_color(*color)
        self.polygon([(x2, y2), p1, p2], style="F")
        self.set_line_width(0.2)

    def hbar_chart(self, title, labels, values, fmt=money, color=SKY, label_w=38, bar_h=5.2, highlight=None,
                   width=None):
        width = width or (self.w - 36)
        h = 9 + len(labels) * (bar_h + 1.6)
        if self.will_page_break(h + 4):
            self.add_page()
        x0, y0 = 18, self.get_y()
        self.set_font(self.body_font, "B", 9.5)
        self.set_text_color(*SKY_DEEP)
        self.set_xy(x0, y0)
        self.cell(0, 5, title)
        vmax = max(values) if values else 1
        y = y0 + 8
        bar_w = width - label_w - 24
        for i, (lab, v) in enumerate(zip(labels, values)):
            self.set_font(self.body_font, "", 8.4)
            self.set_text_color(*TEXT)
            self.set_xy(x0, y)
            self.cell(label_w - 2, bar_h, str(lab), align="R")
            self.set_fill_color(*(SUN if highlight is not None and i == highlight else color))
            bw = max(0.5, bar_w * v / vmax)
            self.rect(x0 + label_w, y + 0.4, bw, bar_h - 0.8, "F")
            self.set_xy(x0 + label_w + bw + 1.5, y)
            self.set_text_color(*SKY_DEEP)
            self.cell(22, bar_h, fmt(v))
            y += bar_h + 1.6
        self.set_y(y + 3)

    def image_card(self, path: Path, caption: str, w: float | None = None, max_h: float = 205):
        if not path.exists():
            return
        path = _trim_screenshot(path)
        from PIL import Image
        w = w or (self.w - 36)
        with Image.open(path) as im:
            h = w * im.height / im.width
        if h > max_h:  # keep very tall pages on one PDF page
            w, h = w * max_h / h, max_h
        if self.will_page_break(h + 10):
            self.add_page()
        x, y = (self.w - w) / 2, self.get_y()
        self.set_draw_color(*SKY_LIGHT)
        self.set_line_width(0.4)
        self.rect(x - 0.6, y - 0.6, w + 1.2, h + 1.2, "D")
        self.image(str(path), x, y, w)
        self.set_y(y + h + 1.8)
        self.set_font(self.body_font, "I", 8.5)
        self.set_text_color(*GREY)
        self.multi_cell(0, 4.2, caption, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(3)


# =============================================================================== content
def render_toc(pdf: Doc, outline):
    pdf.set_xy(18, 20)
    pdf.set_font(pdf.body_font, "B", 22)
    pdf.set_text_color(*SKY_DEEP)
    pdf.cell(0, 12, "Contents", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)
    for sec in outline:
        top = sec.level == 0
        pdf.set_font(pdf.body_font, "B" if top else "", 10.5 if top else 9.2)
        pdf.set_text_color(*(SKY_DEEP if top else TEXT))
        if top:
            pdf.ln(1.4)
        indent = 0 if top else 8
        pdf.set_x(18 + indent)
        link = pdf.add_link(page=sec.page_number)
        name = sec.name
        w_name = pdf.get_string_width(name)
        avail = pdf.w - 36 - indent - 12
        dots = "." * max(2, int((avail - w_name) / pdf.get_string_width(".")))
        pdf.set_text_color(*(SKY_DEEP if top else TEXT))
        pdf.cell(avail, 5.6 if top else 5, f"{name} ", link=link)
        pdf.set_text_color(*GREY)
        pdf.set_x(18 + indent + w_name + 2)
        pdf.cell(avail - w_name - 2, 5.6 if top else 5, dots[: max(0, len(dots) - 2)])
        pdf.set_x(pdf.w - 18 - 12)
        pdf.set_text_color(*(SKY_DEEP if top else TEXT))
        pdf.cell(12, 5.6 if top else 5, str(sec.page_number), align="R", link=link,
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def cover(pdf: Doc, q: dict, res: dict):
    pdf.add_page()
    # sky gradient
    steps = 120
    top_h = 175
    for i in range(steps):
        t = i / (steps - 1)
        c = tuple(int(SKY[k] + (SKY_LIGHT[k] - SKY[k]) * t) for k in range(3))
        pdf.set_fill_color(*c)
        pdf.rect(0, top_h * i / steps, pdf.w, top_h / steps + 0.4, "F")
    pdf.set_fill_color(*SKY_PALE)
    pdf.rect(0, top_h, pdf.w, pdf.h - top_h, "F")
    # clouds
    pdf.cloud(20, 132, 1.3)
    pdf.cloud(140, 120, 1.0)
    pdf.cloud(95, 150, 0.8)
    pdf.cloud(160, 158, 1.4)
    # dashed flight path + plane
    pdf.set_draw_color(*WHITE)
    pdf.set_line_width(0.9)
    pdf.set_dash_pattern(dash=3.2, gap=2.4)
    pts = [(20 + 160 * t, 160 - 62 * t ** 1.7) for t in [i / 24 for i in range(25)]]
    for a, b in zip(pts, pts[1:]):
        pdf.line(*a, *b)
    pdf.set_dash_pattern()
    pdf.set_fill_color(*WHITE)
    pdf.ellipse(pts[0][0] - 2.5, pts[0][1] - 2.5, 5, 5, "F")
    end, prev = pts[-1], pts[-2]
    heading = math.degrees(math.atan2(end[1] - prev[1], end[0] - prev[0])) + 90
    pdf.plane(end[0] + 5, end[1] - 3, 1.45, heading)
    # title
    pdf.set_xy(18, 36)
    pdf.set_font(pdf.body_font, "B", 46)
    pdf.set_text_color(*WHITE)
    pdf.cell(pdf.get_string_width("Fare") + 0.5, 18, "Fare")
    pdf.set_text_color(*SKY_DEEP)
    pdf.cell(0, 18, "Cast", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font(pdf.body_font, "", 17)
    pdf.set_text_color(*WHITE)
    pdf.set_x(18)
    pdf.cell(0, 10, "Flight Price Intelligence & Predictive Analytics Platform",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)
    pdf.set_font(pdf.body_font, "B", 13)
    pdf.set_x(18)
    pdf.cell(0, 8, "Technical Documentation \u00b7 Architecture, Steps & Evaluation",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    # facts strip
    best = next(m for m in res["models"] if m["model"] == res["selected_model"])
    facts = [(f"{q['checks']['rows']:,}", "fare observations"), (str(q["checks"]["n_routes"]), "routes"),
             (str(q["checks"]["n_airlines"]), "airlines"), (f"{best['test']['R2']:.3f}", "test R\u00b2"),
             (money(best["test"]["MAE"]), "test MAE")]
    x = 18
    w = (pdf.w - 36 - 4 * 4) / 5
    for val, lab in facts:
        pdf.set_fill_color(*WHITE)
        pdf.rect(x, 186, w, 22, "F", round_corners=True, corner_radius=2.5)
        pdf.set_xy(x, 189)
        pdf.set_font(pdf.body_font, "B", 14)
        pdf.set_text_color(*SKY)
        pdf.cell(w, 8, val, align="C")
        pdf.set_xy(x, 198)
        pdf.set_font(pdf.body_font, "", 8.5)
        pdf.set_text_color(*GREY)
        pdf.cell(w, 5, lab, align="C")
        x += w + 4
    pdf.set_xy(18, 222)
    pdf.set_font(pdf.body_font, "", 10)
    pdf.set_text_color(*TEXT)
    pdf.multi_cell(pdf.w - 36, 5.4,
                   "Portfolio project 02 of the Data Science & AI Portfolio. Built with Python, pandas, scikit-learn, "
                   "Plotly and Streamlit on real historical airfare data (EaseMyTrip, Indian domestic flights, "
                   f"departures {q['checks']['flight_date_min']} to {q['checks']['flight_date_max']}).",
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_xy(18, 262)
    pdf.set_font(pdf.body_font, "B", 9.5)
    pdf.set_text_color(*SKY_DEEP)
    pdf.cell(0, 5, f"Version 1.0 \u00b7 {date.today():%d %B %Y}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font(pdf.body_font, "", 8.5)
    pdf.set_text_color(*GREY)
    pdf.cell(0, 5, "All figures in this document are generated from the project's own artefacts by "
                   "scripts/build_tech_doc.py.")
    pdf.cover = False


def eda_numbers(df: pd.DataFrame) -> dict:
    eco = df[df["class"] == "Economy"]
    bus = df[df["class"] == "Business"]
    win = analysis.window_summary(eco)
    air = analysis.group_summary(eco, "airline").sort_values("median")
    stops = analysis.group_summary(eco, "stops")
    slots = analysis.group_summary(eco, "departure_slot")
    routes = analysis.group_summary(eco, "route").sort_values("median")
    ps = anomalies.peer_scores(df)
    return {"eco": analysis.describe_prices(eco["price"]), "bus": analysis.describe_prices(bus["price"]),
            "win": win, "air": air, "stops": stops, "slots": slots, "routes": routes,
            "lm_eco": analysis.last_minute_premium(eco), "lm_bus": analysis.last_minute_premium(bus),
            "z_flags": int(ps["fence_flag"].sum()), "z_scored": int(ps["robust_z"].notna().sum()),
            "corr_dur": float(eco[["duration_hours", "price"]].corr().iloc[0, 1]),
            "bus_ratio": float(bus["price"].median() / eco["price"].median()),
            "weekend": analysis.premium(eco.assign(w=eco["is_weekend"].map({True: "we", False: "wd"})), "w", "we", "wd")}


def run_tests() -> str:
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                           capture_output=True, text=True, timeout=900)
        lines = [ln for ln in (r.stdout + r.stderr).strip().splitlines() if ln.strip()]
        return lines[-1] if lines else "no output"
    except Exception as e:  # pragma: no cover
        return f"could not run tests: {e}"


def build(skip_tests: bool) -> Path:
    q = json.loads(config.QUALITY_JSON.read_text(encoding="utf-8"))
    res = json.loads(config.RESULTS_JSON.read_text(encoding="utf-8"))
    df = pd.read_parquet(config.FLIGHTS_PARQUET)
    df["class"] = df["class"].astype(str)
    e = eda_numbers(df)
    test_summary = "not run (built with --skip-tests)" if skip_tests else run_tests()
    best = next(m for m in res["models"] if m["model"] == res["selected_model"])
    sp = res["split"]

    pdf = Doc()
    cover(pdf, q, res)
    pdf.section_title = "Contents"
    pdf.add_page()
    pdf.section_title = "1  Project Overview"
    pdf.insert_toc_placeholder(render_toc, pages=1)  # renders on this page, then opens the next one
    pdf.skip_next_page = True

    # ------------------------------------------------------------------ 1 overview
    pdf.h1("1", "Project Overview")
    pdf.h2("Purpose")
    pdf.para("FareCast analyses **historical airfare data** to explain how prices vary by route, airline, class, stops, "
             "time of day and booking window. It compares routes, estimates a typical fare with a calibrated 80% "
             "range for given flight conditions, positions a quoted fare among comparable historical fares, and "
             "surfaces evidence-based insights and unusual fares.")
    pdf.h2("Problem statement")
    pdf.para("Airfares vary with travel date, airline, route, demand, days remaining before departure, duration and "
             "number of stops. Travellers find it hard to judge whether a quoted fare is high or low. FareCast uses "
             "historical observations to make that judgement transparent and evidence-based.")
    pdf.h2("Objectives and where each is delivered")
    pdf.tbl(["Blueprint objective", "Delivered in FareCast"], [
        ["Analyse historical flight prices", "Page 1 Historical Prices; Section 4 of this document"],
        ["Compare airfare across routes and airlines", "Page 2 Route Comparison (airlines, regular flights, all routes)"],
        ["Identify seasonal and date-related variation", "Page 3 daily trend + weekly decomposition"],
        ["Study historical price behaviour", "Page 3 booking-window curve; Page 5 insight engine"],
        ["Estimate future fare trends where data supports it", "Page 4 model estimate + 80% range; Page 3 model curve"],
        ["Compare selected prices with history", "Page 4 Fare Check (percentile among comparable fares)"],
        ["Interactive route-level analytics", "All pages: route, class, airline and stops filters"],
    ], widths=[1, 1.4])
    pdf.h2("Scope boundaries")
    pdf.bullets([
        "**In scope:** historical analysis, regression-based estimation, calibrated uncertainty, anomaly flags, "
        "an interactive local web application, tests and documentation.",
        "**Out of scope:** live fares, booking, scraping, or advice on when to buy. No website or external API is "
        "contacted by the application.",
    ])
    pdf.h2("Technology stack")
    pdf.tbl(["Layer", "Technology", "Why"], [
        ["Language", f"Python {res['environment']['python']}", "Data science ecosystem"],
        ["Data processing", f"pandas {res['environment']['pandas']}, NumPy {res['environment']['numpy']}, PyArrow (Parquet)",
         "Fast columnar storage, typed categoricals"],
        ["Machine learning", f"scikit-learn {res['environment']['sklearn']}", "Linear, Random Forest, gradient boosting, "
                                                                            "quantile loss, Isolation Forest"],
        ["Visualisation", "Plotly", "Interactive charts inside the app"],
        ["Application", "Streamlit (multi-page)", "Python-only interactive web UI, runs locally"],
        ["Persistence", "Parquet + JSON + joblib", "No database server needed for a static historical dataset"],
        ["Testing", "pytest", "Unit tests for parsing, analytics, models"],
        ["Documentation", "fpdf2", "This PDF, generated from artefacts"],
    ], widths=[0.8, 1.3, 1.6])
    pdf.callout("The blueprint lists XGBoost, Statsmodels and SQLite/PostgreSQL. To keep the project runnable "
                "fully offline with packages already on this machine, FareCast uses scikit-learn's "
                "HistGradientBoostingRegressor (the same gradient-boosted-trees family as XGBoost), implements "
                "the weekly decomposition directly in pandas, and stores the static dataset as Parquet. If "
                "`xgboost` is installed later, the training script adds it to the comparison automatically.",
                "note", "Design decision")

    # ------------------------------------------------------------------ 2 data
    pdf.h1("2", "Dataset")
    ck = q["checks"]
    pdf.h2("Source and provenance")
    pdf.bullets([
        "**Dataset:** *Flight Price Prediction* (fares collected from the EaseMyTrip booking site), obtained by the "
        "project owner as a Kaggle archive (`archive.zip`).",
        "**Files:** `economy.csv` (206,774 rows) and `business.csv` (93,487 rows) are the raw scraped tables and "
        "include the actual **flight date** and departure/arrival clock times. `Clean_Dataset.csv` is the "
        "publisher's cleaned version without dates; FareCast uses it only to cross-check its own cleaning.",
        f"**Coverage:** {ck['n_airlines']} airlines, 6 cities, {ck['n_routes']} directed routes, "
        f"{ck['n_flight_numbers']:,} flight numbers, departures {ck['flight_date_min']} to {ck['flight_date_max']} "
        f"({ck['n_flight_dates']} dates).",
        "**No synthetic data** is used. The data contains no personal information.",
    ])
    pdf.h2("Key finding about how the data was collected")
    cc = q["cross_check_published_clean"]
    pdf.callout(f"For every row, the publisher's `days_left` equals flight date minus **10 Feb 2022** (counts match "
                f"exactly for {cc['days_left_values_matching_exactly']} of {cc['days_left_values_total']} values). "
                "The fares were therefore collected in a single snapshot. Consequence: days-before-departure and "
                "flight date are the same variable in this data, so booking-window effects and calendar effects "
                "(weekday, approaching Holi in mid-March) cannot be separated. FareCast states this wherever it matters.",
                "warn", "Single-snapshot data")
    pdf.h2("Raw fields")
    pdf.tbl(["Field", "Example", "Meaning"], [
        ["date", "11-02-2022", "Flight (departure) date, dd-mm-yyyy"],
        ["airline / ch_code / num_code", "Vistara / UK / 995", "Carrier and flight number"],
        ["dep_time / arr_time", "18:55 / 21:05", "Local clock times"],
        ["from / to", "Delhi / Mumbai", "Source and destination city"],
        ["time_taken", "02h 10m", "Total journey duration"],
        ["stop", "1-stop Via IXU", "Stops, with layover airport text for some rows"],
        ["price", "\"5,953\"", "Fare in Indian rupees, with thousands separators"],
    ], widths=[1.2, 1, 1.8])

    # ------------------------------------------------------------------ 3 preparation
    pdf.h1("3", "Data Preparation Steps")
    pdf.para("`scripts/prepare_data.py` calls `farecast.data.load_raw()` then `clean()`. Each step logs rows "
             "before and after into `data/processed/data_quality.json`, reproduced here.")
    pdf.tbl(["#", "Step", "Rows before", "Rows after", "Removed", "Note"],
              [[i, s["step"], f"{s['rows_before']:,}", f"{s['rows_after']:,}", f"{s['removed']:,}", s["note"]]
               for i, s in enumerate(q["steps"], 1)],
              widths=[0.3, 2.2, 1, 1, 0.8, 2.6], align=["CENTER", "LEFT", "RIGHT", "RIGHT", "RIGHT", "LEFT"], size=8)
    pdf.h2("Derived features")
    pdf.tbl(["Feature", "Derivation"], [
        ["flight_date", "Parsed from `date`"],
        ["days_left", "flight_date - 2022-02-10 (snapshot date); range 1-49"],
        ["duration_hours", "Regex `(\\d+)h (\\d+)m` -> hours + minutes/60"],
        ["stops / layover", "non-stop | 1 stop | 2+ stops; 'Via X' text kept separately"],
        ["departure_slot / arrival_slot", "Hour -> Late night 0-4, Early morning 4-8, Morning 8-12, "
                                          "Afternoon 12-16, Evening 16-20, Night 20-24"],
        ["route", "source_city \u2192 destination_city"],
        ["day_of_week / is_weekend", "From flight_date (descriptive only; see Section 2)"],
        ["flight", "ch_code-num_code, e.g. UK-995"],
    ], widths=[1.1, 2.9])
    pdf.h2("Validation and cross-check")
    pdf.bullets([
        "Hard assertions in `validate()`: prices and durations positive, days_left within range, no same-city "
        "routes, no nulls in key columns. The pipeline stops if any fails.",
        f"Cross-check: FareCast produces **{cc['our_rows']:,} rows**, identical to the publisher's "
        f"{cc['published_rows']:,}; median price {money(cc['our_price_median'])} in both.",
        f"Output: `data/processed/flights.parquet` ({ck['rows']:,} rows x {ck['columns']} columns), typed "
        "ordered categoricals for class, stops and time slots.",
    ])

    # ------------------------------------------------------------------ 4 EDA
    pdf.h1("4", "Exploratory Analysis: Key Findings")
    pdf.para(f"Economy median fare **{money(e['eco']['median'])}** (middle 50%: {money(e['eco']['q1'])} - "
             f"{money(e['eco']['q3'])}); business median **{money(e['bus']['median'])}**, about "
             f"**{e['bus_ratio']:.1f}x** economy. Because the classes differ so much, the findings below are for "
             "**economy** unless stated.")
    w = e["win"]
    pdf.hbar_chart("Median economy fare by booking window", [str(x) for x in w["window"]], list(w["median"]),
                   label_w=30, highlight=0)
    pdf.callout(f"Fares bought 1-3 days before departure had a median {e['lm_eco'] * 100:+.0f}% higher than 15-49 days "
                f"out (economy); for business the difference was {e['lm_bus'] * 100:+.0f}%. The rise is concentrated "
                "in the final two weeks; beyond roughly 20 days the curve is almost flat.", "info", "Booking window")
    air = e["air"]
    pdf.hbar_chart("Median economy fare by airline", list(air["airline"]), list(air["median"]), label_w=30)
    st = e["stops"].set_index("stops")
    pdf.bullets([
        f"**Stops:** median economy fare non-stop {money(st.loc['non-stop', 'median'])}, 1 stop "
        f"{money(st.loc['1 stop', 'median'])}, 2+ stops {money(st.loc['2+ stops', 'median'])}. Non-stop is cheapest: "
        "1-stop itineraries in this market are mostly longer connections priced higher.",
        f"**Duration:** correlation between duration and economy fare is {e['corr_dur']:.2f}.",
        f"**Routes:** cheapest economy route {e['routes'].iloc[0]['route']} ({money(e['routes'].iloc[0]['median'])}); "
        f"most expensive {e['routes'].iloc[-1]['route']} ({money(e['routes'].iloc[-1]['median'])}).",
        f"**Weekend flight dates:** median economy fare {e['weekend'] * 100:+.1f}% vs weekdays (descriptive; "
        "confounded with booking window).",
    ])
    sl = e["slots"]
    pdf.hbar_chart("Median economy fare by departure time", [str(s) for s in sl["departure_slot"]], list(sl["median"]),
                   label_w=30)

    # ------------------------------------------------------------------ 5 architecture
    pdf.h1("5", "System Architecture")
    pdf.para("FareCast has an **offline batch pipeline** that turns raw CSV into validated data, trained models and "
             "evaluation artefacts, and an **interactive application** that reads those artefacts. Business logic "
             "lives in a plain Python package (`farecast/`) with no UI code, so it is testable and reusable; the "
             "Streamlit layer only handles presentation and caching.")
    pdf.h2("Layered architecture")
    y = pdf.get_y() + 2
    W = pdf.w - 36
    # Layer bands
    layers = [
        ("DATA SOURCES", 16), ("BATCH PIPELINE  (scripts/)", 24), ("ARTEFACTS  (generated files)", 18),
        ("CORE LIBRARY  (farecast/)", 18), ("PRESENTATION  (Streamlit, app_pages/ + farecast/ui/)", 24),
        ("USER", 12)]
    yy = y
    band_y = {}
    for name, h in layers:
        pdf.set_fill_color(*SKY_PALE)
        pdf.rect(18, yy, W, h, "F")
        pdf.set_xy(18 + W - 101, yy + 0.8)
        pdf.set_font(pdf.body_font, "B", 6.8)
        pdf.set_text_color(*SKY)
        pdf.cell(100, 3, name, align="R")
        band_y[name.split()[0]] = (yy, h)
        yy += h + 6
    by = band_y
    # Data sources
    y0, h0 = by["DATA"]
    pdf.box(30, y0 + 4, 46, 10.5, "economy.csv", ["raw, with flight date"], fill=WHITE)
    pdf.box(82, y0 + 4, 46, 10.5, "business.csv", ["raw, with flight date"], fill=WHITE)
    pdf.box(134, y0 + 4, 48, 10.5, "Clean_Dataset.csv", ["publisher copy (cross-check)"], fill=WHITE)
    # Pipeline
    y1, h1 = by["BATCH"]
    pdf.box(30, y1 + 4.5, 70, 17, "prepare_data.py", ["farecast.data: load, parse, clean,", "validate, cross-check"],
            fill=WHITE)
    pdf.box(110, y1 + 4.5, 72, 17, "train_models.py", ["farecast.models: split, compare, select,",
                                                        "calibrate intervals, explain, refit"], fill=WHITE)
    # Artefacts
    y2, h2 = by["ARTEFACTS"]
    pdf.box(22, y2 + 4, 40, 11.5, "flights.parquet", ["300k typed rows"], fill=WHITE, edge=SUN)
    pdf.box(65, y2 + 4, 37, 11.5, "data_quality.json", ["audit of each step"], fill=WHITE, edge=SUN)
    pdf.box(105, y2 + 4, 42, 11.5, "fare_model.joblib", ["+ fare_quantiles.joblib"], fill=WHITE, edge=SUN)
    pdf.box(150, y2 + 4, 38, 11.5, "results.json", ["metrics, importance"], fill=WHITE, edge=SUN)
    # Core
    y3, h3 = by["CORE"]
    mods = [("config", "paths, constants"), ("data", "clean/validate"), ("analysis", "stats, curves"),
            ("insights", "rules, fare check"), ("anomalies", "robust z, IForest"), ("models", "train, predict")]
    bw = (W - 8 - 5 * 2.5) / 6
    for i, (mname, d) in enumerate(mods):
        pdf.box(22 + i * (bw + 2.5), y3 + 4, bw, 11.5, mname + ".py", [d], fill=WHITE)
    # Presentation
    y4, h4 = by["PRESENTATION"]
    pages = ["Home", "1 Historical", "2 Routes", "3 Booking", "4 Estimator", "5 Insights", "6 Model", "About"]
    pw = (W - 8 - 7 * 1.8) / 8
    for i, p in enumerate(pages):
        pdf.box(22 + i * (pw + 1.8), y4 + 4.2, pw, 8.5, p, [], fill=WHITE, size=6.6)
    pdf.box(22, y4 + 14.2, W - 8, 8, "farecast/ui: state.py (st.cache_data / cache_resource) \u00b7 charts.py "
                                      "(Plotly) \u00b7 components.py \u00b7 theme.py (sky theme)", [], fill=WHITE, size=7)
    # User
    y5, h5 = by["USER"]
    pdf.box(70, y5 + 2.5, 70, 8, "Browser \u2192 http://localhost:8502", [], fill=WHITE, size=7.4)
    # arrows
    for xs in (53, 105):
        pdf.arrow(xs, y0 + 14.5, 65 if xs == 53 else 65, y1 + 4.5)
    pdf.arrow(158, y0 + 14.5, 70, y1 + 4.5, dashed=True, color=GREY)
    pdf.arrow(100, y1 + 13, 110, y1 + 13)
    pdf.arrow(55, y1 + 21.5, 42, y2 + 4)
    pdf.arrow(60, y1 + 21.5, 83, y2 + 4)
    pdf.arrow(140, y1 + 21.5, 126, y2 + 4)
    pdf.arrow(155, y1 + 21.5, 169, y2 + 4)
    pdf.arrow(105, y2 + 15.5, 105, y3 + 4)
    pdf.arrow(105, y3 + 15.5, 105, y4 + 4.2)
    pdf.arrow(105, y4 + 22.2, 105, y5 + 2.5)
    pdf.set_y(yy + 1)
    pdf.set_font(pdf.body_font, "I", 8.5)
    pdf.set_text_color(*GREY)
    pdf.multi_cell(0, 4.2, "Figure 1. Layers and data flow. Yellow-edged boxes are generated artefacts; the dashed "
                           "arrow is the cross-check only. prepare_data.py feeds train_models.py through flights.parquet.",
                   align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.h2("Request flow: Fare Estimator & Fare Check")
    y = pdf.get_y() + 2
    steps = [("User inputs", "route, class, airline,\nstops, times, days"),
             ("estimator.py", "builds feature row"),
             ("models.predict_one", "point estimate +\nquantile bounds"),
             ("conformal margin", "widens bounds to\ncalibrated 80%"),
             ("insights.fare_check", "comparable fares\n\u2192 percentile"),
             ("Result", "estimate, range,\nverdict, chart")]
    bw = (W - 5 * 4) / 6
    for i, (t, d) in enumerate(steps):
        x = 18 + i * (bw + 4)
        pdf.box(x, y, bw, 16, t, d.split("\n"), fill=SKY_PALE if i not in (0, 5) else (255, 241, 205), size=6.8)
        if i < 5:
            pdf.arrow(x + bw + 0.3, y + 8, x + bw + 3.8, y + 8)
    pdf.set_y(y + 20)
    pdf.para("The model bundle is loaded once per server process with `st.cache_resource`; the processed data with "
             "`st.cache_data`. A prediction takes milliseconds, so every widget change re-computes instantly.", size=9.2)

    pdf.h2("Project structure")
    pdf.code("""
farecast/
|-- app.py                      Streamlit entry point: theme, navigation, sidebar
|-- app_pages/                  one file per page (home, explorer, routes, booking,
|                               estimator, insights, model, about)
|-- farecast/                   core package - no UI code
|   |-- config.py               paths, snapshot date, split dates, feature lists
|   |-- data.py                 load_raw, parse_*, clean, validate, cross-check
|   |-- analysis.py             summaries, booking curve, weekly decomposition, comparables
|   |-- insights.py             rule-based insight engine and fare check
|   |-- anomalies.py            robust z-score and Isolation Forest
|   |-- models.py               baseline + 3 models, split, metrics, quantiles, conformal
|   +-- ui/                     state (caching), charts, components, theme
|-- scripts/
|   |-- prepare_data.py         step 1: raw CSV -> parquet + data_quality.json
|   |-- train_models.py         step 2: train/evaluate -> models/ + results.json
|   |-- capture_screenshots.py  optional: headless Edge screenshots of the local app
|   +-- build_tech_doc.py       step 3: this PDF
|-- data/raw/                   economy.csv, business.csv, Clean_Dataset.csv
|-- data/processed/             flights.parquet, data_quality.json   (generated)
|-- models/                     fare_model.joblib, fare_quantiles.joblib (generated)
|-- evaluation/                 results.json, train_log.txt          (generated)
|-- tests/                      pytest suite
|-- docs/                       Markdown docs + screenshots
|-- setup_offline_windows.bat   setup without internet
|-- setup_windows.bat           setup with pip install
+-- run_app.bat                 start the app
""", size=7.6)

    # ------------------------------------------------------------------ 6 modelling
    pdf.h1("6", "Modelling & Evaluation")
    pdf.h2("Problem framing")
    pdf.bullets([
        "**Target:** fare in INR. Models are trained on **log(price)** and exponentiated back "
        "(`TransformedTargetRegressor`), because fares are right-skewed and errors scale with price.",
        f"**Features ({len(config.FEATURES)}):** " + ", ".join(f"`{f}`" for f in config.FEATURES) + ".",
        "**Excluded on purpose:** flight number (would memorise individual flights instead of generalising), "
        "and weekday (identical information to days_left in a single-snapshot dataset).",
    ])
    pdf.h2("Chronological split")
    y = pdf.get_y() + 2
    tot = sum(sp[k]["rows"] for k in ("train", "validation", "test"))
    x = 18
    for k, col in (("train", SKY), ("validation", SKY_MID), ("test", SUN)):
        wk = W * sp[k]["rows"] / tot
        pdf.set_fill_color(*col)
        pdf.rect(x, y, wk, 11, "F")
        pdf.set_xy(x, y + 1)
        pdf.set_font(pdf.body_font, "B", 8)
        pdf.set_text_color(*(WHITE if k != "test" else TEXT))
        pdf.cell(wk, 4.5, k.capitalize(), align="C")
        pdf.set_xy(x, y + 5.5)
        pdf.set_font(pdf.body_font, "", 7)
        pdf.cell(wk, 4, f"{sp[k]['rows']:,} rows", align="C")
        pdf.set_text_color(*TEXT)
        pdf.set_font(pdf.body_font, "", 6.6)
        pdf.set_xy(x, y + 12)
        pdf.cell(wk, 3.4, f"{sp[k]['from'][5:]} \u2192 {sp[k]['to'][5:]}", align="C")
        pdf.set_xy(x, y + 15.4)
        pdf.cell(wk, 3.4, f"days_left {sp[k]['days_left'][0]}-{sp[k]['days_left'][1]}", align="C")
        x += wk
    pdf.set_y(y + 22)
    pdf.para("No random shuffling: every model is trained on earlier flight dates and evaluated on later ones, as "
             "the blueprint requires for forecasting. Models are compared on validation, the lowest validation MAE "
             "is selected, every model is refit on train + validation, and the test period is scored exactly once.",
             size=9.4)
    pdf.h2("Results")
    rows = []
    for i, m in enumerate(res["models"]):
        rows.append([m["model"], money(m["validation"]["MAE"]), money(m["test"]["MAE"]), money(m["test"]["RMSE"]),
                     f"{m['test']['R2']:.4f}", f"{m['test']['MAPE'] * 100:.1f}%", f"{m['fit_seconds']:.1f}"])
    hl = [m["model"] for m in res["models"]].index(res["selected_model"])
    pdf.tbl(["Model", "Valid MAE", "Test MAE", "Test RMSE", "Test R\u00b2", "Test MAPE", "Fit (s)"], rows,
              widths=[1.9, 1, 1, 1, 0.9, 0.9, 0.7],
              align=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"], highlight_row=hl)
    base = res["models"][0]
    pdf.callout(f"**{res['selected_model']}** was selected. On the untouched test period it reaches MAE "
                f"{money(best['test']['MAE'])}, R\u00b2 {best['test']['R2']:.3f} and MAPE {best['test']['MAPE'] * 100:.1f}%, "
                f"cutting the group-median baseline's MAE ({money(base['test']['MAE'])}) by "
                f"{(1 - best['test']['MAE'] / base['test']['MAE']) * 100:.0f}%. Linear Regression is weakest because "
                "fares depend on interactions (airline x route x class) that a linear model cannot represent.",
                "ok", "Outcome")
    pdf.h3("Test error by class (selected model)")
    pdf.tbl(["Class", "Rows", "MAE", "MAPE", "R\u00b2"],
              [[k, f"{v['n']:,}", money(v["MAE"]), f"{v['MAPE'] * 100:.1f}%", f"{v['R2']:.3f}"]
               for k, v in best["test_by_class"].items()], widths=[1.2, 1, 1, 1, 1],
              align=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"])
    if "error_by_window_random_holdout" in res:
        wr = res["error_by_window_random_holdout"]
        pdf.hbar_chart("MAPE by booking window (random hold-out, all windows present)", [w["window"] for w in wr],
                       [w["MAPE"] for w in wr], fmt=lambda v: f"{v * 100:.1f}%", label_w=30, color=SKY_DEEP)
    rnd = res["random_split_contrast"]
    pdf.callout(f"The chronological test only contains flights {sp['test']['days_left'][0]}-{sp['test']['days_left'][1]} "
                f"days out, where fares are stable. A random 80/20 split of the same data gives MAE {money(rnd['MAE'])} "
                f"and R\u00b2 {rnd['R2']:.3f}: slightly *worse*, because it includes volatile last-minute fares. "
                "Accuracy close to departure is lower (chart above), and the app reports the range, not just the point.",
                "warn", "Read the test numbers in context")
    pdf.h2("Calibrated 80% fare range")
    iv = res["interval_80"]
    pdf.para("Two gradient-boosting models with quantile loss estimate the 10th and 90th percentile of log fare "
             "(trained on the training period). Raw quantile models are often over-confident, so FareCast applies "
             "**split-conformal calibration** (conformalised quantile regression, Romano et al. 2019): each "
             "validation fare is scored by how far it falls outside its interval, and the finite-sample-corrected "
             "80th percentile of those scores is added to both bounds.", size=9.6)
    pdf.tbl(["", "Coverage on test (target 80%)", "Median width"], [
        ["Raw quantile interval", f"{iv['raw']['empirical'] * 100:.1f}%", money(iv["raw"]["median_width"])],
        ["After conformal calibration", f"{iv['calibrated']['empirical'] * 100:.1f}%", money(iv["calibrated"]["median_width"])],
    ], widths=[1.6, 1.6, 1], align=["LEFT", "RIGHT", "RIGHT"], highlight_row=1)
    pdf.h2("Feature importance")
    pdf.para("Permutation importance: drop in R\u00b2 when one feature's values are shuffled. On the chronological "
             "test (40-49 days out) `days_left` contributes nothing because the booking curve is flat there and "
             "outside the training range; on a random hold-out it ranks among the important features.", size=9.4)
    imp = res["permutation_importance_random_holdout"]
    cls_imp = next(i["importance"] for i in imp if i["feature"] == "class")
    rest = [i for i in imp if i["feature"] != "class"]
    pdf.hbar_chart(f"Permutation importance, random hold-out (excluding class = {cls_imp:.2f})",
                   [i["feature"] for i in rest], [i["importance"] for i in rest],
                   fmt=lambda v: f"{v:.3f}", label_w=32)
    pdf.para(f"`class` dominates (drop in R² of {cls_imp:.2f}; business fares are about "
             f"{e['bus_ratio']:.0f}x economy), followed by airline and duration, then the route cities and booking "
             "window.", size=9.4)

    # ------------------------------------------------------------------ 7 analytics
    pdf.h1("7", "Analytics Methods")
    pdf.h2("Booking-window curve and weekly decomposition")
    pdf.bullets([
        "**Booking curve:** median and inter-quartile range of fares by days_left for the selected route/class/"
        "airline/stops, with the model's estimate and calibrated 80% range overlaid for a typical flight.",
        "**Daily series:** median fare per flight date (49 points). Decomposed additively: trend = centred 7-day "
        "moving average; weekly pattern = mean de-trended value per weekday (centred to sum to zero); residual = rest. "
        "Implemented in `analysis.weekly_decomposition()`.",
    ])
    pdf.h2("Insight engine")
    pdf.para("`insights.route_insights()` produces statements only when every compared group has at least "
             f"{30} observations, and each statement carries its numbers:", size=9.6)
    pdf.tbl(["Insight", "Rule"], [
        ["Booking window", "median(1-3 days) / median(15-49 days) - 1"],
        ["Airlines", "lowest and highest median airline on the route"],
        ["Stops", "non-stop vs 1 stop median premium, with a like-for-like caveat"],
        ["Time of day", "cheapest and most expensive departure slot"],
        ["High variability", "coefficient of variation >= 0.5 -> warning with the IQR"],
        ["Weekend flights", "weekend vs weekday median, flagged as confounded"],
    ], widths=[1, 3])
    pdf.h2("Fare check")
    pdf.para("`analysis.comparable_fares()` selects historical fares on the same route and class and progressively "
             "relaxes the match (stops + airline + days_left \u00b13 \u2192 stops + days \u2192 days \u2192 stops + airline "
             "\u2192 stops \u2192 route) until at least 30 rows match. The quote's percentile among them maps to a verdict: "
             "below 25th = low; 25th-75th = typical; 75th-90th = above typical; above 90th = high.", size=9.6)
    pdf.h2("Anomaly detection")
    pdf.bullets([
        "**Peer-group extreme-outlier fences (primary):** peers share route, class, stops and booking window. On log "
        "fare, a fare is flagged outside Tukey's extreme fences (Q1 - 3×IQR, Q3 + 3×IQR); groups under 20 rows "
        "are not judged. A robust score z = (log p - median) / (IQR / 1.349) ranks the flagged fares. "
        f"Across the full dataset {e['z_flags']:,} of {e['z_scored']:,} judged fares "
        f"({e['z_flags'] / e['z_scored'] * 100:.2f}%) are flagged: the fare distribution has heavy tails.",
        "**Why not median/MAD z-scores?** That was the first design. In this data many fares are identical "
        "(bucket pricing), so the MAD collapses in a sizeable share of peer groups and about 7% of fares were "
        "flagged: too many to be useful. IQR fences are less sensitive to that clustering.",
        "**Isolation Forest (multivariate):** log price, duration, days_left, stops, departure hour, airline and class "
        "codes; contamination adjustable in the app (default 1%).",
        "The app shows both and their agreement. A flag means *unusual for its peers*, not an error.",
    ])

    # ------------------------------------------------------------------ 8 app guide
    pdf.h1("8", "Application Guide")
    pages_desc = [
        ("Home", "KPIs (observations, routes, airlines, median fares by class), quick links, data notice.", "home"),
        ("1. Historical Prices", "Filters (class, airline, from, to, stops). Tabs: distribution, airline box plots and "
                                 "table, time-of-day and stops bars, duration scatter, route matrix heatmap.", "explorer"),
        ("2. Route Comparison", "Route, class, stops, days range. Airline box plot and summary, cheapest regular flight "
                                "numbers, all routes ranked with the selected one highlighted.", "routes"),
        ("3. Booking Window & Trends", "Booking curve with IQR band and model overlay; window metrics; daily trend "
                                       "and weekly pattern.", "booking"),
        ("4. Fare Estimator & Check", "Describe a flight; get estimate, calibrated 80% range and curve across the "
                                      "booking window. Enter a quote to get its percentile and verdict.", "estimator"),
        ("5. Insights & Anomalies", "Insight cards for a route/class; anomaly scatter and table with both methods.",
         "insights"),
        ("6. Model Performance", "Evaluation design, model table, class errors, interval coverage, importance, "
                                 "booking-window accuracy, chronological vs random.", "model"),
        ("Method, Data & Limitations", "Provenance, audited cleaning steps, methods table, limitations.", "about"),
    ]
    from PIL import Image
    for title, desc, shot in pages_desc:
        img = SHOTS / f"{shot}.png"
        if img.exists():  # keep heading, text and screenshot together on one page
            with Image.open(_trim_screenshot(img)) as im:
                h_img = min(205, 150 * im.height / im.width)
            if pdf.will_page_break(h_img + 28):
                pdf.add_page()
        pdf.h3(title)
        pdf.para(desc, size=9.4)
        pdf.image_card(SHOTS / f"{shot}.png", f"Screenshot: {title} (local app, sky theme).", w=150)

    # ------------------------------------------------------------------ 9 setup
    pdf.h1("9", "Setup, Run & Reproduce")
    pdf.h2("Option A: offline setup (no internet)")
    pdf.numbered([
        "Make sure the dataset CSVs are in `farecast/data/raw/` (`economy.csv`, `business.csv`, `Clean_Dataset.csv`).",
        "Double-click **`setup_offline_windows.bat`**. It creates `.venv` and links it to an existing environment that "
        "already has the packages (default: the Career Compass environment), then runs data preparation and training.",
        "Double-click **`run_app.bat`**. The browser opens at http://localhost:8502.",
    ])
    pdf.h2("Option B: standard setup (downloads packages)")
    pdf.numbered([
        "Install Python 3.10+ (tested on 3.14).",
        "Double-click **`setup_windows.bat`** (creates `.venv`, `pip install -r requirements-dev.txt`, prepares data, trains).",
        "Double-click **`run_app.bat`**.",
    ])
    pdf.h2("Manual commands")
    pdf.code("""
cd farecast
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements-dev.txt          # skip if offline (use setup_offline_windows.bat)
python scripts\\prepare_data.py               # step 1: ~20 s
python scripts\\train_models.py               # step 2: ~2 min  (--quick for a 15% smoke test)
python -m pytest                             # tests
streamlit run app.py                         # app at http://localhost:8502
python scripts\\capture_screenshots.py        # optional: screenshots for the docs (needs Edge)
python scripts\\build_tech_doc.py             # step 3: regenerate this PDF
""")
    pdf.h2("Testing")
    pdf.tbl(["Test file", "Covers"], [
        ["tests/test_data.py", "duration/stops/slot parsing, end-to-end cleaning on a small frame, validation, "
                               "processed dataset properties (300,153 rows, 30 routes)"],
        ["tests/test_analysis.py", "percentiles, booking windows, last-minute premium, comparable-fare widening, "
                                   "weekly decomposition, insights, fare check, anomaly flagging"],
        ["tests/test_models.py", "chronological split, metrics, baseline fallback, all models fit, conformal coverage, "
                                 "predict_one / predict_curve, saved model loads and predicts"],
    ], widths=[1.1, 3])
    pdf.callout(f"Latest run while building this document: **{test_summary}**", "ok" if "passed" in test_summary
                and "failed" not in test_summary else "note", "pytest")
    pdf.h2("Troubleshooting")
    pdf.tbl(["Symptom", "Fix"], [
        ["App says processed data not found", "Run `python scripts/prepare_data.py`"],
        ["App says model not trained", "Run `python scripts/train_models.py`"],
        ["setup_offline_windows.bat cannot find scikit-learn", "Pass the site-packages folder of an environment that has "
                                                              "the packages as the first argument"],
        ["Port 8502 busy (or Career Compass opens)", "Close the other app, or run `streamlit run app.py --server.port 8503`"],
        ["Fonts look different in this PDF", "The builder uses Segoe UI from C:/Windows/Fonts; elsewhere it falls back "
                                             "to Helvetica"],
    ], widths=[1.6, 2.4])

    # ------------------------------------------------------------------ 10 limitations
    pdf.h1("10", "Limitations, Responsible Use & Next Steps")
    pdf.h2("Limitations")
    pdf.bullets([
        "**Historical, not live.** Fares are from February-March 2022 and are not booking quotes.",
        "**Single snapshot.** Booking-window and calendar effects are confounded; seasonality beyond seven weeks "
        "(and events such as holidays) cannot be learned.",
        "**Missing pricing factors.** Seat inventory, fare buckets, demand, promotions and fuel prices are absent.",
        f"**Test horizon.** Test metrics cover flights {sp['test']['days_left'][0]}-{sp['test']['days_left'][1]} days "
        "out; near-departure accuracy is lower (Section 6).",
        "**Interval coverage** is calibrated on held-out data from the same period; under new conditions it may not hold.",
    ])
    pdf.h2("Responsible use")
    pdf.bullets([
        "The app never claims to predict live prices or to tell users when to buy.",
        "Every page shows the data period; estimates always come with a range.",
        "No personal data is processed. The app makes no network calls; Streamlit usage statistics are disabled.",
        "Evaluation numbers are generated by the code and copied into this document automatically, never typed by hand.",
    ])
    pdf.h2("Possible next steps")
    pdf.bullets([
        "Add a second dataset with repeated collection dates to separate booking-window and seasonal effects and "
        "enable true route-level time-series forecasting.",
        "Add XGBoost and SHAP explanations when those packages are available.",
        "Move to SQLite/PostgreSQL if data becomes incremental; expose predictions through a FastAPI endpoint.",
        "Share a common data model with AssetTrace/DataCenter360 only where it makes sense (it does not here).",
    ])

    # ------------------------------------------------------------------ appendix
    pdf.h1("A", "Appendix: Processed Data Dictionary")
    pdf.tbl(["Column", "Type", "Description"], [
        ["flight_date", "date", "Departure date"], ["days_left", "int", "Days between snapshot (10 Feb 2022) and departure"],
        ["day_of_week / is_weekend", "category / bool", "Calendar of the flight date"],
        ["airline", "string", "Air India, AirAsia, GO FIRST, IndiGo, SpiceJet, Vistara"],
        ["flight", "string", "Flight number, e.g. UK-995"],
        ["source_city / destination_city / route", "string", "Bangalore, Chennai, Delhi, Hyderabad, Kolkata, Mumbai"],
        ["class", "ordered category", "Economy, Business"], ["stops", "ordered category", "non-stop, 1 stop, 2+ stops"],
        ["layover", "string / null", "Layover text when the source provided it"],
        ["dep_time / arr_time / dep_hour", "string / int", "Clock times and departure hour"],
        ["departure_slot / arrival_slot", "ordered category", "Six 4-hour slots"],
        ["duration_hours", "float", "Journey duration"], ["price", "int", "Fare in INR"],
    ], widths=[1.6, 1, 2.2])
    pdf.h2("Reproducibility")
    pdf.bullets([
        f"Random seed {config.RANDOM_STATE} for every model and sample.",
        f"Results generated {res['generated_at']} with Python {res['environment']['python']}, scikit-learn "
        f"{res['environment']['sklearn']}, pandas {res['environment']['pandas']}; training runtime {res['runtime_seconds']} s.",
        "Re-running `prepare_data.py`, `train_models.py` and `build_tech_doc.py` regenerates every artefact and this document.",
    ])

    pdf.output(str(OUT))
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    p = build(a.skip_tests)
    print(f"Saved {p}")
