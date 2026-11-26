"""Render the page-oriented Markdown notebook using the exported PNG figures."""

import html
import re
from pathlib import Path

from PIL import Image as Raster
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image, KeepInFrame, Paragraph, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
INK = colors.HexColor("#183547")
TEAL = colors.HexColor("#12635C")
MIST = colors.HexColor("#ECF5F4")
W, H = A4
MARGIN = 42
BODY = W - 2 * MARGIN


def fonts():
    for normal, bold in [(Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/segoeuib.ttf")),
                         (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                          Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))]:
        if normal.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont("Notes", str(normal)))
            pdfmetrics.registerFont(TTFont("NotesBold", str(bold)))
            pdfmetrics.registerFontFamily("Notes", normal="Notes", bold="NotesBold")
            return
    raise RuntimeError("Segoe UI or DejaVu Sans is required.")


def paragraph(value, size=12, leading=16.7, bold=False, color=INK):
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = html.escape(value.replace("—", "-").replace("–", "-"))
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    return Paragraph(value, ParagraphStyle("p", fontName="NotesBold" if bold else "Notes",
                                            fontSize=size, leading=leading, textColor=color))


def make_table(lines, page):
    rows = [[column.strip() for column in row.strip("|").split("|")] for row in lines
            if not re.fullmatch(r"[\s|:-]+", row)]
    widths = {
        1: [.29, .71], 2: [.18, .82], 3: [.25, .09, .15, .13, .13, .15, .10],
        4: [.35, .65], 5: [.37, .17, .21, .25], 8: [.31, .10, .28, .15, .16],
        9: [.71, .29], 19: [.24, .08, .22, .12, .11, .11, .12],
        20: [.25, .12, .11, .10, .10, .15, .17],
    }[page]
    assert len(widths) == len(rows[0]), (page, len(rows[0]))
    data = [[paragraph(cell, 10.3, 13.6, i == 0, colors.white if i == 0 else INK)
             for cell in line] for i, line in enumerate(rows)]
    result = Table(data, colWidths=[frac * BODY for frac in widths], hAlign="LEFT")
    result.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), TEAL),
                                 ("ROWBACKGROUNDS", (0,1), (-1,-1), [MIST, colors.white]),
                                 ("VALIGN", (0,0), (-1,-1), "TOP"),
                                 ("LINEBELOW", (0,0), (-1,-1), .4, colors.HexColor("#CCDAD8")),
                                 ("TOPPADDING", (0,0), (-1,-1), 5),
                                 ("BOTTOMPADDING", (0,0), (-1,-1), 5)]))
    return result


def picture(file, cap):
    path = HERE / file
    with Raster.open(path) as raster:
        w, h = raster.size
    scale = min(BODY / w, cap / h)
    return Image(str(path), w * scale, h * scale)


def flowables(lines, page):
    items = []
    caps = {1: 103, 5: 315, 7: 205, 8: 304, 19: 304, 20: 290, 21: 199}
    for block in re.split(r"\n\s*\n", lines.strip()):
        if block.startswith("|"):
            items.append(make_table(block.splitlines(), page))
        elif block.startswith("!["):
            file = re.fullmatch(r"!\[[^\]]+\]\(([^)]+)\)", block).group(1)
            items.append(picture(file, caps.get(page, 300)))
        elif block.startswith("### "):
            items.append(paragraph(block[4:], 15, 19, True, TEAL))
        elif block.startswith("- "):
            items.extend(paragraph("•  " + item[2:]) for item in block.splitlines())
        else:
            items.append(paragraph(block.replace("\n", " "), 12, 16.7))
        items.append(Spacer(1, 8))
    return items


def main():
    fonts()
    markdown = (HERE / "Research_Notebook.md").read_text(encoding="utf-8")
    assert "{{" not in markdown
    pages = re.split(r"\n---\s*\n", markdown.strip())
    pdf = Canvas(str(HERE / "Battery_118_Research_Notebook.pdf"), pagesize=A4)
    pdf.setTitle("Battery 118 | Illustrated Research Notebook")
    for number, page in enumerate(pages, 1):
        title, _, body = page.partition("\n")
        pdf.setFillColor(TEAL)
        pdf.rect(0, H - 7, W, 7, fill=1, stroke=0)
        pdf.setFont("NotesBold", 9)
        pdf.drawString(MARGIN, H - 33, "BATTERY 118  /  ILLUSTRATED RESEARCH NOTEBOOK")
        label = ("PROJECT" if number < 3 else "DATA" if number <= 8 else
                 "EXPERIMENTS" if number <= 18 else "RESULTS")
        pdf.drawRightString(W - MARGIN, H - 33, label)
        heading = paragraph(title[2:], 32 if number == 1 else 24, 35 if number == 1 else 29, True)
        _, height = heading.wrap(BODY, 100)
        top = H - 55 - height
        heading.drawOn(pdf, MARGIN, top)
        top -= 14
        frame = KeepInFrame(BODY, top - 48, flowables(body, number), mode="shrink", hAlign="LEFT")
        _, occupied = frame.wrapOn(pdf, BODY, top - 48)
        shrink = getattr(frame, "_scale", 1)
        if shrink > 1.15:
            raise ValueError(f"Page {number} needs a simpler layout (scale {shrink:.2f})")
        frame.drawOn(pdf, MARGIN, top - occupied)
        pdf.setStrokeColor(colors.HexColor("#C9DBD9"))
        pdf.line(MARGIN, 34, W - MARGIN, 34)
        pdf.setFont("Notes", 9)
        pdf.setFillColor(TEAL)
        pdf.drawString(MARGIN, 19, "30-minute rack temperature-rise forecast")
        pdf.drawRightString(W - MARGIN, 19, f"{number:02} / {len(pages):02}")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    main()
