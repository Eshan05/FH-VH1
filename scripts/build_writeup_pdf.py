from __future__ import annotations

import argparse
import re
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    XPreformatted,
)


INK = colors.HexColor("#172033")
MUTED = colors.HexColor("#5D6878")
TEAL = colors.HexColor("#0F766E")
GOLD = colors.HexColor("#C58B22")
PALE_TEAL = colors.HexColor("#EAF6F3")
PALE_GOLD = colors.HexColor("#FFF6DF")
GRID = colors.HexColor("#D9DEE7")
PAPER = colors.HexColor("#FFFFFF")


def inline_markup(text: str) -> str:
    rendered = escape(text)
    rendered = re.sub(
        r"`([^`]+)`",
        lambda match: f'<font name="Courier" color="#7A4D00">{match.group(1)}</font>',
        rendered,
    )
    rendered = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", rendered)
    rendered = re.sub(
        r"&lt;(https?://[^&]+)&gt;",
        lambda match: (
            f'<link href="{match.group(1)}" color="#0F766E">{match.group(1)}</link>'
        ),
        rendered,
    )
    return rendered


def make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=29,
            textColor=INK,
            alignment=TA_LEFT,
            spaceAfter=7 * mm,
        ),
        "deck": ParagraphStyle(
            "Deck",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=MUTED,
            spaceAfter=6 * mm,
        ),
        "h2": ParagraphStyle(
            "Heading2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=18,
            textColor=TEAL,
            spaceBefore=5 * mm,
            spaceAfter=2.5 * mm,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "Heading3",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=14,
            textColor=INK,
            spaceBefore=3.5 * mm,
            spaceAfter=1.5 * mm,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13.2,
            textColor=INK,
            spaceAfter=2.4 * mm,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.1,
            leading=12.8,
            leftIndent=5 * mm,
            firstLineIndent=-3.5 * mm,
            bulletIndent=1.5 * mm,
            textColor=INK,
            spaceAfter=1.7 * mm,
        ),
        "code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7.5,
            leading=10.2,
            leftIndent=3 * mm,
            rightIndent=3 * mm,
            borderColor=GRID,
            borderWidth=0.5,
            borderPadding=3 * mm,
            backColor=colors.HexColor("#F6F7F9"),
            textColor=INK,
            spaceBefore=1.5 * mm,
            spaceAfter=3 * mm,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.1,
            leading=8.5,
            textColor=PAPER,
            alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.1,
            leading=9,
            textColor=INK,
            alignment=TA_CENTER,
        ),
        "eyebrow": ParagraphStyle(
            "Eyebrow",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10,
            textColor=GOLD,
            spaceAfter=2.5 * mm,
        ),
    }


def parse_table(lines: list[str], styles: dict[str, ParagraphStyle], width: float) -> Table:
    rows: list[list[str]] = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append(cells)

    column_count = len(rows[0])
    if column_count >= 6:
        first_width = width * 0.18
    elif column_count >= 4:
        first_width = width * 0.24
    else:
        first_width = width * 0.32
    remaining = (width - first_width) / (column_count - 1)
    column_widths = [first_width, *([remaining] * (column_count - 1))]

    rendered_rows = []
    for row_index, row in enumerate(rows):
        style = styles["table_header"] if row_index == 0 else styles["table_cell"]
        rendered_rows.append([Paragraph(inline_markup(cell), style) for cell in row])

    table = Table(rendered_rows, colWidths=column_widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("GRID", (0, 0), (-1, -1), 0.45, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for row_index in range(1, len(rendered_rows)):
        if row_index % 2 == 0:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index), PALE_TEAL))
    table.setStyle(TableStyle(commands))
    return table


def markdown_story(markdown: str, doc_width: float, deck_text: str) -> list:
    styles = make_styles()
    lines = markdown.splitlines()
    story: list = []
    paragraph_lines: list[str] = []
    first_heading = True
    index = 0

    def flush_paragraph() -> None:
        if paragraph_lines:
            story.append(Paragraph(inline_markup(" ".join(paragraph_lines)), styles["body"]))
            paragraph_lines.clear()

    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            index += 1
            code_lines: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index].rstrip())
                index += 1
            story.append(XPreformatted(escape("\n".join(code_lines)), styles["code"]))
        elif stripped.startswith("|"):
            flush_paragraph()
            table_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            story.append(parse_table(table_lines, styles, doc_width))
            story.append(Spacer(1, 3 * mm))
            continue
        elif stripped.startswith("# "):
            flush_paragraph()
            if first_heading:
                story.append(Paragraph("FLYTBASE VISUAL INTELLIGENCE HACKATHON", styles["eyebrow"]))
                story.append(Paragraph(inline_markup(stripped[2:]), styles["title"]))
                story.append(
                    Paragraph(
                        deck_text,
                        styles["deck"],
                    )
                )
                accent = Table([[""]], colWidths=[doc_width], rowHeights=[2.2])
                accent.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), GOLD)]))
                story.extend([accent, Spacer(1, 4 * mm)])
                first_heading = False
            else:
                story.append(PageBreak())
                story.append(Paragraph(inline_markup(stripped[2:]), styles["title"]))
        elif stripped.startswith("## "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[3:]), styles["h2"]))
        elif stripped.startswith("### "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[4:]), styles["h3"]))
        elif re.match(r"^[-*] ", stripped):
            flush_paragraph()
            story.append(
                Paragraph(inline_markup(stripped[2:]), styles["bullet"], bulletText=chr(8226))
            )
        elif re.match(r"^\d+\. ", stripped):
            flush_paragraph()
            match = re.match(r"^(\d+)\. (.+)$", stripped)
            assert match is not None
            story.append(
                Paragraph(
                    inline_markup(match.group(2)),
                    styles["bullet"],
                    bulletText=f"{match.group(1)}.",
                )
            )
        elif not stripped:
            flush_paragraph()
        else:
            paragraph_lines.append(stripped)
        index += 1

    flush_paragraph()
    return story


def page_chrome(canvas, doc) -> None:
    canvas.saveState()
    page_width, page_height = A4
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, page_height - 15 * mm, page_width - doc.rightMargin, page_height - 15 * mm)
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColor(TEAL)
    canvas.drawString(
        doc.leftMargin,
        page_height - 11.5 * mm,
        getattr(doc, "level_label", "VIDEO INTELLIGENCE HACKATHON"),
    )
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(page_width - doc.rightMargin, 10 * mm, f"PAGE {doc.page}")
    canvas.restoreState()


def build_pdf(source: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown = source.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    title = title_match.group(1) if title_match else "Video Intelligence Submission"
    if title.startswith("L2:"):
        level_label = "LEVEL 2 | OBJECT-LEVEL INSIGHT"
        deck_text = (
            "Solo submission | Track-level classification, colour evidence, and "
            "telemetry-grounded metric kinematics"
        )
    else:
        level_label = "LEVEL 1 | DETECTION & TRACKING"
        deck_text = (
            "Solo submission | Continuous detection, persistent identities, and trajectory "
            "exports from supplied 4K drone footage"
        )
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=21 * mm,
        bottomMargin=17 * mm,
        title=title,
        subject="FlytBase Visual Intelligence Hackathon Level 1 submission",
        author="Solo hackathon submission",
    )
    doc.level_label = level_label
    story = markdown_story(markdown, doc.width, deck_text)
    doc.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the L1 Markdown write-up as PDF.")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_pdf(args.source, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
