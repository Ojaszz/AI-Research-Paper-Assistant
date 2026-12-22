"""Export summaries, comparisons, findings, and chats to PDF and TXT."""

import io
from datetime import datetime
from typing import List, Dict

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
)
from reportlab.lib import colors


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def export_to_text(title: str, sections: List[Dict[str, str]]) -> str:
    """Build plain-text export content."""
    lines = [title, "=" * len(title), f"Generated: {_timestamp()}", ""]
    for section in sections:
        lines.append(section.get("heading", ""))
        lines.append("-" * len(section.get("heading", "")))
        lines.append(section.get("content", ""))
        lines.append("")
    return "\n".join(lines)


def export_to_pdf(title: str, sections: List[Dict[str, str]]) -> bytes:
    """Build a PDF export and return its bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                            leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                            topMargin=0.9 * inch, bottomMargin=0.9 * inch)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ExportTitle", parent=styles["Title"], fontSize=18, spaceAfter=14,
        textColor=colors.HexColor("#1f2937"),
    )
    heading_style = ParagraphStyle(
        "ExportHeading", parent=styles["Heading2"], fontSize=13, spaceBefore=12,
        spaceAfter=6, textColor=colors.HexColor("#111827"),
    )
    body_style = ParagraphStyle(
        "ExportBody", parent=styles["BodyText"], fontSize=10, spaceAfter=8,
        leading=14,
    )
    meta_style = ParagraphStyle(
        "ExportMeta", parent=styles["BodyText"], fontSize=9, textColor=colors.HexColor("#6b7280"),
    )

    story = [Paragraph(title, title_style),
             Paragraph(f"Generated: {_timestamp()}", meta_style),
             Spacer(1, 14)]

    for section in sections:
        heading = section.get("heading", "")
        content = section.get("content", "")
        story.append(Paragraph(heading, heading_style))
        # Split content into paragraphs for nicer wrapping.
        for para in content.split("\n"):
            if para.strip():
                story.append(Paragraph(para, body_style))
            else:
                story.append(Spacer(1, 6))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def export_summary(summary_text: str, paper_name: str) -> Dict[str, bytes]:
    """Export a single paper summary. Returns {'txt': bytes, 'pdf': bytes}."""
    title = f"Research Summary — {paper_name}"
    sections = [{"heading": "Summary", "content": summary_text}]
    return {
        "txt": export_to_text(title, sections).encode("utf-8"),
        "pdf": export_to_pdf(title, sections),
    }


def export_comparison(comparison_rows: List[Dict]) -> Dict[str, bytes]:
    """Export a multi-paper comparison table."""
    title = "Multi-Paper Comparison"
    headings = ["Paper", "Objective", "Methodology", "Algorithms",
                "Datasets", "Results", "Limitations"]
    table_data = [headings]
    for row in comparison_rows:
        table_data.append([
            row.get("name", "Unknown"),
            row.get("objective", "Not specified"),
            row.get("methodology", "Not specified"),
            row.get("algorithms", "Not specified"),
            row.get("datasets", "Not specified"),
            row.get("results", "Not specified"),
            row.get("limitations", "Not specified"),
        ])

    content = ""
    for i, row in enumerate(comparison_rows, 1):
        content += f"{i}. {row.get('name', 'Unknown')}\n"
        content += f"   Objective: {row.get('objective', 'Not specified')}\n"
        content += f"   Methodology: {row.get('methodology', 'Not specified')}\n"
        content += f"   Algorithms: {row.get('algorithms', 'Not specified')}\n"
        content += f"   Datasets: {row.get('datasets', 'Not specified')}\n"
        content += f"   Results: {row.get('results', 'Not specified')}\n"
        content += f"   Limitations: {row.get('limitations', 'Not specified')}\n\n"

    sections = [{"heading": "Comparison", "content": content}]

    # Build a PDF with a table for readability.
    buffer = io.BytesIO()
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch

    doc = SimpleDocTemplate(buffer, pagesize=letter,
                            leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], fontSize=16, spaceAfter=12)
    cell_style = ParagraphStyle("C", parent=styles["BodyText"], fontSize=7.5, leading=9)

    story = [Paragraph(title, title_style),
             Paragraph(f"Generated: {_timestamp()}", styles["BodyText"]),
             Spacer(1, 12)]

    table = Table([[Paragraph(str(c), cell_style) for c in row] for row in table_data],
                  repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(table)
    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    return {
        "txt": export_to_text(title, sections).encode("utf-8"),
        "pdf": pdf_bytes,
    }


def export_chat(messages: List[Dict[str, str]]) -> Dict[str, bytes]:
    """Export chat conversation history."""
    title = "Chat Conversation Export"
    lines = []
    for msg in messages:
        role = msg.get("role", "unknown").title()
        content = msg.get("content", "")
        lines.append(f"[{role}] {content}")
        lines.append("")
    sections = [{"heading": "Conversation", "content": "\n".join(lines)}]
    return {
        "txt": export_to_text(title, sections).encode("utf-8"),
        "pdf": export_to_pdf(title, sections),
    }
