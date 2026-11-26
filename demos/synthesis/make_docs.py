#!/usr/bin/env python3
"""Render the frozen, LLM-synthesized demo content into PDFs/CSV (deterministic)."""
import csv
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import content_hr as hr  # noqa: E402
import content_spares as sp  # noqa: E402

ROOT = HERE.parent


def pdf(path: Path, doc):
    title, subtitle, sections = doc
    ss = getSampleStyleSheet()
    story = [Paragraph(title, ss["Title"]), Paragraph(subtitle, ss["Italic"]), Spacer(1, 12)]
    for head, body in sections:
        story.append(Paragraph(head, ss["Heading2"]))
        for para in body.split("\n"):
            story.append(Paragraph(para.strip(), ss["BodyText"]))
            story.append(Spacer(1, 4))
    SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Bluefin Shipmanagement (fictional)").build(story)
    print("wrote", path)


def main():
    hr_dir = ROOT / "hr_policy" / "docs"
    hr_dir.mkdir(parents=True, exist_ok=True)
    pdf(hr_dir / "HR-POL-03_Leave_Policy.pdf", hr.LEAVE)
    pdf(hr_dir / "FIN-HR-07_Travel_and_Expense_Policy.pdf", hr.TRAVEL)
    pdf(hr_dir / "HR-POL-05_Working_Hours_Hybrid_Grievance.pdf", hr.WORK)

    sp_dir = ROOT / "ship_spares" / "docs"
    sp_dir.mkdir(parents=True, exist_ok=True)
    with open(sp_dir / "spares_catalogue.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(sp.COLUMNS)
        for r in sp.ROWS:
            w.writerow([f"{v:.2f}" if isinstance(v, float) else v for v in r])
    print("wrote", sp_dir / "spares_catalogue.csv")
    pdf(sp_dir / "SUP-A_MarineTech_Spares_Terms.pdf", sp.SUP_A)
    pdf(sp_dir / "SUP-B_Kochi_Marine_Engineering_Terms.pdf", sp.SUP_B)
    pdf(sp_dir / "TP-04_Technical_Purchasing_Procedure.pdf", sp.TP04)


if __name__ == "__main__":
    main()
