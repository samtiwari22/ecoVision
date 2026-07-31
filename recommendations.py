"""
recommendations.py
===================
EcoVision AI - Smart Waste Classification & Recycling Assistant

This module contains:
    - A structured recycling knowledge base for each waste category
    - A function to retrieve recommendations for a predicted class
    - A PDF report generator (using ReportLab) that produces a
      downloadable summary of the prediction and recycling guidance

Author: EcoVision AI Team
"""

from __future__ import annotations

import os
import io
from datetime import datetime
from typing import Dict, List, Optional

from PIL import Image

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as RLImage,
    Table,
    TableStyle,
)
from reportlab.lib.enums import TA_CENTER


# ------------------------------------------------------------------
# Recycling Knowledge Base
# ------------------------------------------------------------------
# Each entry follows a consistent schema so it can be rendered
# identically in both the Streamlit app and the PDF report.

RECYCLING_KNOWLEDGE_BASE: Dict[str, Dict[str, object]] = {
    "cardboard": {
        "display_name": "Cardboard",
        "recyclable": True,
        "bin": "Blue / Green Recycling Bin (Paper & Cardboard)",
        "decomposition_time": "2 months",
        "preparation": [
            "Flatten all boxes to save space",
            "Remove tape, staples, and plastic labels",
            "Keep cardboard dry and free of food residue",
        ],
        "recycling_process": (
            "Collected cardboard is shredded, mixed with water to form pulp, "
            "cleaned of contaminants, and rolled into new sheets of recycled cardboard or paperboard."
        ),
        "recycled_products": ["New cardboard boxes", "Paper packaging", "Egg cartons", "Paperboard"],
        "environmental_impact": (
            "Recycling cardboard saves trees, reduces landfill volume, and uses "
            "significantly less energy than producing new cardboard from raw pulp."
        ),
        "sustainability_tips": [
            "Reuse boxes for storage or shipping before recycling",
            "Break down boxes to reduce collection truck trips",
        ],
    },
    "glass": {
        "display_name": "Glass",
        "recyclable": True,
        "bin": "Green Recycling Bin (Glass)",
        "decomposition_time": "1 million years (if not recycled)",
        "preparation": [
            "Rinse out food or liquid residue",
            "Remove caps, lids, and corks",
            "Separate by color if required by local facility",
        ],
        "recycling_process": (
            "Glass is crushed into cullet, melted at high temperature, and molded "
            "into new glass containers — a process that can be repeated indefinitely "
            "without loss of quality."
        ),
        "recycled_products": ["New glass bottles", "Jars", "Fiberglass insulation", "Decorative tiles"],
        "environmental_impact": (
            "Glass never biodegrades, so recycling it is critical. Recycled glass "
            "reduces raw material extraction and cuts energy use in furnaces significantly."
        ),
        "sustainability_tips": [
            "Choose reusable glass containers over single-use ones",
            "Never throw glass in general trash — it can injure waste workers",
        ],
    },
    "metal": {
        "display_name": "Metal",
        "recyclable": True,
        "bin": "Yellow / Blue Recycling Bin (Metals & Cans)",
        "decomposition_time": "50-200 years",
        "preparation": [
            "Rinse cans to remove food residue",
            "Crush cans to save space if permitted locally",
            "Separate aluminum from steel/tin if required",
        ],
        "recycling_process": (
            "Metal is sorted by type using magnets and eddy currents, shredded, "
            "melted down in furnaces, and cast into new metal ingots or sheets."
        ),
        "recycled_products": ["New cans", "Automotive parts", "Construction materials", "Appliances"],
        "environmental_impact": (
            "Recycling aluminum uses up to 95% less energy than producing it from "
            "raw bauxite ore, making metal one of the most valuable recyclables."
        ),
        "sustainability_tips": [
            "Aluminum cans can be recycled indefinitely without quality loss",
            "Collect and consolidate metal scraps for bulk recycling",
        ],
    },
    "paper": {
        "display_name": "Paper",
        "recyclable": True,
        "bin": "Blue Recycling Bin (Paper)",
        "decomposition_time": "2-6 weeks",
        "preparation": [
            "Keep paper dry and clean of food or grease",
            "Remove plastic windows from envelopes",
            "Shred sensitive documents before recycling if needed",
        ],
        "recycling_process": (
            "Paper is pulped in water, screened to remove contaminants like staples, "
            "bleached if needed, and pressed into new sheets of recycled paper."
        ),
        "recycled_products": ["Newspapers", "Notebooks", "Tissue paper", "Paper bags"],
        "environmental_impact": (
            "Recycling paper reduces deforestation, saves water compared to virgin "
            "paper production, and lowers landfill methane emissions."
        ),
        "sustainability_tips": [
            "Print double-sided to reduce paper consumption",
            "Opt for digital documents when possible",
        ],
    },
    "plastic": {
        "display_name": "Plastic",
        "recyclable": True,
        "bin": "Blue Recycling Bin (Plastics)",
        "decomposition_time": "450 years",
        "preparation": [
            "Wash the bottle or container thoroughly",
            "Remove the cap (recycle separately if required)",
            "Compress the bottle to reduce volume",
        ],
        "recycling_process": (
            "Plastic is sorted by resin type, shredded into flakes, washed, melted, "
            "and extruded into pellets that are used as raw material for new products."
        ),
        "recycled_products": ["Polyester fiber (clothing)", "Park benches", "Packaging material", "Plastic lumber"],
        "environmental_impact": (
            "Improperly discarded plastic can release microplastics into soil and "
            "waterways, harming marine life and entering the food chain."
        ),
        "sustainability_tips": [
            "Switch to reusable bottles and bags where possible",
            "Check resin codes (1-7) to confirm local recyclability",
        ],
    },
    "trash": {
        "display_name": "Trash (General / Non-Recyclable Waste)",
        "recyclable": False,
        "bin": "Black / General Waste Bin",
        "decomposition_time": "Varies (often centuries for synthetic materials)",
        "preparation": [
            "Ensure the item is genuinely non-recyclable before discarding",
            "Wrap sharp or hazardous items safely",
            "Check for hazardous waste disposal programs if applicable",
        ],
        "recycling_process": (
            "General trash is typically sent to landfills or waste-to-energy "
            "incineration facilities, as it cannot be processed through standard "
            "recycling streams."
        ),
        "recycled_products": ["Not applicable - typically landfilled or incinerated"],
        "environmental_impact": (
            "Non-recyclable waste contributes to landfill overflow and greenhouse "
            "gas emissions. Reducing consumption of non-recyclable materials is key."
        ),
        "sustainability_tips": [
            "Avoid single-use, non-recyclable products where possible",
            "Check with local waste authorities for special disposal programs",
        ],
    },
}


def get_recommendation(predicted_class: str) -> Dict[str, object]:
    """Retrieve the recycling recommendation for a predicted waste class.

    Args:
        predicted_class: The class label predicted by the model
            (e.g., "plastic", "glass"). Case-insensitive.

    Returns:
        A dictionary containing the full recycling guide for that class.

    Raises:
        KeyError: If the predicted class is not found in the knowledge base.
    """
    key = predicted_class.strip().lower()
    if key not in RECYCLING_KNOWLEDGE_BASE:
        raise KeyError(
            f"No recycling recommendation found for class '{predicted_class}'. "
            f"Valid classes are: {list(RECYCLING_KNOWLEDGE_BASE.keys())}"
        )
    return RECYCLING_KNOWLEDGE_BASE[key]


# ------------------------------------------------------------------
# PDF Report Generation
# ------------------------------------------------------------------

def generate_pdf_report(
    image: Image.Image,
    predicted_class: str,
    confidence: float,
    output_path: Optional[str] = None,
) -> str:
    """Generate a downloadable PDF report summarizing a waste prediction.

    The report includes the uploaded image, the predicted category,
    confidence score, and the full recycling recommendation (bin,
    preparation steps, recycling process, recycled products, environmental
    impact, and sustainability tips), along with a timestamp.

    Args:
        image: The PIL Image that was classified.
        predicted_class: The predicted waste category label.
        confidence: Model confidence for the top prediction (0-100).
        output_path: Optional path to save the PDF. If None, a path inside
            the `reports/` directory is generated automatically.

    Returns:
        The file path of the generated PDF report.

    Raises:
        ValueError: If report generation fails.
    """
    try:
        recommendation = get_recommendation(predicted_class)

        if output_path is None:
            os.makedirs("reports", exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join("reports", f"ecovision_report_{timestamp}.pdf")

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "TitleStyle",
            parent=styles["Title"],
            fontSize=20,
            textColor=colors.HexColor("#1B5E20"),
            alignment=TA_CENTER,
        )
        heading_style = ParagraphStyle(
            "HeadingStyle",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#2E7D32"),
            spaceBefore=12,
            spaceAfter=6,
        )
        body_style = styles["BodyText"]

        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            topMargin=1.5 * cm,
            bottomMargin=1.5 * cm,
            leftMargin=2 * cm,
            rightMargin=2 * cm,
        )

        story: List[object] = []

        # Title
        story.append(Paragraph("🌍 EcoVision AI - Waste Classification Report", title_style))
        story.append(Spacer(1, 0.3 * cm))
        story.append(
            Paragraph(
                f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                ParagraphStyle("Date", parent=body_style, alignment=TA_CENTER, textColor=colors.grey),
            )
        )
        story.append(Spacer(1, 0.6 * cm))

        # Uploaded image
        image_buffer = io.BytesIO()
        image.convert("RGB").save(image_buffer, format="PNG")
        image_buffer.seek(0)
        rl_image = RLImage(image_buffer, width=8 * cm, height=8 * cm)
        rl_image.hAlign = "CENTER"
        story.append(rl_image)
        story.append(Spacer(1, 0.5 * cm))

        # Prediction summary table
        summary_data = [
            ["Predicted Category", recommendation["display_name"]],
            ["Confidence Score", f"{confidence:.1f}%"],
            ["Recyclable", "Yes" if recommendation["recyclable"] else "No"],
            ["Recommended Bin", recommendation["bin"]],
            ["Decomposition Time", recommendation["decomposition_time"]],
        ]
        summary_table = Table(summary_data, colWidths=[6 * cm, 9 * cm])
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8F5E9")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(summary_table)
        story.append(Spacer(1, 0.5 * cm))

        # Preparation steps
        story.append(Paragraph("Preparation Before Disposal", heading_style))
        for step in recommendation["preparation"]:
            story.append(Paragraph(f"• {step}", body_style))
        story.append(Spacer(1, 0.3 * cm))

        # Recycling process
        story.append(Paragraph("Recycling Process", heading_style))
        story.append(Paragraph(str(recommendation["recycling_process"]), body_style))
        story.append(Spacer(1, 0.3 * cm))

        # Recycled products
        story.append(Paragraph("Products That Can Be Made After Recycling", heading_style))
        for product in recommendation["recycled_products"]:
            story.append(Paragraph(f"• {product}", body_style))
        story.append(Spacer(1, 0.3 * cm))

        # Environmental impact
        story.append(Paragraph("Environmental Impact", heading_style))
        story.append(Paragraph(str(recommendation["environmental_impact"]), body_style))
        story.append(Spacer(1, 0.3 * cm))

        # Sustainability tips
        story.append(Paragraph("Sustainability Tips", heading_style))
        for tip in recommendation["sustainability_tips"]:
            story.append(Paragraph(f"• {tip}", body_style))

        story.append(Spacer(1, 0.8 * cm))
        story.append(
            Paragraph(
                "Generated by EcoVision AI - Smart Waste Classification & Recycling Assistant",
                ParagraphStyle("Footer", parent=body_style, alignment=TA_CENTER, textColor=colors.grey, fontSize=8),
            )
        )

        doc.build(story)
        return output_path

    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Failed to generate PDF report: {exc}") from exc
