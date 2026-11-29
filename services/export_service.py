from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from io import BytesIO
from datetime import datetime

def make_pdf(df, explanation, title):
    out = BytesIO()
    doc = SimpleDocTemplate(
        out,
        pagesize=A4,
        rightMargin=14*mm,
        leftMargin=14*mm,
        topMargin=14*mm,
        bottomMargin=14*mm
    )
    styles = getSampleStyleSheet()

    # Custom typography styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        textColor=colors.HexColor('#0d9488'),
        spaceAfter=2
    )
    subtitle_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontSize=9,
        textColor=colors.HexColor('#475569'),
        spaceAfter=10
    )
    h2_style = ParagraphStyle(
        'Heading2Custom',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        textColor=colors.HexColor('#0f766e'),
        spaceBefore=10,
        spaceAfter=6
    )
    meta_label = ParagraphStyle(
        'MetaLabel',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        textColor=colors.HexColor('#1e293b')
    )
    meta_val = ParagraphStyle(
        'MetaVal',
        parent=styles['Normal'],
        fontSize=8.5,
        textColor=colors.HexColor('#475569')
    )
    body_style = ParagraphStyle(
        'BodyCustom',
        parent=styles['BodyText'],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor('#334155')
    )
    disclaimer_style = ParagraphStyle(
        'DisclaimerText',
        parent=styles['Italic'],
        fontSize=7.5,
        leading=10.5,
        textColor=colors.HexColor('#991b1b')
    )

    story = [
        Paragraph("MediExplain AI — Clinical Lab Report Explainer", title_style),
        Paragraph("AI-Assisted Educational Health Literacy & Safety Guardrail Summary", subtitle_style),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#0d9488'), spaceBefore=2, spaceAfter=8)
    ]

    total_tests = len(df) if df is not None else 0
    outside_range = 0
    if df is not None and not df.empty and "status" in df.columns:
        outside_range = int(df["status"].isin(["Below Report Range", "Above Report Range"]).sum())

    meta_content = [
        [
            Paragraph("<b>Analyzed Document:</b>", meta_label),
            Paragraph(f"{title}", meta_val),
            Paragraph("<b>Generated On:</b>", meta_label),
            Paragraph(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), meta_val)
        ],
        [
            Paragraph("<b>Total Parameters:</b>", meta_label),
            Paragraph(f"{total_tests} tests extracted", meta_val),
            Paragraph("<b>Range Deviations:</b>", meta_label),
            Paragraph(f"<b>{outside_range}</b> flagged outside reference range", meta_val)
        ]
    ]
    meta_table = Table(meta_content, colWidths=[38*mm, 52*mm, 38*mm, 52*mm])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f0fdfa')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#99f6e4')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # Results Table
    story.append(Paragraph("Laboratory Test Results & Biological Reference Status", h2_style))
    table_data = [["Test Name", "Measured Value", "Unit", "Biological Reference", "Status Flag"]]
    
    if df is not None and not df.empty:
        for _, r in df.iterrows():
            stat = str(r.get("status", "Unable to Determine"))
            table_data.append([
                str(r.get("test_name", ""))[:32],
                str(r.get("value", "")),
                str(r.get("unit", "")),
                str(r.get("reference_range", "")),
                stat
            ])
    
    res_table = Table(table_data, colWidths=[55*mm, 30*mm, 25*mm, 40*mm, 30*mm], repeatRows=1)
    t_style = [
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f766e')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 8),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')]),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]

    # Row color accents based on status
    if df is not None and not df.empty:
        for idx, r in enumerate(df.itertuples(), start=1):
            st_val = getattr(r, "status", "")
            if st_val == "Above Report Range":
                t_style.append(('TEXTCOLOR', (4, idx), (4, idx), colors.HexColor('#b91c1c')))
                t_style.append(('FONTNAME', (4, idx), (4, idx), 'Helvetica-Bold'))
            elif st_val == "Below Report Range":
                t_style.append(('TEXTCOLOR', (4, idx), (4, idx), colors.HexColor('#b45309')))
                t_style.append(('FONTNAME', (4, idx), (4, idx), 'Helvetica-Bold'))
            elif st_val == "Within Report Range":
                t_style.append(('TEXTCOLOR', (4, idx), (4, idx), colors.HexColor('#047857')))

    res_table.setStyle(TableStyle(t_style))
    story.append(res_table)
    story.append(Spacer(1, 10))

    # Explanation Section
    story.append(Paragraph("Clinical Knowledge Synthesis & AI Explanation", h2_style))
    safe_exp = (explanation or "No explanation generated.") \
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
    story.append(Paragraph(safe_exp, body_style))
    story.append(Spacer(1, 10))

    # Safety Notice Banner
    disc_data = [[
        Paragraph(
            "<b>STRICT MEDICAL SAFETY NOTICE:</b> This explainer report is strictly for educational and health literacy purposes. "
            "It does NOT provide medical diagnosis, treatment recommendations, or drug prescriptions. "
            "Laboratory reference intervals depend on patient demographics, assay methodologies, and clinical presentation. "
            "Always consult your primary care physician or a qualified healthcare specialist for diagnosis.",
            disclaimer_style
        )
    ]]
    disc_table = Table(disc_data, colWidths=[180*mm])
    disc_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#fef2f2')),
        ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#fecaca')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(disc_table)

    doc.build(story)
    return out.getvalue()
