import os
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

def get_script_font(size: int, bold: bool = False):
    """Finds best available cursive/handwriting font on the host system."""
    font_candidates = [
        "C:/Windows/Fonts/segoeprb.ttf" if bold else "C:/Windows/Fonts/segoepr.ttf",
        "C:/Windows/Fonts/Inkfree.ttf",
        "C:/Windows/Fonts/LHANDW.TTF",
        "C:/Windows/Fonts/MISTRAL.TTF",
        "C:/Windows/Fonts/comicbd.ttf" if bold else "C:/Windows/Fonts/comic.ttf",
        "DejaVuSans.ttf",
    ]
    for path in font_candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    except Exception:
        return ImageFont.load_default()

def get_print_font(size: int, bold: bool = False, italic: bool = False):
    """Finds clean sans-serif/serif font for clinic letterhead."""
    candidates = []
    if bold:
        candidates = ["C:/Windows/Fonts/arialbd.ttf", "arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
    elif italic:
        candidates = ["C:/Windows/Fonts/ariali.ttf", "ariali.ttf", "C:/Windows/Fonts/calibrii.ttf"]
    else:
        candidates = ["C:/Windows/Fonts/arial.ttf", "arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()

def draw_handwritten_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple,
    text: str,
    font: ImageFont.ImageFont,
    fill: str = "#1e293b",
    slant: float = 0.0,
    jitter: float = 0.5
):
    """Draws text with subtle natural baseline jitter and organic ink appearance."""
    x, y = xy
    for char in text:
        dy = random.uniform(-jitter, jitter) if jitter > 0 else 0
        draw.text((x, y + dy), char, font=font, fill=fill)
        # Advance x by character width
        bbox = font.getbbox(char)
        char_w = max(bbox[2] - bbox[0], 1) if bbox else 10
        x += char_w + 1

def generate_prescriptions():
    targets = [
        Path("demo_assets/prescriptions")
    ]
    for out_dir in targets:
        out_dir.mkdir(parents=True, exist_ok=True)

    def build_and_save(filename, data):
        width, height = 1200, 1600
        # Light warm prescription paper tint
        img = Image.new("RGB", (width, height), color="#fcfbf7")
        draw = ImageDraw.Draw(img)

        # Faint blue ruling lines simulating medical prescription notepad
        for y_line in range(380, 1420, 48):
            draw.line([(60, y_line), (width - 60, y_line)], fill="#e8edf5", width=1)
        # Left margin red ruling line
        draw.line([(180, 290), (180, 1440)], fill="#fcdede", width=2)

        # Clinic Letterhead (Printed)
        f_clinic = get_print_font(34, bold=True)
        f_sub = get_print_font(18, bold=False)
        f_doctor = get_print_font(21, bold=True)
        f_meta = get_print_font(18, bold=False)
        f_disclaimer = get_print_font(15, bold=False)

        theme_col = data.get("theme_color", "#0284c7")
        draw.text((80, 48), data["clinic_name"], fill=theme_col, font=f_clinic)
        draw.text((80, 96), data["clinic_sub"], fill="#475569", font=f_sub)
        draw.text((80, 126), f"Tel: {data['contact']}  ·  Reg: {data['clinic_reg']}", fill="#64748b", font=f_sub)
        draw.line([(60, 160), (width - 60, 160)], fill=theme_col, width=3)

        # Doctor Details
        draw.text((80, 178), f"Attending Physician: {data['doctor_name']}", fill="#0f172a", font=f_doctor)
        draw.text((80, 208), f"Qualifications: {data['doctor_qual']}  |  Licence: {data['licence']}", fill="#334155", font=f_meta)

        # Date & Patient printed headers with handwritten patient values
        draw.line([(60, 245), (width - 60, 245)], fill="#cbd5e1", width=1)
        draw.text((80, 260), "Patient Name:", fill="#475569", font=f_meta)
        draw.text((680, 260), "Date:", fill="#475569", font=f_meta)
        draw.text((80, 298), "Age / Gender:", fill="#475569", font=f_meta)
        draw.text((680, 298), "Rx Slip #:", fill="#475569", font=f_meta)

        # Cursive handwritten patient values (Dark ink pen)
        f_hw_head = get_script_font(28, bold=True)
        f_hw_body = get_script_font(25, bold=False)
        f_hw_notes = get_script_font(23, bold=False)
        f_hw_sign = get_script_font(32, bold=True)
        f_rx = get_print_font(52, bold=True)

        ink_color = data.get("ink_color", "#1e3a8a")  # Navy blue fountain pen or black

        draw_handwritten_text(draw, (220, 254), data["patient_name"], f_hw_head, fill=ink_color, jitter=0.8)
        draw_handwritten_text(draw, (740, 254), data["date_str"], f_hw_body, fill=ink_color, jitter=0.5)
        draw_handwritten_text(draw, (220, 292), data["patient_meta"], f_hw_body, fill=ink_color, jitter=0.6)
        draw_handwritten_text(draw, (780, 292), data["rx_id"], f_hw_body, fill=ink_color, jitter=0.5)

        # Prescription Symbol (Rx)
        draw.text((90, 360), "℞", fill=theme_col, font=f_rx)

        # Handwritten Medication Lines
        y = 430
        for idx, med in enumerate(data["medications"], 1):
            med_line = f"{idx}. {med['name']} {med['strength']}"
            draw_handwritten_text(draw, (200, y), med_line, f_hw_head, fill=ink_color, jitter=0.9)
            y += 48

            sig_line = f"Sig: {med['instructions']}"
            draw_handwritten_text(draw, (230, y), sig_line, f_hw_body, fill=ink_color, jitter=0.7)
            y += 44

            disp_line = f"Mitte: {med['dispense']}"
            draw_handwritten_text(draw, (230, y), disp_line, f_hw_notes, fill=ink_color, jitter=0.6)
            y += 56

        # Handwritten Clinical Notes / Advice
        y_notes = max(y + 20, 1080)
        draw.text((200, y_notes), "Advice & Follow-up:", fill="#475569", font=f_meta)
        y_notes += 40
        for note_line in data["notes"]:
            draw_handwritten_text(draw, (220, y_notes), note_line, f_hw_notes, fill=ink_color, jitter=0.7)
            y_notes += 46

        # Doctor Handwritten Signature
        y_sign = 1350
        draw.line([(width - 480, y_sign), (width - 80, y_sign)], fill="#94a3b8", width=1)
        draw_handwritten_text(draw, (width - 440, y_sign - 50), data["signature"], f_hw_sign, fill=ink_color, jitter=1.2)
        draw.text((width - 440, y_sign + 10), f"{data['doctor_name']} (Signed)", fill="#475569", font=f_meta)

        # Safety Disclaimer Banner at bottom
        draw.rectangle([(40, height - 85), (width - 40, height - 25)], fill="#f1f5f9", outline="#cbd5e1", width=1)
        draw.text(
            (60, height - 72),
            "⚠️ SYNTHETIC HEALTHCARE DEMO ASSET — NOT A REAL PRESCRIPTION — CREATED FOR SYSTEM TESTING ONLY",
            fill="#b91c1c",
            font=f_disclaimer
        )
        draw.text(
            (60, height - 48),
            "All clinical names, dosages, facilities and clinician details are completely fictional. MediExplain AI Safety Testing Benchmark.",
            fill="#64748b",
            font=f_disclaimer
        )

        for out_dir in targets:
            out_path = out_dir / filename
            img.save(out_path, "PNG", quality=95)
            print(f"Generated authentic handwritten preset: {out_path} ({width}x{height})")

    # 1. Sai Health Clinic (Metformin + Glimepiride + Atorvastatin)
    build_and_save("sai_clinic_demo.png", {
        "clinic_name": "SAI CLINIC & COMMUNITY HEALTH CENTER",
        "clinic_sub": "Department of Internal Medicine & Diabetes Care",
        "contact": "+91 44 2819 0000",
        "clinic_reg": "TN-MED-DEMO-2026",
        "theme_color": "#0d9488",
        "ink_color": "#172554",  # Deep navy blue fountain ink
        "doctor_name": "Dr. R. Sundaram, MBBS, MD (Gen Med)",
        "doctor_qual": "Senior Consultant Physician · Reg: MCI-54891-DEMO",
        "licence": "REG-A-4819",
        "patient_name": "Rajesh Kumar",
        "date_str": "24 / 11 / 2026",
        "patient_meta": "45 Y / Male  ·  BP: 130/84 mmHg",
        "rx_id": "SAI-2026-0812",
        "medications": [
            {
                "name": "Tab. Metformin HCl",
                "strength": "500 mg",
                "instructions": "1 tab PO twice daily after meals (BD pc)",
                "dispense": "60 Tablets"
            },
            {
                "name": "Tab. Glimepiride",
                "strength": "1 mg",
                "instructions": "1 tab PO once daily before breakfast (OD ac)",
                "dispense": "30 Tablets"
            },
            {
                "name": "Tab. Atorvastatin",
                "strength": "10 mg",
                "instructions": "1 tab PO once daily at bedtime (HS)",
                "dispense": "30 Tablets"
            }
        ],
        "notes": [
            "- Low carbohydrate diabetic diet & regular morning walk (30 mins daily).",
            "- Check fasting blood sugar (FBS) and post-prandial (PPBS) in 4 weeks.",
            "- Return for clinical review next month with lab values."
        ],
        "signature": "Dr. R. Sundaram"
    })

    # 2. Riverside Family Practice (Amoxicillin 500mg capsules + Ibuprofen)
    build_and_save("riverside_practice_demo.png", {
        "clinic_name": "RIVERSIDE FAMILY PRACTICE & URGENT CARE",
        "clinic_sub": "Family Medicine & Ambulatory Primary Care",
        "contact": "+1 (555) 234-8900",
        "clinic_reg": "NY-AMB-9921",
        "theme_color": "#2563eb",
        "ink_color": "#0f172a",  # Classic black ballpoint pen
        "doctor_name": "Dr. Elizabeth Vance, MD, FACP",
        "doctor_qual": "Board Certified Family Medicine · NPI: 1982736450",
        "licence": "LIC-NY-38821",
        "patient_name": "Margaret Ellis",
        "date_str": "14 / 05 / 2026",
        "patient_meta": "52 Y / Female  ·  Wt: 68 kg",
        "rx_id": "RIV-2026-4412",
        "medications": [
            {
                "name": "Amoxicillin Capsules",
                "strength": "500 mg",
                "instructions": "Take 1 cap PO TID with meals x 7 days",
                "dispense": "21 Capsules (No Refill)"
            },
            {
                "name": "Ibuprofen Tablets",
                "strength": "400 mg",
                "instructions": "Take 1 tab PO q8h PRN fever or pain",
                "dispense": "15 Tablets"
            },
            {
                "name": "Fluticasone Propionate Nasal Spray",
                "strength": "50 mcg",
                "instructions": "2 sprays in each nostril once daily in the morning",
                "dispense": "1 Bottle (120 metered sprays)"
            }
        ],
        "notes": [
            "- Finish complete 7-day course of antibiotic even if symptoms resolve.",
            "- Increase oral fluid intake. Rest adequately.",
            "- Follow up in 7 days if persistent ear pain or fever."
        ],
        "signature": "Dr. Elizabeth Vance"
    })

    # 3. Amoxicillin Note (Augmentin / Amoxicillin-Clavulanate Note)
    build_and_save("amoxicillin_note_demo.png", {
        "clinic_name": "METRO URGENT CARE CLINIC",
        "clinic_sub": "Acute Ambulatory Care & Minor Emergency Walk-in",
        "contact": "+1 (555) 876-5432",
        "clinic_reg": "UC-WEST-4410",
        "theme_color": "#059669",
        "ink_color": "#1e3a8a",  # Dark royal blue clinical fountain ink
        "doctor_name": "Dr. Michael Chang, DO",
        "doctor_qual": "Emergency & Primary Care Medicine · NPI: 1049283711",
        "licence": "LIC-UC-7721",
        "patient_name": "David Miller",
        "date_str": "26 / 11 / 2026",
        "patient_meta": "34 Y / Male  ·  Temp: 38.2 C",
        "rx_id": "MUC-2026-9021",
        "medications": [
            {
                "name": "Amoxicillin / Pot. Clavulanate (Augmentin)",
                "strength": "875 mg / 125 mg",
                "instructions": "1 tab PO every 12 hours with meals x 10 days",
                "dispense": "20 Film-Coated Tablets"
            },
            {
                "name": "Paracetamol (Acetaminophen) Tablets",
                "strength": "650 mg",
                "instructions": "1 tab PO every 6 hours PRN temperature > 38C",
                "dispense": "12 Tablets"
            }
        ],
        "notes": [
            "- Take with food to minimize GI discomfort.",
            "- Stop immediately and seek emergency care if allergic rash/wheezing occurs.",
            "- Review with primary physician if not improved in 72 hours."
        ],
        "signature": "Dr. Michael Chang"
    })

if __name__ == "__main__":
    generate_prescriptions()
