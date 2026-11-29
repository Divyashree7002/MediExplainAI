import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def generate_prescriptions():
    out_dir = Path("demo_assets/prescriptions")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Helper to draw clean structured clinical prescription
    def create_prescription_image(
        filename: str,
        clinic_name: str,
        clinic_sub: str,
        doctor_info: str,
        contact_info: str,
        date_str: str,
        patient_info: str,
        medications: list,
        notes: str,
        doc_signature: str,
        theme_color: str = "#0d9488"
    ):
        width, height = 1200, 1600
        img = Image.new("RGB", (width, height), color="#ffffff")
        draw = ImageDraw.Draw(img)

        # Draw border
        draw.rectangle([(20, 20), (width - 20, height - 20)], outline=theme_color, width=4)
        draw.rectangle([(26, 26), (width - 26, height - 26)], outline="#e2e8f0", width=1)

        # Header background banner
        draw.rectangle([(28, 28), (width - 28, 170)], fill="#f8fafc")
        draw.line([(28, 170), (width - 28, 170)], fill=theme_color, width=3)

        # Header texts
        # Use default font or system fonts if available
        try:
            f_title = ImageFont.truetype("arialbd.ttf", 36)
            f_sub = ImageFont.truetype("arial.ttf", 20)
            f_meta = ImageFont.truetype("arial.ttf", 19)
            f_rx = ImageFont.truetype("timesbd.ttf", 48)
            f_med_head = ImageFont.truetype("arialbd.ttf", 24)
            f_med_sig = ImageFont.truetype("arial.ttf", 21)
            f_notes = ImageFont.truetype("ariali.ttf", 20)
            f_sign = ImageFont.truetype("arialbd.ttf", 22)
            f_disclaimer = ImageFont.truetype("arial.ttf", 16)
        except Exception:
            f_title = f_sub = f_meta = f_rx = f_med_head = f_med_sig = f_notes = f_sign = f_disclaimer = ImageFont.load_default()

        # Clinic Title & Subtitle
        draw.text((50, 42), clinic_name, fill=theme_color, font=f_title)
        draw.text((50, 92), clinic_sub, fill="#475569", font=f_sub)
        draw.text((50, 126), f"Contact: {contact_info}", fill="#64748b", font=f_sub)

        # Doctor & Date bar
        draw.rectangle([(45, 190), (width - 45, 270)], fill="#f1f5f9", outline="#cbd5e1", width=1)
        draw.text((60, 204), f"Prescribing Clinician: {doctor_info}", fill="#0f172a", font=f_meta)
        draw.text((60, 236), f"Date of Consultation: {date_str}   |   Prescription Slip ID: SYNTH-RX-{abs(hash(filename)) % 100000:05d}", fill="#334155", font=f_meta)

        # Patient Details bar
        draw.rectangle([(45, 290), (width - 45, 360)], fill="#ffffff", outline="#cbd5e1", width=1)
        draw.text((60, 312), f"Patient: {patient_info}", fill="#0f172a", font=f_meta)

        # Rx symbol
        draw.text((60, 385), "℞", fill=theme_color, font=f_rx)
        draw.line([(50, 455), (width - 50, 455)], fill="#cbd5e1", width=2)

        # Medication items
        y = 480
        for idx, (med_name, med_sig, med_qty) in enumerate(medications, start=1):
            draw.text((70, y), f"{idx}. {med_name}", fill="#0f172a", font=f_med_head)
            y += 36
            draw.text((105, y), f"Sig: {med_sig}", fill="#1e293b", font=f_med_sig)
            y += 32
            draw.text((105, y), f"Dispense: {med_qty}", fill="#475569", font=f_med_sig)
            y += 45
            draw.line([(70, y), (width - 70, y)], fill="#f1f5f9", width=1)
            y += 18

        # Clinical Notes box
        y_notes = max(y + 20, 1150)
        draw.rectangle([(50, y_notes), (width - 50, y_notes + 130)], fill="#fffbeb", outline="#fde68a", width=1)
        draw.text((70, y_notes + 18), "Clinical Instructions & Advice:", fill="#92400e", font=f_med_head)
        draw.text((70, y_notes + 58), notes, fill="#78350f", font=f_notes)

        # Signature & Stamp box
        y_sign = y_notes + 170
        draw.line([(width - 450, y_sign + 60), (width - 60, y_sign + 60)], fill="#334155", width=2)
        draw.text((width - 440, y_sign + 70), doc_signature, fill="#0f172a", font=f_sign)
        draw.text((width - 440, y_sign + 100), "Licensed Medical Practitioner (Demo)", fill="#64748b", font=f_sub)

        # Footer safety disclaimer banner
        draw.rectangle([(28, height - 90), (width - 28, height - 28)], fill="#f8fafc")
        draw.line([(28, height - 90), (width - 28, height - 90)], fill="#cbd5e1", width=1)
        draw.text((50, height - 74), "⚠️ SYNTHETIC HEALTHCARE DEMO ASSET — NOT A REAL PRESCRIPTION — CREATED FOR SYSTEM TESTING ONLY", fill="#b91c1c", font=f_disclaimer)
        draw.text((50, height - 50), "All names, dosages, facilities and clinician details are completely fictional. MediExplain AI Safety Testing Benchmark.", fill="#64748b", font=f_disclaimer)

        out_path = out_dir / filename
        img.save(out_path, "PNG", quality=95)
        print(f"Generated: {out_path} ({width}x{height})")

    # 1. Sai Clinic Synthetic Demo
    create_prescription_image(
        filename="sai_clinic_demo.png",
        clinic_name="SAI HEALTH CLINIC & DIAGNOSTICS",
        clinic_sub="Family Medicine & Outpatient Health Services (Synthetic Demo Document)",
        doctor_info="Dr. A. K. Sharma, MBBS, MD (General Medicine) · Reg No: MCI-DEMO-5521",
        contact_info="104 Healthcare Blvd, Medical Enclave · Phone: (555) 019-2831",
        date_str="14/10/2026",
        patient_info="Alex Mercer   |   Age: 38 Years   |   Gender: Male   |   Wt: 72 kg",
        medications=[
            ("Tab. Paracetamol 500 mg", "1-0-1 (Take 1 tablet twice daily after meals)", "6 Tablets (3 Days)"),
            ("Tab. Cetirizine 10 mg", "0-0-1 (Take 1 tablet once daily at bedtime)", "5 Tablets (5 Days)"),
            ("Syp. Cough Relief 100 mL", "10 mL three times a day (TDS) after food", "1 Bottle (100 mL)")
        ],
        notes="Maintain oral hydration. Rest adequately. Review in clinic if symptoms persist beyond 5 days.",
        doc_signature="Dr. A. K. Sharma, MD",
        theme_color="#0d9488"
    )

    # 2. Riverside Practice Synthetic Demo
    create_prescription_image(
        filename="riverside_practice_demo.png",
        clinic_name="RIVERSIDE FAMILY PRACTICE & URGENT CARE",
        clinic_sub="Primary Care, Ambulatory & Minor Illness Center (Synthetic Demo Document)",
        doctor_info="Dr. Eleanor Vance, MBBS, MRCGP · GMC Reg: 7492104-DEMO",
        contact_info="42 Riverside Way, Suite 3B · Phone: (555) 014-9922",
        date_str="05/11/2026",
        patient_info="Jordan Lee   |   Age: 42 Years   |   Gender: Non-Binary   |   MRN: RFP-DEMO-883",
        medications=[
            ("Amoxicillin 500 mg Capsules", "Take 1 capsule three times daily (every 8 hours) with full glass of water", "21 Capsules (7 Days)"),
            ("Ibuprofen 400 mg Tablets", "Take 1 tablet PRN with food for pain or swelling (Maximum 3 tablets in 24 hours)", "15 Tablets (5 Days)")
        ],
        notes="Complete the entire 7-day course of antibiotics even if feeling better. Take Ibuprofen with meals.",
        doc_signature="Dr. Eleanor Vance, MRCGP",
        theme_color="#1d4ed8"
    )

    # 3. Amoxicillin Clinical Note Demo
    create_prescription_image(
        filename="amoxicillin_note_demo.png",
        clinic_name="METRO GENERAL HOSPITAL — OUTPATIENT CLINIC",
        clinic_sub="Ambulatory Clinical Care & Pharmacotherapy Service (Synthetic Demo Document)",
        doctor_info="Dr. Marcus Chen, MD (Internal Medicine) · State License: MD-DEMO-3041",
        contact_info="500 Metro Parkway, Wing C · Phone: (555) 018-7711",
        date_str="18/11/2026",
        patient_info="Taylor Smith   |   Age: 29 Years   |   Gender: Female   |   Ref: MGH-DEMO-1194",
        medications=[
            ("Amoxicillin 250 mg / 5 mL Oral Suspension", "Take 5 mL by mouth three times daily (TDS) at regular 8-hour intervals", "1 Bottle (100 mL, 10 Days)"),
            ("Normal Saline 0.9% Nasal Spray", "2 sprays into each nostril twice daily (BD) as needed for congestion", "1 Bottle (30 mL, 5 Days)")
        ],
        notes="Keep suspension refrigerated. Shake well before every dose. Contact clinic if any allergic skin rash develops.",
        doc_signature="Dr. Marcus Chen, MD",
        theme_color="#0f766e"
    )

if __name__ == "__main__":
    generate_prescriptions()
