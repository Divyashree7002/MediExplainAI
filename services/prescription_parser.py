import re
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple

# Comprehensive Common Medical Prescription Formulations & Frequency Lexicon
DOSAGE_FORMS = [
    r"\btab(?:let)?s?\b", r"\bcap(?:sule)?s?\b", r"\bsyr(?:up)?s?\b", r"\binj(?:ection)?s?\b",
    r"\bointment\b", r"\bcream\b", r"\bgargle\b", r"\bdrops?\b", r"\blotion\b", r"\bsol(?:ution)?\b",
    r"\binhaler\b", r"\brespules?\b", r"\bgel\b", r"\bpowder\b", r"\bsachet\b"
]

FREQUENCY_PATTERNS = {
    r"\b1-0-1\b": "Twice daily (Morning & Night)",
    r"\b1-0-0\b": "Once daily (Morning)",
    r"\b0-0-1\b": "Once daily (Night / Bedtime)",
    r"\b0-1-0\b": "Once daily (Afternoon)",
    r"\b1-1-1\b": "Three times daily (Morning, Noon, Night)",
    r"\b1-1-0\b": "Twice daily (Morning & Noon)",
    r"\b0-1-1\b": "Twice daily (Noon & Night)",
    r"\b1-1-1-1\b": "Four times daily",
    r"\bod\b": "Once daily",
    r"\bbd\b": "Twice daily",
    r"\bbid\b": "Twice daily",
    r"\btds\b": "Three times daily",
    r"\btid\b": "Three times daily",
    r"\bqid\b": "Four times daily",
    r"\bsos\b": "As needed / In emergency",
    r"\bprn\b": "When necessary",
    r"\bhs\b": "At bedtime",
    r"\bq4h\b": "Every 4 hours",
    r"\bq6h\b": "Every 6 hours",
    r"\bq8h\b": "Every 8 hours",
    r"\bq12h\b": "Every 12 hours",
    r"\bstat\b": "Immediately / Single dose"
}

TIMING_INSTRUCTIONS = {
    r"\bafter (?:food|meals?)\b": "After food",
    r"\ba/f\b": "After food",
    r"\bpc\b": "After meals (Post Cibum)",
    r"\bbefore (?:food|meals?)\b": "Before food",
    r"\bb/f\b": "Before food",
    r"\bac\b": "Before meals (Ante Cibum)",
    r"\bwith (?:food|meals?)\b": "With food",
    r"\bat bedtime\b": "At bedtime",
    r"\bon empty stomach\b": "On empty stomach"
}

# Recognized pharmaceutical generic & brand names for high-accuracy matching
KNOWN_MEDICINES = [
    "Paracetamol", "Amoxicillin", "Azithromycin", "Metformin", "Pantoprazole",
    "Omeprazole", "Ciprofloxacin", "Levofloxacin", "Cefixime", "Cetirizine",
    "Montelukast", "Atorvastatin", "Rosuvastatin", "Amlodipine", "Telmisartan",
    "Losartan", "Ibuprofen", "Diclofenac", "Aceclofenac", "Tramadol",
    "Doxycycline", "Metronidazole", "Clindamycin", "Prednisolone", "Dexamethasone",
    "Salbutamol", "Budesonide", "Levothyroxine", "Thyroxine", "Insulin",
    "Glimepiride", "Vildagliptin", "Sitagliptin", "Ranitidine", "Domperidone",
    "Ondansetron", "Rabeprazole", "Esomeprazole", "Furosemide", "Spironolactone",
    "Aspirin", "Clopidogrel", "Warfarin", "Apixaban", "Gabapentin",
    "Pregabalin", "Alprazolam", "Clonazepam", "Sertraline", "Escitalopram",
    "Augmentin", "Calpol", "Dolo", "Pan", "Pantocid", "Omez", "Zifi", "Montek-LC",
    "Allegra", "Limcee", "Becosules", "Shelcal", "Supradyn", "Neurobion"
]

def parse_prescription_text(raw_text: str) -> Dict[str, Any]:
    """
    Parses unstructured handwritten or printed prescription text into structured clinical components:
    - Medications list (name, strength, dosage form, instructions, frequency, duration, quantity, uncertainty)
    - Prescriber & Clinic metadata
    - Patient metadata
    """
    if not raw_text or not raw_text.strip():
        return {
            "prescriber_info": {},
            "patient_info": {},
            "medications": [],
            "medications_df": pd.DataFrame(),
            "raw_text": raw_text
        }

    lines = [ln.strip() for ln in raw_text.split("\n") if ln.strip()]

    prescriber_info: Dict[str, str] = {}
    patient_info: Dict[str, str] = {}
    medication_entries: List[Dict[str, Any]] = []

    # 1. Extract Header & Prescriber Info
    for line in lines[:8]:
        l_low = line.lower()
        if re.search(r"\bdr\.?\s+([a-zA-Z\s\.]+)", line, re.I):
            m = re.search(r"\bdr\.?\s+([a-zA-Z\s\.]+)", line, re.I)
            if m:
                prescriber_info["doctor_name"] = "Dr. " + m.group(1).split(",")[0].strip()
        if re.search(r"\b(mbbs|md|ms|dnb|bams|bhms|frcs|mrcp)\b", l_low):
            prescriber_info["qualification"] = re.search(r"\b(mbbs|md|ms|dnb|bams|bhms|frcs|mrcp[a-zA-Z,\s]*)\b", line, re.I).group(0).strip()
        if re.search(r"\b(clinic|hospital|health\s*centre|dispensary|nursing\s*home)\b", l_low):
            prescriber_info["facility"] = line.strip()
        if re.search(r"\breg(?:n|\.|\s*no)?[:.\s]+([a-zA-Z0-9\-/]+)", line, re.I):
            m = re.search(r"\breg(?:n|\.|\s*no)?[:.\s]+([a-zA-Z0-9\-/]+)", line, re.I)
            if m:
                prescriber_info["registration_no"] = m.group(1).strip()
        if re.search(r"\bdate[:.\s]+([0-9]{1,2}[/\-\.][0-9]{1,2}[/\-\.][0-9]{2,4})", line, re.I):
            m = re.search(r"\bdate[:.\s]+([0-9]{1,2}[/\-\.][0-9]{1,2}[/\-\.][0-9]{2,4})", line, re.I)
            if m:
                prescriber_info["date"] = m.group(1).strip()

    # 2. Extract Patient Info
    for line in lines[:10]:
        l_low = line.lower()
        if re.search(r"\b(?:pt|patient|name)[:.\s]+([a-zA-Z\s\.]+)", line, re.I):
            m = re.search(r"\b(?:pt|patient|name)[:.\s]+([a-zA-Z\s\.]+)", line, re.I)
            if m:
                patient_info["name"] = m.group(1).split("/")[0].strip()
        if re.search(r"\b(?:age|yr|yrs)[:.\s]+([0-9]{1,3})", line, re.I):
            m = re.search(r"\b(?:age|yr|yrs)[:.\s]+([0-9]{1,3})", line, re.I)
            if m:
                patient_info["age"] = m.group(1).strip()
        if re.search(r"\b(male|female|m/|f/|\bm\b|\bf\b)\b", l_low):
            gender_match = "Male" if "m" in l_low and "female" not in l_low else ("Female" if "f" in l_low else "")
            if gender_match:
                patient_info["gender"] = gender_match

    # 3. Extract Medication Lines
    # Identify lines that contain dosage forms, known medicine names, or dosage units (mg, ml)
    for line in lines:
        l_low = line.lower()
        
        # Skip pure header/footer lines
        if any(h in l_low for h in ["dr.", "reg no", "hospital", "clinic", "qualification", "signature"]):
            continue

        # Check if line looks like a prescription entry
        is_med_line = False
        dosage_form = ""
        for df_pat in DOSAGE_FORMS:
            m_form = re.search(df_pat, l_low)
            if m_form:
                dosage_form = m_form.group(0).capitalize()
                is_med_line = True
                break

        # Check for strength (e.g. 500mg, 650 mg, 10 ml, 2.5mg)
        strength = ""
        m_str = re.search(r"\b([0-9]+(?:\.[0-9]+)?\s*(?:mg|g|ml|mcg|iu|%))\b", line, re.I)
        if m_str:
            strength = m_str.group(1)
            is_med_line = True

        # Check for frequency code
        frequency = ""
        for freq_pat, freq_label in FREQUENCY_PATTERNS.items():
            if re.search(freq_pat, l_low):
                frequency = f"{re.search(freq_pat, l_low).group(0).upper()} ({freq_label})"
                is_med_line = True
                break

        # Check for instructions (after food, etc.)
        timing = ""
        for time_pat, time_label in TIMING_INSTRUCTIONS.items():
            if re.search(time_pat, l_low):
                timing = time_label
                is_med_line = True
                break

        # Check for duration (e.g. for 5 days, x 7 days, 1 month)
        duration = ""
        m_dur = re.search(r"\b(?:for\s+|x\s*)?([0-9]+\s*(?:days?|weeks?|months?|d))\b", l_low)
        if m_dur:
            duration = m_dur.group(1)
            is_med_line = True

        # Check for quantity (e.g. #10, qty: 14, 10 tabs)
        quantity = ""
        m_qty = re.search(r"\b(?:qty|quantity|#|no\.?)\s*[:.]?\s*([0-9]+)\b", l_low)
        if m_qty:
            quantity = m_qty.group(1)
        elif re.search(r"\b([0-9]+)\s*(?:tabs?|caps?)\b", l_low):
            quantity = re.search(r"\b([0-9]+)\s*(?:tabs?|caps?)\b", l_low).group(0)

        # Check for known medicines
        matched_med = ""
        for med in KNOWN_MEDICINES:
            if re.search(rf"\b{med}\b", line, re.I):
                matched_med = med
                is_med_line = True
                break

        if is_med_line:
            # Extract medicine candidate name from the line
            clean_name = line
            # Strip frequency, strength, duration, dosage form from medicine name candidate
            clean_name = re.sub(r"^[0-9]+[\.\)\-]\s*", "", clean_name) # Strip leading numbering
            if dosage_form:
                clean_name = re.sub(dosage_form, "", clean_name, flags=re.I)
            if strength:
                clean_name = re.sub(re.escape(strength), "", clean_name, flags=re.I)
            if duration:
                clean_name = re.sub(re.escape(duration), "", clean_name, flags=re.I)
            # Remove instruction words
            clean_name = re.sub(r"\b(after|before|food|meals?|od|bd|tds|tid|qid|sos|hs|po|days?|x|tab|cap|syr|inj)\b", "", clean_name, flags=re.I)
            clean_name = re.sub(r"[-–—:,/]+", " ", clean_name).strip()

            med_name = matched_med if matched_med else clean_name
            if not med_name or len(med_name) < 2:
                med_name = line.split()[0] if line.split() else "Medication"

            # Check if name is uncertain / unverified
            is_uncertain = matched_med == "" and len(med_name.split()) > 3
            
            medication_entries.append({
                "medicine_name": med_name[:35].strip(),
                "strength": strength or "As prescribed",
                "dosage_form": dosage_form or "Tablet / Capsule",
                "frequency": frequency or "As directed",
                "instructions": timing or "Consult physician",
                "duration": duration or "As directed",
                "quantity": quantity or "-",
                "requires_verification": is_uncertain or (not strength and not frequency),
                "raw_line": line
            })

    # Convert to structured DataFrame
    if medication_entries:
        meds_df = pd.DataFrame(medication_entries)
    else:
        meds_df = pd.DataFrame(columns=[
            "medicine_name", "strength", "dosage_form", "frequency",
            "instructions", "duration", "quantity", "requires_verification"
        ])

    return {
        "prescriber_info": prescriber_info,
        "patient_info": patient_info,
        "medications": medication_entries,
        "medications_df": meds_df,
        "total_medications": len(medication_entries),
        "raw_text": raw_text
    }
