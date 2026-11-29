import re
from typing import List, Dict, Any, Tuple

# Comprehensive clinical lexicon of medical lab parameters & standard abbreviations
MEDICAL_LEXICON = {
    # Hematology
    "hemoglobin": {"canonical": "Hemoglobin", "typical_range": "12.0 - 17.5", "unit": "g/dL"},
    "hgb": {"canonical": "Hemoglobin", "typical_range": "12.0 - 17.5", "unit": "g/dL"},
    "hb": {"canonical": "Hemoglobin", "typical_range": "12.0 - 17.5", "unit": "g/dL"},
    "wbc": {"canonical": "WBC Count", "typical_range": "4000 - 11000", "unit": "cells/mcL"},
    "rbc": {"canonical": "RBC Count", "typical_range": "3.80 - 5.50", "unit": "million/mcL"},
    "platelet": {"canonical": "Platelet Count", "typical_range": "150000 - 450000", "unit": "/mcL"},
    "plt": {"canonical": "Platelet Count", "typical_range": "150000 - 450000", "unit": "/mcL"},
    "hematocrit": {"canonical": "Hematocrit (PCV)", "typical_range": "36.0 - 50.0", "unit": "%"},
    "pcv": {"canonical": "Hematocrit (PCV)", "typical_range": "36.0 - 50.0", "unit": "%"},
    "mcv": {"canonical": "MCV", "typical_range": "80.0 - 100.0", "unit": "fL"},
    "mch": {"canonical": "MCH", "typical_range": "27.0 - 33.0", "unit": "pg"},
    "mchc": {"canonical": "MCHC", "typical_range": "32.0 - 36.0", "unit": "g/dL"},

    # Glycemic / Metabolic
    "fbs": {"canonical": "Fasting Blood Glucose", "typical_range": "70 - 99", "unit": "mg/dL"},
    "ppbs": {"canonical": "Postprandial Blood Glucose", "typical_range": "70 - 140", "unit": "mg/dL"},
    "rbs": {"canonical": "Random Blood Glucose", "typical_range": "70 - 140", "unit": "mg/dL"},
    "glucose": {"canonical": "Fasting Blood Glucose", "typical_range": "70 - 99", "unit": "mg/dL"},
    "hba1c": {"canonical": "HbA1c (Glycated Hemoglobin)", "typical_range": "4.0 - 5.6", "unit": "%"},

    # Lipid Profile
    "cholesterol": {"canonical": "Total Cholesterol", "typical_range": "125 - 200", "unit": "mg/dL"},
    "t.chol": {"canonical": "Total Cholesterol", "typical_range": "125 - 200", "unit": "mg/dL"},
    "triglycerides": {"canonical": "Triglycerides", "typical_range": "35 - 150", "unit": "mg/dL"},
    "tg": {"canonical": "Triglycerides", "typical_range": "35 - 150", "unit": "mg/dL"},
    "tgl": {"canonical": "Triglycerides", "typical_range": "35 - 150", "unit": "mg/dL"},
    "hdl": {"canonical": "HDL Cholesterol", "typical_range": "40 - 60", "unit": "mg/dL"},
    "ldl": {"canonical": "LDL Cholesterol", "typical_range": "0 - 100", "unit": "mg/dL"},
    "vldl": {"canonical": "VLDL Cholesterol", "typical_range": "5 - 30", "unit": "mg/dL"},

    # Renal Profile
    "creatinine": {"canonical": "Serum Creatinine", "typical_range": "0.60 - 1.20", "unit": "mg/dL"},
    "s.creat": {"canonical": "Serum Creatinine", "typical_range": "0.60 - 1.20", "unit": "mg/dL"},
    "bun": {"canonical": "Blood Urea Nitrogen (BUN)", "typical_range": "7 - 20", "unit": "mg/dL"},
    "urea": {"canonical": "Serum Urea", "typical_range": "15 - 40", "unit": "mg/dL"},
    "uric acid": {"canonical": "Serum Uric Acid", "typical_range": "3.5 - 7.2", "unit": "mg/dL"},

    # Liver Function
    "bilirubin": {"canonical": "Total Bilirubin", "typical_range": "0.2 - 1.2", "unit": "mg/dL"},
    "t.bili": {"canonical": "Total Bilirubin", "typical_range": "0.2 - 1.2", "unit": "mg/dL"},
    "sgot": {"canonical": "SGOT (AST)", "typical_range": "8 - 40", "unit": "U/L"},
    "ast": {"canonical": "SGOT (AST)", "typical_range": "8 - 40", "unit": "U/L"},
    "sgpt": {"canonical": "SGPT (ALT)", "typical_range": "7 - 56", "unit": "U/L"},
    "alt": {"canonical": "SGPT (ALT)", "typical_range": "7 - 56", "unit": "U/L"},
    "alp": {"canonical": "Alkaline Phosphatase (ALP)", "typical_range": "44 - 147", "unit": "IU/L"},

    # Thyroid Function
    "tsh": {"canonical": "Thyroid Stimulating Hormone (TSH)", "typical_range": "0.45 - 4.50", "unit": "uIU/mL"},
    "t3": {"canonical": "Total Triiodothyronine (T3)", "typical_range": "80 - 200", "unit": "ng/dL"},
    "t4": {"canonical": "Total Thyroxine (T4)", "typical_range": "5.0 - 12.0", "unit": "ug/dL"},
    "ft3": {"canonical": "Free T3", "typical_range": "2.3 - 4.2", "unit": "pg/mL"},
    "ft4": {"canonical": "Free T4", "typical_range": "0.8 - 1.8", "unit": "ng/dL"}
}

def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def correct_medical_terminology(text: str) -> Dict[str, Any]:
    """
    Analyzes raw OCR text, identifies medical terms, abbreviations, and numerical ambiguities,
    and returns suggested corrections while PRESERVING the original text.
    """
    lines = text.splitlines()
    suggestions: List[Dict[str, Any]] = []
    corrected_lines: List[str] = []

    for line in lines:
        line_s = line.strip()
        if not line_s:
            continue

        mod_line = line_s

        # 1. Fix letter-number confusion in numeric values
        # e.g., '13.l' or '13.I' -> '13.1', '9O' -> '90', 'S.4' -> '5.4'
        def fix_digits(m):
            s = m.group(0)
            orig = s
            s = s.replace("l", "1").replace("I", "1").replace("O", "0").replace("o", "0")
            s = s.replace("S", "5").replace("s", "5").replace("B", "8")
            if s != orig:
                suggestions.append({
                    "original": orig,
                    "suggested": s,
                    "reason": "Corrected letter-number confusion (e.g. 'l' -> '1', 'O' -> '0')",
                    "confidence": "High",
                    "requires_review": False
                })
            return s

        # Find numbers that have isolated l/O/S/B mixed in (with or without decimal points)
        mod_line = re.sub(r"(?<![a-zA-Z])(?:[0-9]+[lIOSiosB]|[lIOSiosB]+[0-9])[lIOSiosB0-9.]*(?![a-zA-Z])", fix_digits, mod_line)
        mod_line = re.sub(r"(?<![a-zA-Z])[0-9]+\.[lI](?![a-zA-Z])", fix_digits, mod_line)
        mod_line = re.sub(r"(?<![a-zA-Z])[lIS]\.[0-9]+(?![a-zA-Z])", fix_digits, mod_line)

        # 2. Match words against clinical lexicon (fuzzy matching & abbreviation expansion)
        words = mod_line.split()
        for idx, word in enumerate(words):
            clean_word = re.sub(r"[^a-zA-Z]", "", word).lower()
            if len(clean_word) >= 2:
                # Direct match in lexicon
                if clean_word in MEDICAL_LEXICON:
                    info = MEDICAL_LEXICON[clean_word]
                    canonical = info["canonical"]
                    if word != canonical and clean_word != canonical.lower():
                        suggestions.append({
                            "original": word,
                            "suggested": canonical,
                            "reason": f"Expanded medical abbreviation '{word}' to standard '{canonical}'",
                            "confidence": "High",
                            "requires_review": True
                        })
                else:
                    # Fuzzy match for words >= 4 characters
                    if len(clean_word) >= 4:
                        best_match = None
                        best_dist = 999
                        for lex_key, info in MEDICAL_LEXICON.items():
                            if len(lex_key) >= 4:
                                dist = levenshtein_distance(clean_word, lex_key)
                                # Allow 1 edit for short words, 2 for longer words
                                max_allowed = 2 if len(clean_word) > 5 else 1
                                if dist <= max_allowed and dist < best_dist:
                                    best_dist = dist
                                    best_match = info["canonical"]

                        if best_match and best_match.lower() != clean_word:
                            suggestions.append({
                                "original": word,
                                "suggested": best_match,
                                "reason": f"Fuzzy matched OCR text '{word}' to known medical parameter '{best_match}'",
                                "confidence": "Medium",
                                "requires_review": True
                            })

        # 3. Detect suspected missed decimal points (Hemoglobin, Creatinine, TSH)
        # e.g., Hemoglobin 125 -> 12.5, Creatinine 11 -> 1.1
        if re.search(r"hemo|hb\b", mod_line, re.I):
            nums = re.findall(r"\b(\d{2,3})\b", mod_line)
            for n in nums:
                val = float(n)
                if 80 <= val <= 180 and "." not in n:
                    sugg_val = f"{val/10:.1f}"
                    suggestions.append({
                        "original": n,
                        "suggested": sugg_val,
                        "reason": f"Suspected missed decimal in Hemoglobin value '{n}' (suggested: {sugg_val})",
                        "confidence": "Medium",
                        "requires_review": True
                    })

        if re.search(r"creat", mod_line, re.I):
            nums = re.findall(r"\b(\d{2,3})\b", mod_line)
            for n in nums:
                val = float(n)
                if 10 <= val <= 90 and "." not in n:
                    sugg_val = f"{val/10:.1f}"
                    suggestions.append({
                        "original": n,
                        "suggested": sugg_val,
                        "reason": f"Suspected missed decimal in Creatinine value '{n}' (suggested: {sugg_val})",
                        "confidence": "Medium",
                        "requires_review": True
                    })

        corrected_lines.append(mod_line)

    return {
        "original_text": text,
        "corrected_text": "\n".join(corrected_lines),
        "suggestions": suggestions,
        "suggestion_count": len(suggestions)
    }
