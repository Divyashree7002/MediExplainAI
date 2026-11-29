import re
import pandas as pd

CATEGORY_MAP = {
    "hematology": ["hemoglobin", "wbc", "rbc", "platelet", "hematocrit", "pcv", "mcv", "mch", "mchc", "rdw", "neutrophil", "lymphocyte", "monocyte", "eosinophil", "basophil"],
    "lipid": ["cholesterol", "triglyceride", "hdl", "ldl", "vldl", "chol/hdl"],
    "renal": ["creatinine", "bun", "urea", "uric acid", "egfr", "albumin/creatinine"],
    "liver": ["bilirubin", "sgot", "sgpt", "alt", "ast", "alp", "alkaline phosphatase", "ggt", "protein", "albumin", "globulin"],
    "metabolic": ["glucose", "sugar", "hba1c", "calcium", "phosphorus", "electrolytes", "sodium", "potassium", "chloride", "bicarbonate"],
    "thyroid": ["tsh", "t3", "t4", "ft3", "ft4"]
}

def detect_category(test_name: str) -> str:
    name_low = test_name.lower()
    for cat, keywords in CATEGORY_MAP.items():
        if any(kw in name_low for kw in keywords):
            return cat.capitalize()
    return "General"

def is_num(s: str) -> bool:
    return bool(re.match(r"^[<>]?\s*-?\d+(?:\.\d+)?$", s.strip()))

def is_range(s: str) -> bool:
    s_clean = s.strip().replace("–", "-").replace("to", "-")
    return bool(re.search(r"(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)", s_clean) or re.search(r"[<>]=?\s*-?\d+(?:\.\d+)?", s_clean))

def parse_lab_results(text: str) -> pd.DataFrame:
    rows = []
    raw_lines = [l.strip() for l in text.splitlines() if l.strip()]

    # Pass 1: Check multi-line vertical streaming tables (common in PyMuPDF table dumps)
    # e.g.:
    # Line i: Test Name
    # Line i+1: Value (e.g. 11.2)
    # Line i+2: Unit (e.g. g/dL) or Range
    # Line i+3: Range (e.g. 12.0 - 15.5)
    i = 0
    while i < len(raw_lines) - 2:
        curr = raw_lines[i]
        # Ignore table headers
        if any(h in curr.lower() for h in ["investigation", "observed value", "biological reference", "test name", "sample id", "patient:"]):
            i += 1
            continue

        # Look for: Name, followed by Value on next line
        if not is_num(curr) and not is_range(curr) and len(curr) >= 2:
            next_l = raw_lines[i+1]
            if is_num(next_l):
                # We have Test Name and Value!
                test_name = curr.strip(" :-")
                val = next_l.strip()
                unit = ""
                ref = ""

                # Case A: 4 lines (Name, Value, Unit, Range)
                if i + 3 < len(raw_lines) and is_range(raw_lines[i+3]):
                    unit = raw_lines[i+2]
                    ref = raw_lines[i+3]
                    rows.append({
                        "test_name": test_name,
                        "category": detect_category(test_name),
                        "value": val,
                        "unit": unit,
                        "reference_range": ref,
                        "confidence": "High (Multi-line Table)"
                    })
                    i += 4
                    continue

                # Case B: 3 lines (Name, Value, Range) without separate unit
                elif i + 2 < len(raw_lines) and is_range(raw_lines[i+2]):
                    ref = raw_lines[i+2]
                    rows.append({
                        "test_name": test_name,
                        "category": detect_category(test_name),
                        "value": val,
                        "unit": "",
                        "reference_range": ref,
                        "confidence": "Medium (Multi-line Table)"
                    })
                    i += 3
                    continue
        i += 1

    # Pass 2: Check single-line formats (e.g. "Hemoglobin 11.2 g/dL 12.0 - 15.5")
    for line in raw_lines:
        line_clean = re.sub(r"\s+", " ", line).strip()
        if len(line_clean) < 4:
            continue

        # Pattern 1: Test  Value  Unit  Range
        m1 = re.match(
            r"^([A-Za-z][A-Za-z0-9 ()/%.,+-]{1,50}?)\s+([<>]?\s*-?\d+(?:\.\d+)?)\s*([A-Za-zµμ/%^0-9.]+)?\s+((?:[<>]=?\s*)?-?\d+(?:\.\d+)?\s*(?:-|to|–)\s*-?\d+(?:\.\d+)?|[<>]=?\s*-?\d+(?:\.\d+)?)$",
            line_clean,
            re.I
        )
        if m1:
            t_name = m1.group(1).strip(" :-")
            rows.append({
                "test_name": t_name,
                "category": detect_category(t_name),
                "value": m1.group(2).replace(" ", ""),
                "unit": m1.group(3) or "",
                "reference_range": m1.group(4),
                "confidence": "High (Rule-based)"
            })
            continue

        # Pattern 2: Test : Value Unit (Range)
        m2 = re.match(
            r"^([A-Za-z][A-Za-z0-9 ()/%.,+-]{1,50}?)\s*[:]\s*([<>]?\s*-?\d+(?:\.\d+)?)\s*([A-Za-zµμ/%^0-9.]+)?\s*(?:\((.*?)\)|\[(.*?)\])",
            line_clean,
            re.I
        )
        if m2:
            t_name = m2.group(1).strip(" :-")
            rows.append({
                "test_name": t_name,
                "category": detect_category(t_name),
                "value": m2.group(2).replace(" ", ""),
                "unit": m2.group(3) or "",
                "reference_range": (m2.group(4) or m2.group(5) or "").strip(),
                "confidence": "Medium (Verified)"
            })
            continue

        # Pattern 3: Tabular delimiter split
        parts = re.split(r"\s{2,}|\t|\|", line_clean)
        if len(parts) >= 3 and re.search(r"\d", parts[1]):
            nums = re.findall(r"[<>]?\s*-?\d+(?:\.\d+)?", parts[1])
            if nums:
                t_name = parts[0].strip()
                rows.append({
                    "test_name": t_name,
                    "category": detect_category(t_name),
                    "value": nums[0].replace(" ", ""),
                    "unit": parts[2].strip() if len(parts) > 3 else "",
                    "reference_range": parts[-1].strip() if len(parts) > 3 else "",
                    "confidence": "Medium (Tabular)"
                })

    if not rows:
        return pd.DataFrame(columns=["test_name", "category", "value", "unit", "reference_range", "confidence"])

    df = pd.DataFrame(rows).drop_duplicates(subset=["test_name", "value"])
    return df
