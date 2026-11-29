import re
import pandas as pd
from typing import Optional, List, Dict, Any

CATEGORY_MAP = {
    "hematology": [
        "hemoglobin", "hb", "wbc", "rbc", "platelet", "platelets", "hematocrit", "pcv", "mcv", "mch", "mchc",
        "rdw", "neutrophil", "neutrophils", "lymphocyte", "lymphocytes", "monocyte", "monocytes",
        "eosinophil", "eosinophils", "basophil", "basophils", "esr", "anc", "alc", "leukocyte", "erythrocyte"
    ],
    "lipid": [
        "cholesterol", "triglyceride", "triglycerides", "hdl", "ldl", "vldl", "chol/hdl", "lipid", "non-hdl"
    ],
    "renal": [
        "creatinine", "bun", "blood urea nitrogen", "urea", "uric acid", "egfr", "gfr", "albumin/creatinine",
        "cystatin", "microalbumin"
    ],
    "liver": [
        "bilirubin", "sgot", "sgpt", "alt", "ast", "alp", "alkaline phosphatase", "ggt", "gamma gt",
        "protein", "total protein", "albumin", "globulin", "a/g ratio"
    ],
    "metabolic": [
        "glucose", "fasting glucose", "sugar", "fbg", "ppg", "rbs", "hba1c", "glycated hemoglobin",
        "calcium", "phosphorus", "electrolytes", "sodium", "potassium", "chloride", "bicarbonate",
        "iron", "ferritin", "transferrin", "tibc"
    ],
    "thyroid": [
        "tsh", "t3", "t4", "ft3", "ft4", "thyroid", "thyroxine", "triiodothyronine"
    ],
    "cardiac": [
        "troponin", "troponin-i", "troponin-t", "cpk", "ck-mb", "bnp", "nt-probnp", "myoglobin", "homocysteine"
    ],
    "immunology": [
        "crp", "c-reactive", "ra factor", "rheumatoid", "ana", "hiv", "hbsag", "hcv", "widal", "covid", "serology", "antibody"
    ],
    "vitamins": [
        "vitamin d", "vit d", "25-oh", "b12", "cobalamin", "folate", "folic acid"
    ],
    "urine": [
        "specific gravity", "pus cells", "epithelial", "casts", "crystals", "urobilinogen", "ketone", "urinalysis"
    ]
}

QUALITATIVE_VALUES = {
    "negative", "positive", "normal", "abnormal", "reactive", "non-reactive",
    "nonreactive", "trace", "present", "absent", "detected", "not detected",
    "borderline", "nil", "clear", "yellow", "straw"
}

HEADER_KEYWORDS = [
    "investigation", "observed value", "biological reference", "test name",
    "sample id", "patient:", "reference range", "normal range", "units",
    "department of", "page ", "reported date", "collected date", "specimen",
    "doctor:", "ref. by:", "clinical biochemistry", "hematology report"
]

def detect_category(test_name: str) -> str:
    name_low = test_name.lower()
    for cat, keywords in CATEGORY_MAP.items():
        if any(kw in name_low for kw in keywords):
            return cat.capitalize()
    return "General"

def is_lab_value(s: str) -> bool:
    """Checks whether a token is a valid quantitative (numeric/comparator) or qualitative lab value."""
    s_clean = s.strip().lower()
    if not s_clean:
        return False
    if s_clean in QUALITATIVE_VALUES:
        return True
    # Matches: 14.2, -5, <0.05, >60, <=5.7, >=90, 7,500, 250,000, 1:160
    return bool(re.match(r"^[<>]?=?\s*-?\d+(?:,\d+)*(?:\.\d+)?(?:/\w+)?$", s_clean))

def is_lab_range(s: str) -> bool:
    """Checks whether a token represents a reference interval (e.g., 12.0 - 15.5, < 200, Negative)."""
    s_clean = s.strip().replace("–", "-").replace("—", "-").replace("to", "-").lower()
    if not s_clean:
        return False
    if s_clean in QUALITATIVE_VALUES:
        return True
    if re.search(r"(-?\d+(?:,\d+)*(?:\.\d+)?)\s*-\s*(-?\d+(?:,\d+)*(?:\.\d+)?)", s_clean):
        return True
    if re.search(r"^[<>]?=?\s*-?\d+(?:,\d+)*(?:\.\d+)?$", s_clean):
        return True
    return False

def clean_test_name(raw: str) -> str:
    """Removes leading item numbering, bullets, asterisks, and trailing colons."""
    name = re.sub(r"^[\d]+[\.\)\-]\s*", "", raw.strip())
    name = re.sub(r"^[\*\•\-\–\—\>\#]\s*", "", name.strip())
    name = re.sub(r"\s*[:\-\=]+$", "", name.strip())
    return name.strip()

def is_header_line(line: str) -> bool:
    low = line.lower()
    return any(h in low for h in HEADER_KEYWORDS)


def parse_lab_results(text: str) -> pd.DataFrame:
    """
    Robust multi-strategy laboratory result parser.
    Handles:
    - Multi-line vertical streaming tables (PyMuPDF table dumps)
    - Single-line regex patterns with standard ranges
    - Colon-delimited formats (e.g. Test: Value Unit [Range])
    - Tabular delimiter layouts (tabs, double-spaces, pipes)
    - Qualitative tests (e.g., HIV Non-Reactive)
    - Fallback partial matching (capturing tests with missing or distant reference ranges)
    """
    if not text or not text.strip():
        return pd.DataFrame(columns=["test_name", "category", "value", "unit", "reference_range", "confidence"])

    rows: List[Dict[str, Any]] = []
    seen_tests = set()

    def add_row(name: str, val: str, unit: str, ref: str, conf: str):
        c_name = clean_test_name(name)
        if len(c_name) < 2 or is_header_line(c_name):
            return
        key = (c_name.lower(), str(val).strip().lower())
        if key in seen_tests:
            return
        seen_tests.add(key)
        rows.append({
            "test_name": c_name,
            "category": detect_category(c_name),
            "value": str(val).strip().replace(" ", ""),
            "unit": str(unit).strip(),
            "reference_range": str(ref).strip(),
            "confidence": conf
        })

    raw_lines = [l.strip() for l in text.splitlines() if l.strip()]

    # =========================================================================
    # Strategy 1: Multi-line vertical streaming tables (PyMuPDF table dumps)
    # =========================================================================
    i = 0
    while i < len(raw_lines) - 1:
        curr = raw_lines[i]
        if is_header_line(curr):
            i += 1
            continue

        if not is_lab_value(curr) and not is_lab_range(curr) and len(curr) >= 2:
            next_l = raw_lines[i + 1]
            if is_lab_value(next_l):
                test_name = curr
                val = next_l

                # Case 1A: 4 lines (Name, Value, Unit, Range)
                if i + 3 < len(raw_lines) and is_lab_range(raw_lines[i + 3]):
                    unit = raw_lines[i + 2]
                    ref = raw_lines[i + 3]
                    add_row(test_name, val, unit, ref, "High (Multi-line Table)")
                    i += 4
                    continue

                # Case 1B: 3 lines (Name, Value, Range)
                elif i + 2 < len(raw_lines) and is_lab_range(raw_lines[i + 2]):
                    ref = raw_lines[i + 2]
                    add_row(test_name, val, "", ref, "Medium (Multi-line Table)")
                    i += 3
                    continue

                # Case 1C: 3 lines (Name, Value, Unit) without explicit range
                elif i + 2 < len(raw_lines) and len(raw_lines[i + 2]) <= 15 and not is_lab_value(raw_lines[i + 2]):
                    unit = raw_lines[i + 2]
                    add_row(test_name, val, unit, "", "Medium (Partial Multi-line)")
                    i += 3
                    continue
        i += 1

    # =========================================================================
    # Strategy 2: Single-line patterns
    # =========================================================================
    STATUS_TOKENS = {
        "high", "low", "normal", "abnormal", "critical", "borderline",
        "h", "l", "pos", "neg", "positive", "negative", "reactive", "non-reactive", "nonreactive"
    }

    for line in raw_lines:
        line_clean = re.sub(r"\s+", " ", line).strip()
        if len(line_clean) < 4 or is_header_line(line_clean):
            continue

        # Strip leading numbers or bullets (e.g., "1. ", "02) ", "* ")
        line_clean = re.sub(r"^[\d]+[\.\)\-]\s*", "", line_clean)
        line_clean = re.sub(r"^[\*\•\-\–\—\>\#]\s*", "", line_clean).strip()
        if not line_clean:
            continue

        # Check and strip trailing status token (e.g. "Normal", "High", "Low")
        tokens = line_clean.split()
        if len(tokens) >= 4 and tokens[-1].lower() in STATUS_TOKENS:
            clean_core = " ".join(tokens[:-1])
        else:
            clean_core = line_clean

        # Pattern 2A: Colon-separated e.g. "Test Name : Value Unit (Range)" or "Test: Value (Range)"
        m_colon = re.match(
            r"^([A-Za-z][A-Za-z0-9 ()/%.,+-]{1,55}?)\s*[:]\s*([<>]?=?\s*-?\d+(?:,\d+)*(?:\.\d+)?|[A-Za-z\-]+)\s*([A-Za-zµμ/%^0-9./-]+)?\s*(?:\((.*?)\)|\[(.*?)\])?$",
            clean_core,
            re.I
        )
        if m_colon and is_lab_value(m_colon.group(2)):
            ref_val = (m_colon.group(4) or m_colon.group(5) or "").strip()
            add_row(
                m_colon.group(1),
                m_colon.group(2),
                m_colon.group(3) or "",
                ref_val,
                "High (Colon-Separated)" if ref_val else "Medium (Colon-Separated)"
            )
            continue

        # Pattern 2B: Full 4-column single-line "Test Value Unit Range"
        m_4col = re.match(
            r"^([A-Za-z][A-Za-z0-9 ()/%.,+—–-]{1,55}?)\s*[:]?\s+([<>]?=?\s*-?\d+(?:,\d+)*(?:\.\d+)?|[A-Za-z\-]+)\s*([A-Za-zµμ/%^0-9./-]+)?\s+(?:[\(\[]\s*)?((?:[<>]?=?\s*)?-?\d+(?:,\d+)*(?:\.\d+)?\s*(?:-|to|–|—)\s*-?\d+(?:,\d+)*(?:\.\d+)?|[<>]?=?\s*-?\d+(?:,\d+)*(?:\.\d+)?|[A-Za-z\-]+)(?:\s*[\)\]])?$",
            clean_core,
            re.I
        )
        if m_4col and is_lab_value(m_4col.group(2)) and is_lab_range(m_4col.group(4)):
            add_row(
                m_4col.group(1),
                m_4col.group(2),
                m_4col.group(3) or "",
                m_4col.group(4),
                "High (Rule-based 4-Col)"
            )
            continue

        # Pattern 2C: Tabular delimiter split (2+ spaces, tabs, or pipe symbols)
        parts = [p.strip() for p in re.split(r"\s{2,}|\t|\|", clean_core) if p.strip()]
        if len(parts) >= 3 and is_lab_value(parts[1]):
            t_name = parts[0]
            val = parts[1]
            unit = parts[2] if len(parts) > 3 else (parts[2] if not is_lab_range(parts[2]) else "")
            ref = parts[-1] if len(parts) > 3 or is_lab_range(parts[-1]) else ""
            add_row(t_name, val, unit, ref, "Medium (Tabular)")
            continue

        # Pattern 2D: Qualitative "Test Value Range" e.g. "HIV 1&2 Antibody Non-Reactive Non-Reactive"
        m_qual = re.match(
            r"^([A-Za-z][A-Za-z0-9 ()/%.,+-]{1,50}?)\s+([A-Za-z\-]+)\s+([A-Za-z\-]+)$",
            clean_core,
            re.I
        )
        if m_qual and is_lab_value(m_qual.group(2)) and is_lab_range(m_qual.group(3)):
            add_row(
                m_qual.group(1),
                m_qual.group(2),
                "",
                m_qual.group(3),
                "High (Qualitative Result)"
            )
            continue

        # Pattern 2E: Fallback 3-token / 2-token line e.g. "Hemoglobin 14.2 g/dL"
        m_fallback = re.match(
            r"^([A-Za-z][A-Za-z0-9 ()/%.,+-]{2,45}?)\s+([<>]?=?\s*-?\d+(?:,\d+)*(?:\.\d+)?)\s*([A-Za-zµμ/%^0-9./-]+)?$",
            clean_core,
            re.I
        )
        if m_fallback:
            candidate_test = m_fallback.group(1).strip()
            # Only accept fallback if candidate test resembles a real medical parameter
            if detect_category(candidate_test) != "General" or any(c in candidate_test.lower() for c in ["test", "level", "count", "rate", "index"]):
                add_row(
                    candidate_test,
                    m_fallback.group(2),
                    m_fallback.group(3) or "",
                    "",
                    "Medium (Partial Match: No Range)"
                )

    if not rows:
        return pd.DataFrame(columns=["test_name", "category", "value", "unit", "reference_range", "confidence"])

    df = pd.DataFrame(rows).drop_duplicates(subset=["test_name", "value"])
    return df
