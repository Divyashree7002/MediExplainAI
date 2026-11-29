import re
import pandas as pd

def _number(s):
    m = re.search(r"[<>]?\s*(-?\d+(?:\.\d+)?)", str(s))
    return float(m.group(1)) if m else None

def _range(s):
    s = str(s).replace("–", "-").replace("to", "-").replace("To", "-")
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    # Threshold checks like < 100 or <= 140
    m_less = re.search(r"<\s*=?\s*(-?\d+(?:\.\d+)?)", s)
    if m_less:
        return 0.0, float(m_less.group(1))
    m_greater = re.search(r">\s*=?\s*(-?\d+(?:\.\d+)?)", s)
    if m_greater:
        return float(m_greater.group(1)), 999999.0
    return None

def validate_results(df: pd.DataFrame) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    if df.empty:
        df["status"] = pd.Series(dtype=str)
        return df

    statuses = []
    deviations = []

    for _, r in df.iterrows():
        value = _number(r.get("value", ""))
        ref = _range(r.get("reference_range", ""))
        
        if value is None or ref is None:
            statuses.append("Unable to Determine")
            deviations.append(0.0)
        elif value < ref[0]:
            statuses.append("Below Report Range")
            deviations.append(round(value - ref[0], 2))
        elif value > ref[1]:
            statuses.append("Above Report Range")
            deviations.append(round(value - ref[1], 2))
        else:
            statuses.append("Within Report Range")
            deviations.append(0.0)

    df["status"] = statuses
    df["deviation"] = deviations
    return df
