import re
import pandas as pd
import plotly.graph_objects as go
from typing import List, Dict, Any, Tuple
from services.validation import _number

def compare_two_reports(
    baseline_record: Dict[str, Any],
    comparison_record: Dict[str, Any]
) -> Tuple[pd.DataFrame, go.Figure, Dict[str, Any]]:
    """
    Compares two saved laboratory reports matching tests by normalized name and compatible units.
    Calculates numerical change, percentage delta, and range status evolution.
    """
    base_results = pd.DataFrame(baseline_record.get("results", []))
    comp_results = pd.DataFrame(comparison_record.get("results", []))

    if base_results.empty or comp_results.empty:
        return pd.DataFrame(), go.Figure(), {}

    matched_rows = []

    for _, r_base in base_results.iterrows():
        b_name = str(r_base.get("test_name", "")).strip()
        b_unit = str(r_base.get("unit", "")).strip().lower()
        b_val = _number(r_base.get("value", ""))

        # Find matching test in comparison report
        for _, r_comp in comp_results.iterrows():
            c_name = str(r_comp.get("test_name", "")).strip()
            c_unit = str(r_comp.get("unit", "")).strip().lower()
            c_val = _number(r_comp.get("value", ""))

            # Name match (case-insensitive) and unit compatibility
            if b_name.lower() == c_name.lower():
                # Verify unit compatibility
                unit_compatible = (b_unit == c_unit) or (not b_unit or not c_unit)
                if not unit_compatible:
                    continue

                delta = round(c_val - b_val, 2) if (b_val is not None and c_val is not None) else None
                pct_change = round((delta / b_val) * 100, 1) if (b_val and delta is not None and b_val != 0) else None

                b_status = str(r_base.get("status", "Within Report Range"))
                c_status = str(r_comp.get("status", "Within Report Range"))

                # Status transition label
                if b_status == c_status:
                    status_evolution = f"Unchanged ({c_status})"
                else:
                    status_evolution = f"{b_status} ➔ {c_status}"

                matched_rows.append({
                    "test_name": b_name,
                    "unit": r_base.get("unit", ""),
                    "baseline_val": b_val,
                    "comparison_val": c_val,
                    "delta": delta,
                    "pct_change": pct_change,
                    "baseline_range": r_base.get("reference_range", "N/A"),
                    "comparison_range": r_comp.get("reference_range", "N/A"),
                    "baseline_status": b_status,
                    "comparison_status": c_status,
                    "status_evolution": status_evolution
                })
                break

    comp_df = pd.DataFrame(matched_rows)

    # Plotly grouped bar chart
    fig = go.Figure()
    if not comp_df.empty:
        valid_plot = comp_df.dropna(subset=["baseline_val", "comparison_val"])
        if not valid_plot.empty:
            b_label = f"Baseline ({baseline_record.get('filename','Report 1')[:16]})"
            c_label = f"Recent ({comparison_record.get('filename','Report 2')[:16]})"

            fig.add_trace(go.Bar(
                x=valid_plot["test_name"],
                y=valid_plot["baseline_val"],
                name=b_label,
                marker_color="#0d9488"
            ))
            fig.add_trace(go.Bar(
                x=valid_plot["test_name"],
                y=valid_plot["comparison_val"],
                name=c_label,
                marker_color="#0284c7"
            ))
            fig.update_layout(
                barmode='group',
                title="Historical Parameter Comparison",
                height=350,
                margin=dict(t=35, b=50, l=30, r=20),
                xaxis_tickangle=-40,
                legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5)
            )

    summary_stats = {
        "total_matched": len(comp_df),
        "increased": int((comp_df["delta"] > 0).sum()) if not comp_df.empty else 0,
        "decreased": int((comp_df["delta"] < 0).sum()) if not comp_df.empty else 0,
        "unchanged": int((comp_df["delta"] == 0).sum()) if not comp_df.empty else 0
    }

    return comp_df, fig, summary_stats
