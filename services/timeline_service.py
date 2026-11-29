import pandas as pd
import plotly.graph_objects as go
from typing import List, Dict, Any, Tuple
from services.validation import _number, _range

def extract_timeline_data(saved_reports: List[Dict[str, Any]]) -> Tuple[List[str], pd.DataFrame]:
    """
    Extracts all longitudinal laboratory measurements across all saved reports,
    ordering them chronologically.
    Returns: (list_of_unique_test_names, full_time_series_dataframe)
    """
    rows = []

    for r in saved_reports:
        rep_date = r.get("created_at", "")[:10]
        rep_id = r.get("id")
        rep_name = r.get("filename", f"Report #{rep_id}")
        results = r.get("results", [])

        for t in results:
            t_name = str(t.get("test_name", "")).strip()
            num_val = _number(t.get("value", ""))
            ref_str = str(t.get("reference_range", ""))
            ref_bounds = _range(ref_str)
            ref_min = ref_bounds[0] if ref_bounds else None
            ref_max = ref_bounds[1] if ref_bounds else None

            if t_name and num_val is not None:
                rows.append({
                    "date": rep_date,
                    "report_id": rep_id,
                    "report_name": rep_name,
                    "test_name": t_name,
                    "value": num_val,
                    "unit": t.get("unit", ""),
                    "reference_range": ref_str,
                    "ref_min": ref_min,
                    "ref_max": ref_max,
                    "status": t.get("status", "Within Report Range")
                })

    if not rows:
        return [], pd.DataFrame()

    df = pd.DataFrame(rows)
    df = df.sort_values(by="date")
    unique_tests = sorted(df["test_name"].unique().tolist())
    return unique_tests, df

def plot_test_trend(df: pd.DataFrame, test_name: str) -> go.Figure:
    """
    Plots an interactive timeline chart for a specific laboratory test,
    including reference interval bands where available.
    """
    test_df = df[df["test_name"] == test_name].sort_values(by="date")
    fig = go.Figure()

    if test_df.empty:
        return fig

    unit_str = test_df["unit"].iloc[0] if not test_df.empty else ""

    # Shaded normal range area if ref_min and ref_max exist
    first_min = test_df["ref_min"].dropna()
    first_max = test_df["ref_max"].dropna()

    if not first_min.empty and not first_max.empty:
        r_min = float(first_min.iloc[0])
        r_max = float(first_max.iloc[0])
        dates = test_df["date"].tolist()
        if len(dates) == 1:
            dates = [dates[0], dates[0]]

        # Normal reference interval green band
        fig.add_trace(go.Scatter(
            x=dates + dates[::-1],
            y=[r_max]*len(dates) + [r_min]*len(dates),
            fill='toself',
            fillcolor='rgba(16, 185, 129, 0.12)',
            line=dict(color='rgba(16, 185, 129, 0.3)', width=1, dash='dash'),
            name=f"Normal Range ({r_min} - {r_max} {unit_str})",
            hoverinfo='skip'
        ))

    # Observed historical values
    fig.add_trace(go.Scatter(
        x=test_df["date"],
        y=test_df["value"],
        mode='lines+markers+text',
        name="Measured Value",
        line=dict(color='#0d9488', width=3),
        marker=dict(size=10, color='#0f766e', line=dict(color='white', width=2)),
        text=[f"{v} {unit_str}" for v in test_df["value"]],
        textposition="top center"
    ))

    fig.update_layout(
        title=f"Longitudinal Trajectory: {test_name}",
        xaxis_title="Report Date",
        yaxis_title=f"Measured Level ({unit_str})",
        height=380,
        margin=dict(t=40, b=40, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5)
    )
    return fig
