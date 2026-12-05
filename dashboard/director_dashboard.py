"""Director plots: population, saved probabilities, optional observed outcomes.

Population and actual counts are encounter-level except labelled distinct patients.
Expected readmissions are probability sums and may be fractional.
Scenario dates are display assumptions; no calendar forecast is calculated.
"""

from datetime import date, timedelta
from html import escape

import pandas as pd
import plotly.graph_objects as go

METRICS = {"All encounters": "encounters", "Patients (distinct IDs)": "patients"}
DEFAULT_METRICS = list(METRICS)
DEMOGRAPHIC_OPTIONS = [
    "Admission type",
    "Age band",
    "Race",
    "Diagnosis",
    "Lab tests",
    "Medication",
    "Prior visits",
    "Dosage changes",
]
POPULATION_BLUE = "#2a78d6"
PREDICTED_RED = "#e53935"
ACTUAL_YELLOW = "#f4c542"
_DEMOGRAPHIC_COLUMNS = {
    "Admission type": "demo_admission_type",
    "Age band": "demo_age_band",
    "Race": "demo_race",
    "Diagnosis": "demo_diagnosis",
    "Prior visits": "demo_prior_visits",
    "Dosage changes": "demo_dosage_changes",
}


def _bar_figure(labels, series, title, horizontal=False, height=300):
    figure = go.Figure()
    for name, color, counts in series:
        figure.add_bar(
            x=counts if horizontal else labels,
            y=labels if horizontal else counts,
            orientation="h" if horizontal else "v",
            name=name,
            marker_color=color,
            hovertemplate=(
                "%{y}<br>Value: %{x:,.2f}" if horizontal else "%{x}<br>Value: %{y:,.2f}"
            )
            + "<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(
        title=title,
        template="plotly_dark",
        barmode="group",
        showlegend=True,
        height=max(height, len(labels) * 42 + 130) if horizontal else height,
        margin={"l": 190 if horizontal else 45, "r": 20, "t": 55, "b": 95},
        legend={"orientation": "h", "y": -0.3},
    )
    ticks = [
        f"{escape(str(label))}<br>(n = {count:,})"
        for label, count in zip(labels, series[0][2])
    ]
    category_axis = figure.update_yaxes if horizontal else figure.update_xaxes
    category_axis(tickmode="array", tickvals=labels, ticktext=ticks, automargin=True)
    if horizontal:
        figure.update_yaxes(autorange="reversed")
        figure.update_xaxes(rangemode="tozero", title_text="Count / expected count")
    else:
        figure.update_yaxes(rangemode="tozero", title_text="Count / expected count")
    return figure


def _series(history, groups):
    """Keep expected probability sums separate from observed outcome counts."""
    result = [("Entire population", POPULATION_BLUE, [int(g.sum()) for g in groups])]
    if history.probabilities.notna().any():
        result.append(
            (
                "Expected <30 (sum of probabilities)",
                PREDICTED_RED,
                [
                    (
                        float(history.probabilities.loc[g].sum())
                        if history.probabilities.loc[g].notna().any()
                        else None
                    )
                    for g in groups
                ],
            )
        )
    actual = history.actual_early
    if history.show_actual and actual.notna().any():
        result.append(
            (
                "Actual <30 (known historical outcomes)",
                ACTUAL_YELLOW,
                [int((g & actual.fillna(False)).sum()) for g in groups],
            )
        )
    return result


def coverage_note(history):
    estimates = cohort_estimate(history)
    assessed, total = estimates["assessed"], estimates["encounters"]
    note = (
        f"Cohort: {total:,} encounters. Prediction coverage: {assessed:,} / {total:,} "
        f"({estimates['coverage_percent']:.1f}%)."
    )
    if assessed:
        note += (
            f" Expected <30-day readmissions: {estimates['expected_count']:.2f}; "
            f"expected percentage: {estimates['expected_percent']:.2f}% "
            "among encounters with predictions."
        )
        if assessed != total:
            note += " The unassessed encounters are excluded from these estimates."
    else:
        note += " Expected readmissions and percentage unavailable until prediction succeeds."
    if history.show_actual:
        known = int(history.actual_early.notna().sum())
        note += f" Actual outcomes: {known:,} known / {len(history.rows) - known:,} unknown."
        if not known:
            note += " No actual series is available."
    return note


def cohort_estimate(history):
    """Summarize covered encounters using probabilities, without a binary cutoff."""
    probabilities = history.probabilities.dropna()
    total, assessed = len(history.rows), len(probabilities)
    return {
        "encounters": total,
        "assessed": assessed,
        "coverage_percent": 100 * assessed / total if total else 0.0,
        "expected_count": float(probabilities.sum()) if assessed else None,
        "expected_percent": 100 * float(probabilities.mean()) if assessed else None,
    }


def summary_html(history):
    if history is None:
        return '<div class="source-summary">No CSV loaded.</div>'
    counts = history.summary
    patients = (
        f"{counts['patients']:,} distinct patients"
        if counts["patients"] is not None
        else "Distinct patient count unavailable (IDs absent)"
    )
    simulated = int(history.simulated.sum())
    return (
        '<div class="source-summary" style="color:#2a78d6">'
        f"<strong>{escape(history.source)}</strong> · {len(history.rows):,} encounters · {patients}"
        f" · {simulated:,} simulated encounters</div>"
    )


def bulk_chart(history, metrics):
    if not set(metrics) <= set(METRICS):
        raise ValueError("Choose the listed bulk measures.")
    if history is None:
        return None, "Load a CSV to view the batch."
    counts = history.summary
    labels = [
        label
        for label in METRICS
        if label in metrics and counts[METRICS[label]] is not None
    ]
    if not labels:
        return None, "Select an available population measure."
    values = [int(counts[METRICS[label]]) for label in labels]
    return (
        _bar_figure(
            labels,
            [("Entire population", POPULATION_BLUE, values)],
            "Loaded population · assumed previous 30 days",
        ),
        "Encounters and distinct patients are different counts; overlapping measures must not be added.",
    )


def early_readmission_chart(history):
    if history is None:
        return None, "Awaiting CSV or simulated intake."
    group = pd.Series(True, index=history.rows.index)
    return (
        _bar_figure(
            ["Encounters"], _series(history, [group]), "Early readmission comparison"
        ),
        coverage_note(history)
        + " Expected values may be fractional; actual outcomes are displayed separately. "
        "These are not calendar forecast counts.",
    )


def demographics_chart(history, demographic):
    if demographic not in DEMOGRAPHIC_OPTIONS:
        raise ValueError("Choose a listed demographic measure.")
    if history is None:
        return None, "Load a CSV or generate incoming encounters to view demographics."
    rows = history.rows
    labels, groups = [], []
    if demographic == "Medication":
        columns = sorted(c for c in rows if c.startswith("demo_medication__"))
        if not columns:
            return None, "Medication detail is not present in this CSV."
        labels = [c.removeprefix("demo_medication__") for c in columns]
        groups = [rows[c].eq("1") for c in columns]
        note = (
            "Medication groups overlap. Population and actual bars count encounters; "
            "expected bars sum probabilities."
        )
        if rows[columns].isna().any().any():
            note += " Some encounters lack medication detail; counts cover recorded fields only."
    elif demographic == "Lab tests":
        if not {"demo_max_glu_serum", "demo_A1Cresult"} <= set(rows):
            return None, "Lab-test detail is not present in this CSV."
        for column, name in (
            ("demo_max_glu_serum", "Max glucose"),
            ("demo_A1Cresult", "A1C"),
        ):
            values = rows[column].fillna("").replace("", "Unknown")
            for value in values.value_counts().index:
                labels.append(f"{name}: {value}")
                groups.append(values.eq(value))
        note = (
            "Each encounter contributes to both lab-test groups. "
            "Expected bars sum model probabilities."
        )
    else:
        column = _DEMOGRAPHIC_COLUMNS[demographic]
        if column not in rows:
            return None, f"{demographic} detail is not present in this CSV."
        values = rows[column].fillna("").replace("", "Unknown")
        labels = sorted(values.unique())
        if demographic in {"Prior visits", "Dosage changes"}:
            labels = sorted(
                labels,
                key=lambda value: float(value) if value != "Unknown" else float("inf"),
            )
        groups = [values.eq(value) for value in labels]
        note = "Population and actual values count encounters; expected values sum probabilities."
    figure = _bar_figure(
        labels,
        _series(history, groups),
        f"Population · {demographic}",
        horizontal=len(labels) > 8,
        height=380,
    )
    return figure, f"{note} {coverage_note(history)}"


def forecast_chart(history):
    return None, (
        "No event-timing method is available. Encounter readmission probabilities are not a next-30-days calendar forecast."
        if history is not None
        else "Awaiting CSV and supported model outputs."
    )


def planning_windows(reference):
    anchor = date.fromisoformat(reference)
    if anchor.isoformat() != reference:
        raise ValueError("Use YYYY-MM-DD for the demo reference date.")
    return {
        "input": ((anchor - timedelta(days=29)).isoformat(), anchor.isoformat()),
        "outlook": (
            (anchor + timedelta(days=1)).isoformat(),
            (anchor + timedelta(days=30)).isoformat(),
        ),
    }


def planning_rows(history, reference):
    windows = planning_windows(reference)
    if history is None:
        count = "Awaiting CSV"
    else:
        count = f"{len(history.rows):,} encounters"
        if history.summary["patients"] is not None:
            count += f" / {history.summary['patients']:,} distinct patients"
    return pd.DataFrame(
        [
            ["Input batch · assumed 30 days", " → ".join(windows["input"]), count],
            [
                "Next 30 days · same cohort",
                " → ".join(windows["outlook"]),
                "Calendar forecast unavailable: event timing absent",
            ],
        ],
        columns=["Planning proposal", "Inclusive window", "Volume / readiness"],
    )


def planning_table_html(history, reference):
    table = planning_rows(history, reference)
    header = "".join(f"<th>{escape(column)}</th>" for column in table.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in table.itertuples(index=False, name=None)
    )
    return f'<div class="planning-table"><table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table></div>'
