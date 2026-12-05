"""Shared session-only encounter operations for Director and Clinician dashboards.

Functions return new state; an exception leaves the caller's state untouched.
There are no file writes, Gradio imports, fitted models or global populations.
"""

from dataclasses import replace

import pandas as pd
import numpy as np

from history_data import HistoryDataset
import predict_model

# Educational single-encounter convention, not a clinically validated cutoff.
CLINICIAN_DEMO_THRESHOLD = 0.80


def clinician_label(probability: float) -> str:
    if (
        isinstance(probability, (bool, np.bool_))
        or not np.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("A finite model probability from 0 to 1 is required.")
    return (
        "Likely to return within 30 days"
        if probability >= CLINICIAN_DEMO_THRESHOLD
        else "Unlikely to return within 30 days"
    )


def predict_unassessed(history, predictor=None):
    if history is None:
        raise ValueError("Load a CSV or generate an incoming batch first.")
    pending = history.probabilities.isna()
    if not pending.any():
        return history
    probabilities = history.probabilities.copy()
    # Appending different schemas introduces all-missing union columns. Keep
    # each input boundary separate; validate all groups before returning state.
    for kind in history.input_kinds.loc[pending].unique():
        selected = pending & history.input_kinds.eq(kind)
        rows = history.rows.loc[selected].dropna(axis=1, how="all")
        features = predict_model.model_inputs(rows)
        result = (
            predictor(features)
            if predictor is not None
            else predict_model.predict(features, kind=kind)
        )
        if (
            not isinstance(result, pd.Series)
            or len(result) != len(features)
            or not result.index.equals(features.index)
        ):
            raise ValueError(
                "The model must return one aligned probability Series per encounter."
            )
        if not pd.api.types.is_numeric_dtype(
            result.dtype
        ) or pd.api.types.is_bool_dtype(result.dtype):
            raise ValueError("The model must return probabilities, not binary flags.")
        try:
            values = pd.to_numeric(result, errors="raise").astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("The model must return numeric probabilities.") from error
        if not np.isfinite(values).all() or not values.between(0, 1).all():
            raise ValueError("The model must return finite probabilities in [0, 1].")
        probabilities.loc[selected] = values
    return replace(history, probabilities=probabilities)


def toggle_actual(history):
    if history is None:
        raise ValueError("Load a CSV or generate an incoming batch first.")
    return replace(history, show_actual=not history.show_actual)


def add_incoming(
    current,
    rows,
    kind="processed",
    source="Simulated incoming encounters",
    predictor=None,
):
    """Predict only new encounters, then atomically append to the shared population."""
    rows = rows.drop(
        columns=[
            c
            for c in rows
            if c in {"readmitted", "readmitted_30d"}
            or c.startswith(("predict", "actual_", "outcome", "_"))
        ]
    ).copy()
    if (
        rows.empty
        or "encounter_id" not in rows
        or rows["encounter_id"].isna().any()
        or rows["encounter_id"].astype(str).str.strip().eq("").any()
        or rows["encounter_id"].duplicated().any()
    ):
        raise ValueError("Incoming encounters must have unique encounter identifiers.")
    if (
        current is not None
        and "encounter_id" in current.rows
        and rows["encounter_id"].isin(current.rows["encounter_id"]).any()
    ):
        raise ValueError("This encounter has already been submitted. Start a new form.")
    start = len(current.rows) if current is not None else 0
    rows.index = pd.RangeIndex(start, start + len(rows))
    new = HistoryDataset(source, "", rows, kind)
    new = replace(new, simulated=pd.Series(True, index=rows.index))
    new = predict_unassessed(new, predictor)
    if kind == "prepared":
        new = replace(
            new,
            clinician_labels=(new.probabilities >= CLINICIAN_DEMO_THRESHOLD).astype(
                "boolean"
            ),
        )
    if current is None:
        return new
    return HistoryDataset(
        source=(
            current.source
            if current.simulated.any()
            else f"{current.source} + demo encounters"
        ),
        sha256=current.sha256,
        rows=pd.concat([current.rows, new.rows]),
        kind=current.kind if current.kind == new.kind else "mixed",
        probabilities=pd.concat([current.probabilities, new.probabilities]),
        clinician_labels=pd.concat([current.clinician_labels, new.clinician_labels]),
        input_kinds=pd.concat([current.input_kinds, new.input_kinds]),
        simulated=pd.concat([current.simulated, new.simulated]),
        show_actual=current.show_actual,
    )
