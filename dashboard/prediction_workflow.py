"""Shared session-only encounter operations for Director and Clinician dashboards.

Functions return new state; an exception leaves the caller's state untouched.
There are no file writes, Gradio imports, fitted models or global populations.
"""

from dataclasses import replace
import random
from uuid import uuid4

import pandas as pd

from history_data import HistoryDataset
import predict_model


def predict_unassessed(history, predictor=None):
    if history is None:
        raise ValueError("Load a CSV or generate an incoming batch first.")
    pending = history.predictions.isna()
    if not pending.any():
        return history
    features = predict_model.model_inputs(history.rows.loc[pending])
    flags = (predictor or predict_model.predict)(features)
    if not isinstance(flags, pd.Series) or not flags.index.equals(features.index):
        raise ValueError(
            "The model must return one aligned pandas Series per encounter."
        )
    if flags.isna().any() or not flags.isin([True, False, 0, 1]).all():
        raise ValueError("The model must return binary flags without missing values.")
    predictions = history.predictions.copy()
    predictions.loc[pending] = flags.astype("boolean")
    return replace(history, predictions=predictions)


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
        predictions=pd.concat([current.predictions, new.predictions]),
        simulated=pd.concat([current.simulated, new.simulated]),
        show_actual=current.show_actual,
    )


def generate_batch(current, source, size=20, rng=None, predictor=None):
    """Sample processed profiles, remove outcomes, assign new IDs, predict new rows.

    Each simulated encounter represents a new simulated patient. Sampling is
    with replacement; copied profiles are not claims about real new patients.
    """
    if (
        isinstance(size, bool)
        or not isinstance(size, (int, float))
        or not 1 <= size <= 1000
        or int(size) != size
    ):
        raise ValueError("Choose a whole-number batch size from 1 to 1,000.")
    if source.kind != "processed" or source.rows.empty:
        raise ValueError("Incoming simulation requires a nonempty processed sample.")
    rng = rng if rng is not None else random.SystemRandom()
    batch = source.rows.iloc[rng.choices(range(len(source.rows)), k=int(size))].copy()
    # Prefixes distinguish synthetic identities from numeric source identifiers.
    existing_ids = set()
    if current is not None:
        for column in ("encounter_id", "patient_nbr"):
            if column in current.rows:
                existing_ids.update(current.rows[column].dropna().astype(str))
    while True:
        prefix = f"sim-{uuid4().hex}"
        encounters = [f"{prefix}-e-{n}" for n in range(len(batch))]
        patients = [f"{prefix}-p-{n}" for n in range(len(batch))]
        if not existing_ids.intersection(encounters + patients):
            break
    batch["encounter_id"] = encounters
    batch["patient_nbr"] = patients
    return add_incoming(current, batch, predictor=predictor)
