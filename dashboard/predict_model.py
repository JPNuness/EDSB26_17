"""Temporary classroom model. Replace predict() with fitted-model inference.

Input: feature-only pandas DataFrame, in encounter order. Output: a boolean
Series with exactly the same index. The random draws are NOT probabilities or
clinical risk estimates. rng is injectable so tests can control randomness.
See MODEL_HANDOVER.md for the processed-feature boundary and replacement steps.
"""

import random

import pandas as pd


def model_inputs(rows):
    """Keep targets, linkage/display fields and previous results out of inference."""
    excluded = {"readmitted", "readmitted_30d", "encounter_id", "patient_nbr", "split"}
    return rows.loc[
        :,
        [
            column
            for column in rows
            if column not in excluded
            and not column.startswith(("demo_", "predict", "actual_", "outcome", "_"))
        ],
    ].copy()


def predict(features, rng=None):
    """One simulated early flag per row: draw strictly below 0.2 => True."""
    rng = rng if rng is not None else random.SystemRandom()
    return pd.Series(
        [rng.random() < 0.2 for _ in range(len(features))],
        index=features.index,
        dtype="boolean",
    )
