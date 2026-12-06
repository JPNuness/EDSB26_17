"""Fixed cohort capacity policy shared by the Clinician notebook and dashboard."""

from math import ceil

import numpy as np
import pandas as pd

FOLLOW_UP_CAPACITY = 0.10


def apply_follow_up_policy(encounters, probabilities):
    """Rank a fully scored cohort; return notebook columns in original row order.

    IDs are compared as Python integers, including synthetic IDs larger than int64.
    Patient IDs, when available, are retained for display and never affect ranking.
    """
    if encounters.empty:
        raise ValueError("The cohort is empty. Load or add encounters first.")
    if "encounter_id" not in encounters:
        raise ValueError("Encounter IDs are required to rank the cohort.")
    ids = encounters["encounter_id"].astype(str)
    if not ids.str.fullmatch(r"[0-9]+").all():
        raise ValueError("Encounter IDs must be nonnegative whole numbers for ranking.")
    numeric_ids = ids.map(int)
    if numeric_ids.duplicated().any():
        raise ValueError("Encounter IDs must be numerically unique for ranking.")
    if isinstance(probabilities, pd.Series) and not probabilities.index.equals(
        encounters.index
    ):
        raise ValueError("Scores must align with the cohort's row order and index.")
    scores = pd.Series(probabilities).reset_index(drop=True)
    if len(scores) != len(encounters) or scores.isna().any():
        raise ValueError(
            "Score the complete cohort before generating the follow-up list."
        )
    if (
        not pd.api.types.is_numeric_dtype(scores.dtype)
        or pd.api.types.is_bool_dtype(scores.dtype)
        or not np.isfinite(scores).all()
        or not scores.between(0, 1).all()
    ):
        raise ValueError("Every encounter needs a finite probability in [0, 1].")
    columns = [c for c in ("encounter_id", "patient_nbr") if c in encounters]
    results = encounters[columns].reset_index(drop=True).copy()
    results["readmission_probability"] = scores
    ranking = results.assign(_numeric_id=numeric_ids.to_numpy()).sort_values(
        ["readmission_probability", "_numeric_id"], ascending=[False, True]
    )
    results["risk_rank"] = pd.Series(
        np.arange(1, len(results) + 1), index=ranking.index
    )
    results["follow_up"] = results.risk_rank <= ceil(FOLLOW_UP_CAPACITY * len(results))
    return results
