"""Read-only import of the supplied 50-column diabetes CSV format.

No dates are inferred from encounter IDs, row order, stay duration or source
outcome labels. All original cells remain strings, including '?' and 'None'.
"""

from dataclasses import dataclass
import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd

# Fixed source-file schema; this checkout does not contain the old audit script.
EXPECTED_COLUMNS = (
    "encounter_id patient_nbr race gender age weight admission_type_id "
    "discharge_disposition_id admission_source_id time_in_hospital payer_code "
    "medical_specialty num_lab_procedures num_procedures num_medications "
    "number_outpatient number_emergency number_inpatient diag_1 diag_2 diag_3 "
    "number_diagnoses max_glu_serum A1Cresult metformin repaglinide nateglinide "
    "chlorpropamide glimepiride acetohexamide glipizide glyburide tolbutamide "
    "pioglitazone rosiglitazone acarbose miglitol troglitazone tolazamide examide "
    "citoglipton insulin glyburide-metformin glipizide-metformin "
    "glimepiride-pioglitazone metformin-rosiglitazone metformin-pioglitazone "
    "change diabetesMed readmitted"
).split()

INTEGER_COLUMNS = (
    "encounter_id",
    "patient_nbr",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
)
OUTCOMES = ("<30", ">30", "NO")
UNKNOWN_OUTCOMES = (
    "",
    "?",
    "Unknown",
    "unknown",
    "NA",
    "N/A",
    "nan",
    "None",
    "null",
    "NULL",
)


@dataclass
class HistoryDataset:
    source: str
    sha256: str
    rows: pd.DataFrame
    kind: str = "raw"
    probabilities: pd.Series | None = None
    clinician_labels: pd.Series | None = None
    input_kinds: pd.Series | None = None
    simulated: pd.Series | None = None
    show_actual: bool = False

    def __post_init__(self):
        # An unavailable probability/label is never a negative result.
        if self.probabilities is None:
            self.probabilities = pd.Series(float("nan"), index=self.rows.index)
        if self.clinician_labels is None:
            self.clinician_labels = pd.Series(
                pd.NA, index=self.rows.index, dtype="boolean"
            )
        if self.input_kinds is None:
            self.input_kinds = pd.Series(self.kind, index=self.rows.index)
        if self.simulated is None:
            self.simulated = pd.Series(False, index=self.rows.index, dtype=bool)

    @property
    def actual_early(self):
        result = pd.Series(pd.NA, index=self.rows.index, dtype="boolean")
        if "readmitted" in self.rows:
            result = (
                self.rows["readmitted"]
                .map({"<30": True, ">30": False, "NO": False})
                .astype("boolean")
            )
        if "readmitted_30d" in self.rows:
            processed = (
                self.rows["readmitted_30d"]
                .map({"1": True, "0": False})
                .astype("boolean")
            )
            result = processed.combine_first(result)
        return result.mask(self.simulated, pd.NA)

    @property
    def summary(self):
        patients = None
        if (
            "patient_nbr" in self.rows
            and self.rows["patient_nbr"].notna().all()
            and self.rows["patient_nbr"].ne("").all()
        ):
            patients = int(self.rows["patient_nbr"].nunique())
        if self.kind == "processed":
            labels = self.rows.get(
                "readmitted_30d", pd.Series(dtype=str)
            ).value_counts()
            label_counts = labels.to_dict()
            positive = int(label_counts.get("1", 0))
            negative = int(label_counts.get("0", 0))
            return {
                "encounters": len(self.rows),
                "patients": patients,
                "<30": positive,
                ">30": 0,
                "NO": negative,
                "processed": True,
            }
        labels = self.rows.get("readmitted", pd.Series(dtype=str)).value_counts()
        return {
            "encounters": len(self.rows),
            "patients": patients,
            **{label: int(labels.get(label, 0)) for label in OUTCOMES},
        }


def load_history(path):
    """Validate a replacement snapshot; never append or rewrite the source file."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Choose a .csv file in the diabetic_data.csv format.")
    content = path.read_bytes()
    try:
        decoded = content.decode("utf-8-sig")
        reader = csv.reader(StringIO(decoded), strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)):
            raise ValueError("CSV contains duplicate column names.")
        processed = "readmitted_30d" in header or (
            "age_ordinal" in header
            and any(
                column.startswith(("race_", "admission_type_")) for column in header
            )
        )
        if processed:
            if len(header) < 2:
                raise ValueError(
                    "The processed CSV must contain features and readmitted_30d."
                )
            for number, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV row {number} has {len(row)} cells; expected {len(header)}."
                    )
            frame = pd.read_csv(
                BytesIO(content), encoding="utf-8-sig", dtype=str, keep_default_na=False
            )
            if frame.empty:
                raise ValueError("The CSV has column names but no sample rows.")
            if (
                "readmitted_30d" in frame
                and not frame["readmitted_30d"]
                .isin(("0", "1", *UNKNOWN_OUTCOMES))
                .all()
            ):
                raise ValueError(
                    "readmitted_30d must contain 0, 1 or an unknown value."
                )
            if "encounter_id" in frame and (
                frame["encounter_id"].eq("").any()
                or frame["encounter_id"].duplicated().any()
            ):
                raise ValueError("Encounter identifiers must be present and unique.")
            return HistoryDataset(
                path.name,
                hashlib.sha256(content).hexdigest(),
                frame,
                "processed",
            )
        if set(header) not in (
            set(EXPECTED_COLUMNS),
            set(EXPECTED_COLUMNS) - {"readmitted"},
        ):
            missing = sorted(set(EXPECTED_COLUMNS) - set(header))
            extra = sorted(set(header) - set(EXPECTED_COLUMNS))
            raise ValueError(
                f"Expected the 50 supplied columns. Missing: {missing}; extra: {extra}."
            )
        for number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"CSV row {number} has {len(row)} cells; expected {len(header)}."
                )
        frame = pd.read_csv(
            BytesIO(content), encoding="utf-8-sig", dtype=str, keep_default_na=False
        )
    except (UnicodeDecodeError, csv.Error, pd.errors.ParserError) as error:
        raise ValueError(
            "Cannot read this CSV; use UTF-8 and the supplied table format."
        ) from error
    if frame.empty:
        raise ValueError("The CSV has column names but no encounter rows.")
    # Reordered valid headers are accepted; stored fields have the source schema order.
    frame = frame.reindex(columns=EXPECTED_COLUMNS, fill_value="")
    for column in INTEGER_COLUMNS:
        if not frame[column].str.fullmatch(r"[0-9]+").all():
            raise ValueError(
                f"Column {column} must contain nonnegative whole-number values."
            )
    if frame["encounter_id"].duplicated().any():
        raise ValueError("Duplicate encounter_id values need correction before import.")
    if not frame["readmitted"].isin((*OUTCOMES, *UNKNOWN_OUTCOMES)).all():
        raise ValueError("readmitted must contain <30, >30, NO or an unknown value.")
    return HistoryDataset(path.name, hashlib.sha256(content).hexdigest(), frame)


def replace_history(path, current):
    """An invalid upload leaves the last valid snapshot available and labeled."""
    try:
        loaded = load_history(path)
    except (OSError, ValueError) as error:
        previous = (
            f"Still showing {current.source}."
            if current is not None
            else "No history loaded."
        )
        return current, f"Import rejected: {error} {previous}"
    return (
        loaded,
        f"Loaded {loaded.source}. This replaces the current snapshot; it does not add duplicate rows.",
    )
