"""Academic encounter form, source mappings and fixed preprocessing adapter.

The source dataset is read only. Drafts and the shared population are separate.
Clinical records use existing fixed cleaning/feature rules before the saved
model's fitted preprocessor is applied exactly once during inference.
"""

from functools import lru_cache
from html import escape
from pathlib import Path
import random
import re
import sys
from uuid import uuid4

import gradio as gr
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.dataset import add_features, clean_data, map_idc_9_to_band, read_id_mappings
from src.features import make_features
from prediction_workflow import CLINICIAN_DEMO_THRESHOLD, add_incoming

CONSTANT_MEDICATIONS = ("examide", "citoglipton")
MEDICATION_FIELDS = tuple(
    m for m in config.MEDICATIONS if m not in CONSTANT_MEDICATIONS
)
FORM_FIELDS = (
    "age",
    "gender",
    "race",
    "weight",
    "admission_type_id",
    "admission_source_id",
    "payer_code",
    "medical_specialty",
    "number_inpatient",
    "number_outpatient",
    "number_emergency",
    "diag_1",
    "diag_2",
    "diag_3",
    "number_diagnoses",
    "num_lab_procedures",
    "max_glu_serum",
    "A1Cresult",
    "num_medications",
    "change",
    *MEDICATION_FIELDS,
    "time_in_hospital",
    "num_procedures",
    "discharge_disposition_id",
)
COUNT_LABELS = {
    "number_inpatient": "Inpatient visits (previous year)",
    "number_outpatient": "Outpatient visits (previous year)",
    "number_emergency": "Emergency visits (previous year)",
    "number_diagnoses": "Total diagnoses recorded",
    "num_lab_procedures": "Lab tests performed during this stay",
    "num_medications": "Distinct medications administered (all types)",
    "time_in_hospital": "Length of stay (days)",
    "num_procedures": "Non-laboratory procedures during this stay",
}


def new_draft():
    token = uuid4().hex
    return {
        "encounter_id": f"sim-form-e-{token}",
        "patient_nbr": f"sim-form-p-{token}",
        "submitted": False,
    }


def humanize(value):
    value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(value))
    return value.replace("&", " & ").replace("-", " / ")


@lru_cache(maxsize=1)
def form_catalogue():
    """Cache read-only source profiles/options, never a user's population or draft."""
    source = pd.read_csv(
        config.RAW_CSV, dtype=str, keep_default_na=False, usecols=list(FORM_FIELDS)
    )
    mappings = read_id_mappings()
    choices = {}
    for column in (
        "admission_type_id",
        "admission_source_id",
        "discharge_disposition_id",
    ):
        choices[column] = [
            ("Unknown / not recorded" if label == "NULL" else label, str(code))
            for code, label in mappings[column].items()
        ]
    for column in (
        "age",
        "weight",
        "gender",
        "race",
        "payer_code",
        "medical_specialty",
    ):
        values = sorted(source[column].unique())
        labels = []
        for value in values:
            if value in {"?", "Unknown/Invalid"}:
                label = "Unknown / not recorded"
            elif column == "payer_code":
                # Only these descriptions are documented by the supplied dictionary.
                label = {
                    "BC": "Blue Cross / Blue Shield",
                    "MC": "Medicare",
                    "SP": "Self-pay",
                }.get(value, f"Other recorded payer ({value})")
            elif column in {"age", "weight"}:
                label = (
                    value[1:-1].replace("-", " to under ")
                    if value.startswith("[")
                    else f"Over {value[1:]}"
                )
            else:
                label = humanize(value)
            labels.append((label, value))
        choices[column] = labels
    for column in ("diag_1", "diag_2", "diag_3"):
        choices[column] = [
            (
                (
                    "Unknown / not documented"
                    if value == "?"
                    else f"{map_idc_9_to_band(value)} — {value}"
                ),
                value,
            )
            for value in sorted(source[column].unique())
        ]
    choices["max_glu_serum"] = [
        ("Not performed / not measured", "None"),
        ("Normal", "Norm"),
        ("Above 200 mg/dL (source category)", ">200"),
        ("Above 300 mg/dL", ">300"),
    ]
    choices["A1Cresult"] = [
        ("Not performed / not measured", "None"),
        ("Normal (source category)", "Norm"),
        ("Above 7% (source category)", ">7"),
        ("Above 8%", ">8"),
    ]
    choices["change"] = [
        ("Yes — dose or medication changed", "Ch"),
        ("No change recorded", "No"),
    ]
    for medication in MEDICATION_FIELDS:
        choices[medication] = [
            ("Not prescribed", "No"),
            ("Unchanged dose", "Steady"),
            ("Dose increased", "Up"),
            ("Dose decreased", "Down"),
        ]
    source = source.loc[
        ~source["discharge_disposition_id"]
        .astype(int)
        .isin(config.EXCLUDE_DISCHARGE_IDS),
        list(FORM_FIELDS),
    ].reset_index(drop=True)
    return source, choices


def random_form_values(source, rng):
    """Combine independently drawn observed field values, never derived features.

    Draws follow each field's observed frequencies, without preserving the
    associations between fields. These are unvalidated synthetic encounters.
    """
    if source.empty:
        raise ValueError("No eligible source values are available for simulation.")
    values = {column: rng.choice(source[column].to_numpy()) for column in FORM_FIELDS}
    for column in COUNT_LABELS:
        values[column] = int(values[column])
    return values


def autofill_form(rng=None):
    source, _ = form_catalogue()
    rng = rng if rng is not None else random.SystemRandom()
    values = random_form_values(source, rng)
    return new_draft(), values


def form_to_raw(values, draft):
    """Validate UI values and reconstruct one raw-format encounter, never an outcome."""
    _, choices = form_catalogue()
    raw = {}
    for column in FORM_FIELDS:
        value = values.get(column)
        if value is None or value == "":
            raise ValueError(
                f"Complete {COUNT_LABELS.get(column, column.replace('_', ' '))}; blank is not a negative result."
            )
        if column in COUNT_LABELS:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not float(value).is_integer()
            ):
                raise ValueError(f"{COUNT_LABELS[column]} must be a whole number.")
            minimum = 1 if column in {"time_in_hospital", "number_diagnoses"} else 0
            if value < minimum or (column == "time_in_hospital" and value > 14):
                raise ValueError(
                    f"{COUNT_LABELS[column]} is outside the supported dataset range."
                )
            raw[column] = int(value)
        else:
            if value not in {item[1] for item in choices[column]}:
                raise ValueError(
                    f"Choose a listed value for {column.replace('_', ' ')}."
                )
            raw[column] = int(value) if column.endswith("_id") else value
    if raw["discharge_disposition_id"] in config.EXCLUDE_DISCHARGE_IDS:
        raise ValueError(
            "This discharge disposition is excluded by the existing preprocessing. No encounter was submitted."
        )
    raw.update({medication: "No" for medication in CONSTANT_MEDICATIONS})
    raw["diabetesMed"] = (
        "Yes" if any(raw[m] != "No" for m in MEDICATION_FIELDS) else "No"
    )
    raw.update(
        {"encounter_id": draft["encounter_id"], "patient_nbr": draft["patient_nbr"]}
    )
    return pd.DataFrame([raw])


def prepare_encounter(raw):
    """Reuse fixed project rules; do not fit or imitate learned transformations."""
    # clean_data requires readmitted and creates a target. Discard that legacy
    # helper output immediately; an unobserved clinical outcome is never stored.
    missing_normalized = raw.mask(raw.eq("?"), float("nan"))
    cleaned = clean_data(missing_normalized.assign(readmitted="")).drop(
        columns=config.TARGET
    )
    if len(cleaned) != len(raw):
        raise ValueError("An encounter is excluded by existing preprocessing.")
    prepared = add_features(cleaned)
    row = make_features(prepared).copy()
    metadata = {
        "encounter_id": raw["encounter_id"].to_numpy(),
        "patient_nbr": raw["patient_nbr"].to_numpy(),
    }
    for display, column in {
        "demo_admission_type": "admission_type",
        "demo_age_band": "age",
        "demo_race": "race",
        "demo_diagnosis": "diag_1_group",
        "demo_max_glu_serum": "max_glu_serum",
        "demo_A1Cresult": "A1Cresult",
        "demo_prior_visits": "n_prior_visits",
        "demo_dosage_changes": "n_dosage_changes",
    }.items():
        metadata[display] = prepared[column].to_numpy()
    for medication in MEDICATION_FIELDS:
        metadata[f"demo_medication__{medication}"] = (
            prepared[medication].isin(["Steady", "Up", "Down"]).astype(int).to_numpy()
        )
    # Retain reviewed source information (including fields the model drops) in
    # session display metadata; model_inputs excludes every demo_* column.
    for column in FORM_FIELDS:
        metadata[f"demo_input__{column}"] = raw[column].to_numpy()
    row = pd.concat([row, pd.DataFrame(metadata, index=row.index)], axis=1)
    # Match CSV-backed session storage; numeric missing values stay missing.
    return row.map(lambda value: str(value) if pd.notna(value) else value)


def generate_batch(current, size=20, rng=None, predictor=None):
    """Generate synthetic field combinations and atomically add their predictions."""
    if (
        isinstance(size, bool)
        or not isinstance(size, (int, float))
        or not 1 <= size <= 1000
        or int(size) != size
    ):
        raise ValueError("Choose a whole-number batch size from 1 to 1,000.")
    source, _ = form_catalogue()
    rng = rng if rng is not None else random.SystemRandom()
    raw = pd.concat(
        [
            form_to_raw(random_form_values(source, rng), new_draft())
            for _ in range(int(size))
        ],
        ignore_index=True,
    )
    return add_incoming(
        current,
        prepare_encounter(raw),
        kind="prepared",
        source="Synthetic field-combination encounters",
        predictor=predictor,
    )


def register_encounter(current, draft, values, predictor=None):
    if draft["submitted"]:
        raise ValueError(
            "This form was already submitted. Use Clear Form or Auto-fill to start another encounter."
        )
    raw = form_to_raw(values, draft)
    rows = prepare_encounter(raw)
    updated = add_incoming(
        current,
        rows,
        kind="prepared",
        source="Clinician demo encounters",
        predictor=predictor,
    )
    return updated, {**draft, "submitted": True}


def review_form(draft, *values):
    try:
        fields = dict(zip(FORM_FIELDS, values))
        raw = form_to_raw(fields, draft).iloc[0]
        _, choices = form_catalogue()
        selected = lambda column: dict(
            (value, label) for label, value in choices[column]
        )[fields[column]]
        medications = [
            f"{humanize(m)}: {selected(m)}" for m in MEDICATION_FIELDS if raw[m] != "No"
        ]
        text = (
            f"**Ready for review:** {selected('age')} years; {selected('gender')}; {selected('race')}. "
            f"Admission: {selected('admission_type_id')}. Primary diagnosis: {selected('diag_1')}. "
            f"Stay: {raw['time_in_hospital']} days. Discharge: {selected('discharge_disposition_id')}. "
            f"Glucose: {selected('max_glu_serum')}; A1C: {selected('A1Cresult')}. "
            f"Medications: {'; '.join(medications) or 'none prescribed'}. Actual outcome: unknown. "
            "Submission uses the saved calibrated HGB_sigmoid model."
        )
        return escape(text)
    except (ValueError, KeyError) as error:
        return f"Review incomplete: {escape(str(error))}"


def build_clinician_form():
    """Return form controls; callbacks are wired to the shared state in app.py."""
    gr.Markdown(
        "## Patient Encounter Registration\n**Academic retrospective demonstration.** "
        "This form represents a completed inpatient encounter; results and discharge "
        "details become known during the stay. The saved model estimates the probability "
        "of recorded readmission within <30 days. This is not a medical device or a "
        "clinical decision-support recommendation."
    )
    gr.Markdown(
        f"**Educational classification convention:** probability at least "
        f"{CLINICIAN_DEMO_THRESHOLD:.0%} is labelled ‘Likely to return within 30 days’; "
        "lower probabilities are labelled ‘Unlikely to return within 30 days’. "
        "This cutoff is a demo setting and has not been clinically validated. "
        "The cohort top-10% capacity policy does not classify an individual encounter. "
        "An individual's outcome remains unknown after prediction.",
        elem_classes="compact-note",
    )
    try:
        _, choices = form_catalogue()
    except (OSError, ValueError) as error:
        gr.Markdown(
            f"Clinician form unavailable: provide the configured raw dataset and IDS_mapping.csv. {escape(str(error))}"
        )
        return None
    draft = gr.State(new_draft)
    fields = {}
    with gr.Row():
        autofill = gr.Button("Auto-fill Patient Information", variant="primary")
        clear = gr.Button("Clear Form")
    gr.Markdown(
        "Auto-fill creates a synthetic encounter by independently drawing each field "
        "from observed eligible source values. Combinations are not clinically validated. "
        "Fields remain editable; nothing is submitted or predicted until Submit is clicked.",
        elem_classes="compact-note",
    )

    def select(column, label):
        fields[column] = gr.Dropdown(
            choices[column], value=None, label=label, filterable=True
        )

    def count(column):
        fields[column] = gr.Number(
            value=None,
            label=COUNT_LABELS[column],
            precision=0,
            minimum=1 if column in {"time_in_hospital", "number_diagnoses"} else 0,
        )

    with gr.Accordion(
        "01 · Patient identification & demographics — administrative",
        open=True,
        elem_classes="administrative",
    ):
        gr.Markdown(
            "Patient and encounter identifiers are generated automatically. Each new form represents a new demo patient.",
            elem_classes="compact-note",
        )
        with gr.Row():
            select("age", "Age band (years)")
            fields["gender"] = gr.Radio(
                choices["gender"], value=None, label="Recorded gender"
            )
        with gr.Row():
            select("race", "Recorded race")
            select("weight", "Weight band (pounds, source dictionary)")
    with gr.Accordion(
        "02 · Admission information — administrative",
        open=False,
        elem_classes="administrative",
    ):
        with gr.Row():
            select("admission_type_id", "Admission type")
            select("admission_source_id", "Admission source")
        with gr.Row():
            select("payer_code", "Payer / insurance category")
            select("medical_specialty", "Admitting clinician's specialty")
    with gr.Accordion("03 · Previous hospital visits — clinical history", open=False):
        with gr.Row():
            for column in ("number_inpatient", "number_outpatient", "number_emergency"):
                count(column)
    with gr.Accordion("04 · Consultation & diagnoses — clinical", open=False):
        gr.Markdown(
            "Search the recorded ICD-9 codes and their project diagnosis groups. Blank differs from Unknown / not documented.",
            elem_classes="compact-note",
        )
        with gr.Row():
            select("diag_1", "Primary diagnosis")
            select("diag_2", "Secondary diagnosis")
        with gr.Row():
            select("diag_3", "Additional diagnosis")
            count("number_diagnoses")
    with gr.Accordion("05 · Laboratory tests & results — during the stay", open=False):
        count("num_lab_procedures")
        with gr.Row():
            select("max_glu_serum", "Maximum glucose result")
            select("A1Cresult", "HbA1c result")
    with gr.Accordion("06 · Medication & treatment — during the stay", open=False):
        gr.Markdown(
            "Record administered medications, not a treatment recommendation. Blank is unspecified; Not prescribed is an explicit negative. Medication totals include non-diabetes drugs.",
            elem_classes="compact-note",
        )
        with gr.Row():
            count("num_medications")
            fields["change"] = gr.Radio(
                choices["change"],
                value=None,
                label="Diabetes treatment changed during this stay?",
            )
        none = gr.Button("Mark all diabetes medications as not prescribed", size="sm")
        for title, medicines in (
            ("Common diabetes medications", config.COMMON_MEDICATIONS),
            (
                "Other recorded diabetes medications",
                [m for m in MEDICATION_FIELDS if m not in config.COMMON_MEDICATIONS],
            ),
        ):
            with gr.Accordion(title, open=title.startswith("Common")):
                for offset in range(0, len(medicines), 3):
                    with gr.Row():
                        for medication in medicines[offset : offset + 3]:
                            select(medication, humanize(medication).capitalize())
    with gr.Accordion(
        "07 · Hospital stay & discharge — completed at discharge", open=False
    ):
        with gr.Row():
            count("time_in_hospital")
            count("num_procedures")
        select(
            "discharge_disposition_id",
            "Discharge destination / disposition (administrative)",
        )
        gr.Markdown(
            "The existing preprocessing excludes hospice and expired dispositions; these cannot be submitted to this demo predictor.",
            elem_classes="compact-note",
        )
    gr.Markdown("### 08 · Review & submission")
    with gr.Row():
        review = gr.Button("Review Encounter")
        submit = gr.Button("Submit Patient Encounter", variant="primary")
    status = gr.Markdown("")
    return {
        "fields": fields,
        "draft": draft,
        "autofill": autofill,
        "clear": clear,
        "review": review,
        "submit": submit,
        "none": none,
        "status": status,
    }
