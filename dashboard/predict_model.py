"""Deterministic inference from the fixed, trusted HGB sigmoid artifact.

No fitting, threshold selection or source-data writes belong here. ``predict``
returns probabilities; cohort follow-up ranking is a separate application rule.
"""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src import config
from src.dataset import add_features, clean_data, read_id_mappings
from src.follow_up import FOLLOW_UP_CAPACITY

MODEL_DIR = PROJECT_ROOT / "reports/generated/prediction_models"
MANIFEST_PATH = Path(__file__).with_name("model_manifest.json")
ARTIFACT_PATH = MODEL_DIR / "readmission_model.joblib"
INPUT_PATHS = (
    "data/raw/diabetic_data.csv",
    "data/raw/IDS_mapping.csv",
    "reports/generated/selected_features.csv",
    "src/config.py",
    "src/dataset.py",
    "src/features.py",
)
MODEL_FILES = (
    "readmission_model.joblib",
    "model_metadata.json",
    "director_policy.json",
    "clinician_policy.json",
)
RAW_FEATURES = {
    "race",
    "gender",
    "age",
    "weight",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "time_in_hospital",
    "payer_code",
    "medical_specialty",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "diag_1",
    "diag_2",
    "diag_3",
    "number_diagnoses",
    "max_glu_serum",
    "A1Cresult",
    "change",
    "diabetesMed",
    *config.MEDICATIONS,
}
InputKind = Literal["auto", "raw", "prepared", "processed"]


class PredictionError(ValueError):
    """Unsupported input or inconsistent artifact; retain the previous state."""


def model_inputs(rows: pd.DataFrame) -> pd.DataFrame:
    """Exclude outcomes, identifiers, display metadata and previous outputs."""
    if not isinstance(rows, pd.DataFrame):
        raise PredictionError("Model input must be a pandas DataFrame.")
    if not rows.columns.is_unique or not all(isinstance(c, str) for c in rows):
        raise PredictionError("Model input needs unique, named columns.")
    excluded = {
        "readmitted",
        "readmitted_30d",
        "encounter_id",
        "patient_nbr",
        "split",
        "y",
        "label",
        "probability",
        "probabilities",
        "readmission_probability",
        "risk_score",
        "risk_probability",
    }
    prefixes = ("demo_", "predict", "actual", "outcome", "target", "y_", "_")
    return rows.loc[
        :,
        [
            c
            for c in rows
            if c.lower() not in excluded and not c.lower().startswith(prefixes)
        ],
    ].copy()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PredictionError(
            f"Cannot read required model file {path.name}: {error}"
        ) from error
    if not isinstance(result, dict):
        raise PredictionError(f"Invalid model document: {path.name}.")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise PredictionError(
            f"Required model/provenance file unavailable: {path}."
        ) from error
    return digest.hexdigest()


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


@lru_cache(maxsize=1)
def load_model() -> dict[str, Any]:
    """Verify before deserializing; cache the fixed bundle once per process.

    Restart after an intentional model replacement. No upload or user input can
    select the serialization path. The checked-in manifest is the trust anchor.
    """
    manifest = _read_json(MANIFEST_PATH)
    if manifest.get("schema_version") != 1:
        raise PredictionError(
            "Unsupported or missing model integrity manifest version."
        )
    hashes = manifest.get("model_files", {})
    if set(hashes) != set(MODEL_FILES):
        raise PredictionError(
            "The integrity manifest must cover the artifact, metadata and both policies."
        )
    for name in MODEL_FILES:
        if _sha256(MODEL_DIR / name) != hashes[name]:
            raise PredictionError(
                f"Model integrity check failed for {name}; restore the reviewed bundle."
            )
    metadata = _read_json(MODEL_DIR / "model_metadata.json")
    if (
        metadata.get("versions") != manifest.get("versions")
        or metadata["versions"] != _runtime_versions()
    ):
        raise PredictionError(
            f"Model version mismatch. Required {manifest.get('versions')}; running {_runtime_versions()}."
        )
    if manifest.get("input_files") != {
        p: _sha256(PROJECT_ROOT / p) for p in INPUT_PATHS
    }:
        raise PredictionError("Model training input/source integrity check failed.")
    fingerprint = hashlib.sha256()
    for name in INPUT_PATHS:
        with (PROJECT_ROOT / name).open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                fingerprint.update(block)
    if not (
        fingerprint.hexdigest()
        == metadata.get("input_fingerprint")
        == manifest.get("input_fingerprint")
    ):
        raise PredictionError(
            "Recorded model input fingerprint does not match the project inputs."
        )
    if (
        config.RAW_CSV.resolve() != (PROJECT_ROOT / INPUT_PATHS[0]).resolve()
        or config.IDS_CSV.resolve() != (PROJECT_ROOT / INPUT_PATHS[1]).resolve()
    ):
        raise PredictionError(
            "Configured raw/mapping paths differ from the fingerprinted model inputs."
        )
    features = metadata.get("features")
    if (
        not isinstance(features, list)
        or not features
        or len(set(features)) != len(features)
    ):
        raise PredictionError("Model metadata has no valid ordered input features.")
    if list(model_inputs(pd.DataFrame(columns=features))) != features:
        raise PredictionError("Model metadata contains a prohibited predictor.")
    if pd.read_csv(PROJECT_ROOT / INPUT_PATHS[2])[
        "feature"
    ].tolist() != features or features != manifest.get("features"):
        raise PredictionError(
            "Selected input feature names/order differ from the saved model contract."
        )
    director = _read_json(MODEL_DIR / "director_policy.json")
    clinician = _read_json(MODEL_DIR / "clinician_policy.json")
    if (
        metadata.get("model_name") != "HGB_sigmoid"
        or director.get("model_name") != metadata["model_name"]
        or director.get("method") != "probability_sum"
        or director.get("classification_threshold") is not None
        or clinician.get("model_name") != metadata["model_name"]
        or clinician.get("shared_model_file") != ARTIFACT_PATH.name
        or clinician.get("method") != "top_fraction_by_risk"
        or clinician.get("follow_up_capacity") != FOLLOW_UP_CAPACITY
        or clinician.get("classification_threshold") is not None
        or clinician.get("input_fingerprint") != metadata["input_fingerprint"]
    ):
        raise PredictionError(
            "Saved stakeholder policies do not match the shared model contract."
        )
    try:
        bundle = joblib.load(ARTIFACT_PATH)
        # The notebook updates only the sidecar's historical test_evaluated flag.
        # It is provenance, not an inference setting; all other fields must agree.
        for key in metadata.keys() - {"test_evaluated"}:
            if bundle.get(key) != metadata[key]:
                raise PredictionError(f"Artifact and metadata disagree on {key}.")
        preprocessor, model, calibrator = (
            bundle[k] for k in ("preprocessor", "model", "calibrator")
        )
        for fitted in (preprocessor, model, calibrator):
            check_is_fitted(fitted)
        outputs = list(preprocessor.get_feature_names_out())
        processed = manifest.get("processed_features")
        if (
            list(preprocessor.feature_names_in_) != features
            or outputs != manifest.get("output_features")
            or not isinstance(processed, list)
            or len(set(processed)) != len(processed)
            or not set(outputs) <= set(processed)
            or list(model_inputs(pd.DataFrame(columns=processed))) != processed
            or model.n_features_in_ != len(outputs)
            or calibrator.n_features_in_ != 1
            or list(model.classes_) != [0, 1]
            or list(calibrator.classes_) != [0, 1]
            or any(
                model.get_params()[k] != v
                for k, v in metadata["model_parameters"].items()
            )
        ):
            raise PredictionError(
                "Fitted model/preprocessor/calibrator contract is inconsistent."
            )
        bundle["processed_features"] = processed
    except PredictionError:
        raise
    except Exception as error:
        raise PredictionError(
            f"Cannot load the verified saved model: {error}"
        ) from error
    return bundle


def _invalid(message: str, values: pd.Series, mask: pd.Series) -> None:
    if mask.any():
        raise PredictionError(
            f"{message}; encounter row index(es): {list(values.index[mask][:5])}."
        )


def _numeric(frame: pd.DataFrame, columns: list[str], *, counts: bool) -> pd.DataFrame:
    result = frame.loc[:, columns].copy()
    for column in columns:
        values = pd.to_numeric(result[column], errors="coerce")
        bad = values.isna() | ~np.isfinite(values.astype(float))
        if counts:
            bad |= (values < 0) | (values % 1 != 0)
        _invalid(
            f"{column} must contain {'nonnegative whole numbers' if counts else 'finite numbers'}",
            values,
            bad,
        )
        result[column] = values.astype(float)
    return result


def _prepare_raw(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(RAW_FEATURES - set(frame))
    if missing:
        raise PredictionError(f"Raw source schema is incomplete. Missing: {missing}.")
    raw = frame.loc[:, sorted(RAW_FEATURES)].copy()
    counts = [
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
    ]
    raw[counts] = _numeric(raw, counts, counts=True)
    mappings = read_id_mappings()
    for column in (
        "admission_type_id",
        "discharge_disposition_id",
        "admission_source_id",
    ):
        _invalid(
            f"Unrecognised {column}", raw[column], ~raw[column].isin(mappings[column])
        )
    _invalid(
        "Discharge dispositions excluded by fixed cleaning cannot be predicted",
        raw["discharge_disposition_id"],
        raw["discharge_disposition_id"].isin(config.EXCLUDE_DISCHARGE_IDS),
    )
    for column in config.MEDICATIONS:
        _invalid(
            f"Invalid medication category in {column}",
            raw[column],
            ~raw[column].isin(["No", "Steady", "Up", "Down"]),
        )
    for column, categories in {
        "age": [f"[{n}-{n + 10})" for n in range(0, 100, 10)],
        "diabetesMed": ["Yes", "No"],
        "change": ["Ch", "No"],
        "max_glu_serum": ["None", "Norm", ">200", ">300"],
        "A1Cresult": ["None", "Norm", ">7", ">8"],
    }.items():
        _invalid(
            f"Unsupported raw category in {column}",
            raw[column],
            ~raw[column].isin(categories),
        )
    for column in ("diag_1", "diag_2", "diag_3"):
        values = raw[column].astype("string")
        valid = (
            values.str.fullmatch(r"(?:[EVev]?\d+(?:\.\d+)?|\?)", na=False)
            | raw[column].isna()
        )
        _invalid(f"Invalid ICD-9 value in {column}", values, ~valid)
        numeric_code = pd.to_numeric(values, errors="coerce")
        _invalid(
            f"Numeric ICD-9 value outside the fixed 1..999 groups in {column}",
            values,
            numeric_code.notna() & ~(numeric_code.ge(1) & numeric_code.lt(1000)),
        )
    # clean_data requires a training target placeholder. Never read a supplied
    # outcome; discard the placeholder and generated target immediately.
    raw = raw.mask(raw.eq("?"), np.nan)
    prepared = add_features(clean_data(raw.assign(readmitted="")))
    if len(prepared) != len(frame):
        raise PredictionError(
            "Fixed cleaning changed the row count; no prediction was committed."
        )
    prepared.index = frame.index
    return prepared.drop(columns=["readmitted", config.TARGET])


def _named_matrix(frame: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    features, preprocessor = bundle["features"], bundle["preprocessor"]
    missing = [c for c in features if c not in frame]
    if missing:
        raise PredictionError(
            f"Named feature schema is incomplete. Missing: {missing}."
        )
    selected = frame.loc[:, features].copy()
    categorical = list(
        preprocessor.named_transformers_["categorical"].feature_names_in_
    )
    numeric = [c for c in features if c not in categorical]
    selected[numeric] = _numeric(selected, numeric, counts=True)
    _invalid(
        "age_ordinal must be from 0 to 9",
        selected["age_ordinal"],
        ~selected["age_ordinal"].between(0, 9),
    )
    _invalid(
        "diabetesMed must be 0 or 1",
        selected["diabetesMed"],
        ~selected["diabetesMed"].isin([0, 1]),
    )
    for column in ("time_in_hospital", "number_diagnoses"):
        _invalid(f"{column} must be positive", selected[column], selected[column] < 1)
    encoder = preprocessor.named_transformers_["categorical"]
    for column, known, infrequent in zip(
        categorical, encoder.categories_, encoder.infrequent_categories_
    ):
        values = selected[column]
        missing_values = values.isna() | values.astype("string").str.strip().isin(
            ["", "?"]
        )
        _invalid(
            f"Missing prepared category in {column}; supply an explicit supported category",
            values,
            missing_values,
        )
        if not values.map(lambda v: isinstance(v, str)).all():
            raise PredictionError(f"Prepared category {column} must contain strings.")
        # Only the saved infrequent bucket can handle an unseen category. Without
        # it sklearn silently emits an all-zero category block, which we reject.
        if infrequent is None:
            _invalid(
                f"Unseen category in {column}; fitted encoder has no infrequent bucket",
                values,
                ~values.isin(known),
            )
    try:
        transformed = preprocessor.transform(selected)
    except Exception as error:
        raise PredictionError(
            f"Saved preprocessing rejected the named features: {error}"
        ) from error
    if not isinstance(transformed, pd.DataFrame) or not transformed.index.equals(
        frame.index
    ):
        raise PredictionError(
            "Saved preprocessing did not preserve the encounter index."
        )
    return transformed


def _processed_matrix(frame: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    names = list(bundle["preprocessor"].get_feature_names_out())
    missing = [c for c in names if c not in frame]
    if missing:
        raise PredictionError(
            f"Processed schema lacks exact fitted output names: {missing}."
        )
    matrix = _numeric(frame, names, counts=False)
    encoder = bundle["preprocessor"].named_transformers_["categorical"]
    output_names, start = list(encoder.get_feature_names_out()), 0
    for column, categories, infrequent in zip(
        encoder.feature_names_in_, encoder.categories_, encoder.infrequent_categories_
    ):
        width = (
            len(categories)
            if infrequent is None
            else len(categories) - len(infrequent) + 1
        )
        block = matrix[output_names[start : start + width]]
        _invalid(
            f"Processed {column} must have exactly one active fitted one-hot category",
            block.iloc[:, 0],
            ~block.isin([0, 1]).all(axis=1) | block.sum(axis=1).ne(1),
        )
        start += width
    _invalid(
        "Processed diabetesMed must be 0 or 1",
        matrix["diabetesMed"],
        ~matrix["diabetesMed"].isin([0, 1]),
    )
    return matrix


def _validate_schema(
    frame: pd.DataFrame, kind: InputKind, bundle: dict[str, Any]
) -> None:
    allowed = {
        "raw": RAW_FEATURES,
        "prepared": set(config.FINAL_FEATURES),
        "processed": set(bundle["processed_features"]),
    }[kind]
    unexpected = [c for c in frame if c not in allowed]
    if unexpected:
        raise PredictionError(
            f"Unsupported extra columns for {kind} inputs: {unexpected}."
        )


def predict(features: pd.DataFrame, *, kind: InputKind = "auto") -> pd.Series:
    """Return aligned finite calibrated probabilities, preserving row count/order.

    Raw rows use fixed cleaning/engineering, then the saved transform once;
    prepared rows use that transform once. Processed rows select exact fitted
    output names/order without transforming again. Known wider project schemas
    are allowed; unexpected nonmetadata columns reject the whole batch.
    """
    frame = model_inputs(features)
    if frame.empty:
        raise PredictionError("Provide at least one encounter with model features.")
    bundle = load_model()
    if kind == "auto":
        if "admission_type_id" in frame:
            kind = "raw"
        elif set(bundle["features"]) <= set(frame):
            kind = "prepared"
        elif set(bundle["preprocessor"].get_feature_names_out()) <= set(frame):
            kind = "processed"
        else:
            raise PredictionError(
                "Unsupported input schema: expected raw, prepared or exact fitted processed features."
            )
    if kind not in {"raw", "prepared", "processed"}:
        raise PredictionError(f"Unsupported model input kind: {kind!r}.")
    _validate_schema(frame, kind, bundle)
    if kind == "raw":
        matrix = _named_matrix(_prepare_raw(frame), bundle)
    elif kind == "prepared":
        matrix = _named_matrix(frame, bundle)
    elif kind == "processed":
        matrix = _processed_matrix(frame, bundle)
    if (
        list(matrix) != list(bundle["preprocessor"].get_feature_names_out())
        or not matrix.index.equals(features.index)
        or len(matrix) != len(features)
    ):
        raise PredictionError(
            "Inference matrix feature order/index/row count is inconsistent."
        )
    values = np.asarray(matrix, dtype=float)
    if not np.isfinite(values).all():
        raise PredictionError("Saved preprocessing returned nonfinite model inputs.")
    try:
        with threadpool_limits(limits=2):
            raw = bundle["model"].predict_proba(values)[:, 1]
            clipped = np.clip(raw, 1e-6, 1 - 1e-6)
            probabilities = bundle["calibrator"].predict_proba(
                np.log(clipped / (1 - clipped)).reshape(-1, 1)
            )[:, 1]
    except Exception as error:
        raise PredictionError(f"Saved model inference failed: {error}") from error
    if (
        probabilities.shape != (len(features),)
        or not np.isfinite(probabilities).all()
        or not ((probabilities >= 0) & (probabilities <= 1)).all()
    ):
        raise PredictionError("Saved model returned invalid probability length/range.")
    return pd.Series(
        probabilities, index=features.index, name="readmission_probability", dtype=float
    )
