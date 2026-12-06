"""Frozen official-train interface and internal-fit categorical encoding.

See IO_CONTRACT.md. This module has no empirical entry point, performs no model
fit, and never invokes the historical NIJ forensic gate. A calling runner must
verify its payload and execution hashes before calling load_official_train.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np


TARGET_COLUMN = "Recidivism_Within_3years"
ID_COLUMN = "ID"
SPLIT_COLUMN = "Training_Sample"

# Literal CSV aliases taken from the reviewed, static _nij_loader.COLMAP.
FEATURE_COLUMNS = (
    "Gender", "Race", "Age_at_Release", "Residence_PUMA",
    "Supervision_Risk_Score_First", "Supervision_Level_First",
    "Education_Level", "Dependents", "Prison_Offense", "Prison_Years",
    "Prior_Arrest_Episodes_Felony", "Prior_Arrest_Episodes_Misd",
    "Prior_Arrest_Episodes_Violent", "Prior_Arrest_Episodes_Property",
    "Prior_Arrest_Episodes_Drug", "_v1", "Prior_Arrest_Episodes_DVCharges",
    "Prior_Arrest_Episodes_GunCharges", "Prior_Conviction_Episodes_Felony",
    "Prior_Conviction_Episodes_Misd", "Prior_Conviction_Episodes_Viol",
    "Prior_Conviction_Episodes_Prop", "Prior_Conviction_Episodes_Drug",
    "_v2", "_v3", "_v4", "Prior_Revocations_Parole",
    "Prior_Revocations_Probation",
)
CSV_SCHEMA = (
    "ID", "Gender", "Race", "Age_at_Release", "Residence_PUMA",
    "Gang_Affiliated", "Supervision_Risk_Score_First",
    "Supervision_Level_First", "Education_Level", "Dependents",
    "Prison_Offense", "Prison_Years", "Prior_Arrest_Episodes_Felony",
    "Prior_Arrest_Episodes_Misd", "Prior_Arrest_Episodes_Violent",
    "Prior_Arrest_Episodes_Property", "Prior_Arrest_Episodes_Drug", "_v1",
    "Prior_Arrest_Episodes_DVCharges", "Prior_Arrest_Episodes_GunCharges",
    "Prior_Conviction_Episodes_Felony", "Prior_Conviction_Episodes_Misd",
    "Prior_Conviction_Episodes_Viol", "Prior_Conviction_Episodes_Prop",
    "Prior_Conviction_Episodes_Drug", "_v2", "_v3", "_v4",
    "Prior_Revocations_Parole", "Prior_Revocations_Probation",
    "Condition_MH_SA", "Condition_Cog_Ed", "Condition_Other",
    "Violations_ElectronicMonitoring", "Violations_Instruction",
    "Violations_FailToReport", "Violations_MoveWithoutPermission",
    "Delinquency_Reports", "Program_Attendances", "Program_UnexcusedAbsences",
    "Residence_Changes", "Avg_Days_per_DrugTest", "DrugTests_THC_Positive",
    "DrugTests_Cocaine_Positive", "DrugTests_Meth_Positive",
    "DrugTests_Other_Positive", "Percent_Days_Employed", "Jobs_Per_Year",
    "Employment_Exempt", "Recidivism_Within_3years", "Recidivism_Arrest_Year1",
    "Recidivism_Arrest_Year2", "Recidivism_Arrest_Year3", "Training_Sample",
)


class DataContractError(ValueError):
    """Input or frozen-interface violation; no partial data is returned."""


@dataclass(frozen=True)
class TrainData:
    rows: tuple[Mapping[str, str], ...]
    target: np.ndarray
    ids: tuple[str, ...]
    strata: tuple[tuple[str, str], ...]
    metadata: Mapping[str, object]


def _frozen_features(feature_columns: Iterable[str] | None) -> tuple[str, ...]:
    chosen = FEATURE_COLUMNS if feature_columns is None else tuple(feature_columns)
    if chosen != FEATURE_COLUMNS:
        raise DataContractError("feature_columns must equal the frozen 28-feature list, in order")
    return chosen


def load_official_train(
    path: str | Path,
    feature_columns: Iterable[str] | None = None,
    id_column: str = ID_COLUMN,
    label_column: str = TARGET_COLUMN,
) -> TrainData:
    """Read whole CSV records while exposing official-train values only.

    On official-test rows, application logic accesses only the split token and
    increments a counter. DictReader physically parses all record fields. This
    is a model/analysis exclusion boundary, not a test-bytes-never-read claim.
    """
    features = _frozen_features(feature_columns)
    if id_column != ID_COLUMN or label_column != TARGET_COLUMN:
        raise DataContractError("ID and endpoint must equal the frozen contract")
    rows, labels, ids, strata = [], [], [], []
    seen_ids: set[str] = set()
    n_test = 0
    n_parsed = 0
    try:
        with open(path, "r", encoding="utf-8-sig", errors="strict", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            header = reader.fieldnames
            if header is None:
                raise DataContractError("CSV header is absent")
            if len(header) != len(set(header)):
                raise DataContractError("CSV header contains duplicate column names")
            if len(header) != len(CSV_SCHEMA) or set(header) != set(CSV_SCHEMA):
                raise DataContractError("CSV header must match the frozen 54-name schema")
            for ordinal, row in enumerate(reader, start=1):
                n_parsed += 1
                split = row[SPLIT_COLUMN]
                if split == "0":
                    n_test += 1
                    continue  # Do not inspect any other test-side field.
                if split != "1":
                    raise DataContractError(f"invalid split token at data row {ordinal}")
                if None in row or any(row[name] is None for name in CSV_SCHEMA):
                    raise DataContractError(f"malformed training row at data row {ordinal}")
                label = row[TARGET_COLUMN]
                if label not in ("Yes", "No"):
                    raise DataContractError(f"invalid training endpoint at data row {ordinal}")
                identifier = row[ID_COLUMN]
                if not identifier.strip():
                    raise DataContractError(f"empty training ID at data row {ordinal}")
                if identifier in seen_ids:
                    raise DataContractError(f"duplicate training ID at data row {ordinal}")
                seen_ids.add(identifier)
                ids.append(identifier)
                labels.append(1.0 if label == "Yes" else 0.0)
                rows.append(MappingProxyType({name: row[name] for name in features}))
                strata.append((row["Race"].strip(), row["Gender"].strip()))
    except (UnicodeError, csv.Error) as exc:
        raise DataContractError("CSV decoding or parsing failed") from exc
    if not rows:
        raise DataContractError("official training partition is empty")
    target = np.asarray(labels, dtype=np.float64)
    target.setflags(write=False)
    metadata = MappingProxyType({
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "n_raw_features": len(FEATURE_COLUMNS),
        "n_train": len(rows),
        "n_test_excluded": n_test,
        "n_rows_physically_parsed": n_parsed,
        "physical_csv_read": "full_records_including_test_values",
        "official_test_values_used_by_application": False,
        "official_test_labels_validated": False,
        "official_test_features_summarized": False,
        "test_rows_returned": 0,
        "id_used_as_feature": False,
        "listwise_deletion_count": 0,
        "missing_predictors": "retained_for_explicit_encoder_bucket",
        "historical_test_exposure": "not_established_by_this_interface",
    })
    return TrainData(tuple(rows), target, tuple(ids), tuple(strata), metadata)


def _category(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DataContractError("raw categories must be strings or None")
    token = value.strip()
    return token if token else None


def _normalize_row(row: Mapping[str, object], features: tuple[str, ...]) -> tuple[str | None, ...]:
    if not isinstance(row, Mapping) or set(row) != set(features):
        raise DataContractError("encoder rows must contain exactly the frozen feature names")
    return tuple(_category(row[name]) for name in features)


class CategoryEncoder:
    """Full one-hot encoding, fitted exactly once on internal fit rows.

    Reserved buckets have typed identities independent of raw string levels.
    No validation/test categories are learned through transform.
    """
    def __init__(self, feature_columns: Iterable[str] | None = None):
        self.feature_columns = _frozen_features(feature_columns)
        self._fitted = False

    def fit(self, rows: Iterable[Mapping[str, object]]) -> "CategoryEncoder":
        if self._fitted:
            raise DataContractError("encoder refit is prohibited; create a new internal-fit encoder")
        discovered = {name: set() for name in self.feature_columns}
        n_fit = 0
        for row in rows:
            normalized = _normalize_row(row, self.feature_columns)
            n_fit += 1
            for name, value in zip(self.feature_columns, normalized):
                if value is not None:
                    discovered[name].add(value)
        if n_fit == 0:
            raise DataContractError("encoder requires nonempty internal fit rows")
        levels, groups, lookup, names = {}, {}, {}, []
        for name in self.feature_columns:
            observed = tuple(sorted(discovered[name]))
            start = len(names)
            levels[name] = observed
            names.extend((f"{name}::Missing", f"{name}::Unknown"))
            names.extend(f"{name}::Value({json.dumps(value, ensure_ascii=False)})" for value in observed)
            groups[name] = tuple(range(start, len(names)))
            lookup[name] = {value: start + 2 + offset for offset, value in enumerate(observed)}
        # Commit only after all rows and the schema have passed.
        self.levels = MappingProxyType(levels)
        self.feature_groups = MappingProxyType(groups)
        self.column_names = tuple(names)
        self.n_columns = len(names)
        self.n_fit = n_fit
        self._lookup = lookup
        self._fitted = True
        return self

    def transform(self, rows: Iterable[Mapping[str, object]]) -> np.ndarray:
        if not self._fitted:
            raise DataContractError("encoder must be fitted on internal fit rows before transform")
        normalized_rows = [_normalize_row(row, self.feature_columns) for row in rows]
        matrix = np.zeros((len(normalized_rows), self.n_columns), dtype=np.float64)
        for row_index, values in enumerate(normalized_rows):
            for name, value in zip(self.feature_columns, values):
                group = self.feature_groups[name]
                index = group[0] if value is None else self._lookup[name].get(value, group[1])
                matrix[row_index, index] = 1.0
        return matrix

    def to_dict(self) -> dict[str, object]:
        if not self._fitted:
            raise DataContractError("cannot describe an unfitted encoder")
        return {
            "kind": "all_raw_features_categorical_full_one_hot",
            "fitted_partition": "caller_internal_fit_only",
            "feature_columns": list(self.feature_columns),
            "n_fit": self.n_fit,
            "n_columns": self.n_columns,
            "column_names": list(self.column_names),
            "feature_groups": {name: list(group) for name, group in self.feature_groups.items()},
            "levels": {name: list(values) for name, values in self.levels.items()},
            "bucket_order": ["Missing", "Unknown", "sorted_internal_fit_levels"],
            "missing_normalization": "None_or_stripped_empty_string",
            "unknown_normalization": "unseen_nonmissing_validation_value",
            "numeric_scale_inferred": False,
            "listwise_deletion": False,
            "scaling": "runner_must_freeze_internal_fit_only_strategy",
        }


def group_sum(encoded_attributions: np.ndarray, feature_groups: Mapping[str, tuple[int, ...]]) -> np.ndarray:
    """Sum encoded attributions to raw groups; require a disjoint full cover."""
    values = np.asarray(encoded_attributions, dtype=np.float64)
    if values.ndim < 1 or not np.all(np.isfinite(values)):
        raise DataContractError("encoded attributions must be a finite non-scalar array")
    groups = tuple(tuple(indices) for indices in feature_groups.values())
    flattened = [index for group in groups for index in group]
    if any(not isinstance(index, (int, np.integer)) for index in flattened):
        raise DataContractError("feature group indices must be integers")
    if sorted(flattened) != list(range(values.shape[-1])) or any(not group for group in groups):
        raise DataContractError("feature groups must disjointly cover every encoded column")
    return np.stack([np.sum(values[..., group], axis=-1) for group in groups], axis=-1)
