#!/usr/bin/env python
# coding: utf-8
"""
Deterministic tabular split helpers for non-Chemprop backends.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.cluster import KMeans
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .backend import (
    MIN_TRAINING_ROWS,
    InvalidPredictionInputError,
    insufficient_training_rows_message,
)


def _murcko_scaffold_smiles(smiles: str) -> str:
    if not isinstance(smiles, str) or not smiles.strip():
        return "NO_SCAFFOLD"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "NO_SCAFFOLD"
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or "NO_SCAFFOLD"
    except Exception:
        return "NO_SCAFFOLD"


def _target_counts(n_rows: int, split_sizes: List[float]) -> Dict[str, int]:
    train_size, val_size, test_size = split_sizes
    test_n = int(round(n_rows * test_size))
    val_n = int(round(n_rows * val_size))
    train_n = n_rows - test_n - val_n
    if train_n <= 0 or val_n <= 0 or test_n <= 0:
        raise InvalidPredictionInputError(
            "split_sizes produced an empty split; adjust split sizes or provide more rows."
        )
    return {"train": train_n, "val": val_n, "test": test_n}


def _group_balanced_split_payload(
    group_labels: List[str],
    *,
    split_sizes: List[float],
    random_state: int,
) -> List[Dict[str, List[int]]]:
    n_rows = len(group_labels)
    counts = _target_counts(n_rows, split_sizes)
    rng = np.random.default_rng(random_state)

    groups: Dict[str, List[int]] = {}
    for idx, label in enumerate(group_labels):
        groups.setdefault(label or "UNGROUPED", []).append(idx)

    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: len(item[1]), reverse=True)

    assigned = {"train": [], "val": [], "test": []}
    current = {"train": 0, "val": 0, "test": 0}

    for _, indices in group_items:
        best_split = None
        best_score = None
        for split_name in ("train", "val", "test"):
            remaining = counts[split_name] - current[split_name]
            projected = remaining - len(indices)
            overflow_penalty = 0 if projected >= 0 else abs(projected) * 10_000
            fill_ratio = current[split_name] / max(counts[split_name], 1)
            score = overflow_penalty + fill_ratio
            if best_score is None or score < best_score:
                best_score = score
                best_split = split_name
        assigned[best_split].extend(indices)
        current[best_split] += len(indices)

    all_indices = set(range(n_rows))
    allocated = set(assigned["train"]) | set(assigned["val"]) | set(assigned["test"])
    remainder = sorted(all_indices - allocated)
    if remainder:
        assigned["train"].extend(remainder)

    for split_name in assigned:
        assigned[split_name] = sorted({int(i) for i in assigned[split_name]})

    return [assigned]


def _feature_cluster_labels(
    df: pd.DataFrame,
    *,
    feature_columns: Optional[List[str]],
    random_state: int,
) -> List[str]:
    if not feature_columns:
        raise InvalidPredictionInputError("KMeans split requires explicit numeric feature columns.")
    missing = [column for column in feature_columns if column not in df.columns]
    if missing:
        raise InvalidPredictionInputError(f"KMeans split is missing feature columns: {missing}")
    n_rows = len(df)
    matrix = (
        df[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    )
    scaled = StandardScaler().fit_transform(matrix)
    n_clusters = max(3, min(20, int(math.sqrt(max(n_rows, 1) / 2.0))))
    n_clusters = min(n_clusters, n_rows)
    labels = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit_predict(scaled)
    return [f"cluster_{label}" for label in labels.tolist()]


def build_tabular_split_payload(
    *,
    df: pd.DataFrame,
    split_type: str,
    split_sizes: List[float],
    random_state: int,
    smiles_column: Optional[str] = None,
    feature_columns: Optional[List[str]] = None,
) -> List[Dict[str, List[int]]]:
    n_rows = len(df)
    if n_rows < MIN_TRAINING_ROWS:
        raise InvalidPredictionInputError(
            insufficient_training_rows_message(n_rows, backend_label="Split generation")
        )

    counts = _target_counts(n_rows, split_sizes)
    indices = np.arange(n_rows)

    if split_type == "random":
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=counts["test"],
            random_state=random_state,
            shuffle=True,
        )
        relative_val_size = counts["val"] / float(counts["train"] + counts["val"])
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=relative_val_size,
            random_state=random_state,
            shuffle=True,
        )
        return [
            {
                "train": sorted(int(i) for i in train_idx),
                "val": sorted(int(i) for i in val_idx),
                "test": sorted(int(i) for i in test_idx),
            }
        ]

    if split_type == "scaffold_balanced":
        if not smiles_column or smiles_column not in df.columns:
            raise InvalidPredictionInputError(
                "Scaffold split requires a valid smiles column in the training dataset."
            )
        scaffolds = [_murcko_scaffold_smiles(smiles) for smiles in df[smiles_column].tolist()]
        return _group_balanced_split_payload(
            scaffolds,
            split_sizes=split_sizes,
            random_state=random_state,
        )

    if split_type == "kmeans":
        labels = _feature_cluster_labels(
            df,
            feature_columns=feature_columns,
            random_state=random_state,
        )
        return _group_balanced_split_payload(
            labels,
            split_sizes=split_sizes,
            random_state=random_state,
        )

    raise InvalidPredictionInputError(
        f"Unsupported split_type for tabular split generation: {split_type}"
    )


def _finalize_split(
    assigned: Dict[str, List[int]],
    *,
    split_type: str,
    split_sizes: List[float],
    random_state: int,
) -> List[Dict[str, Any]]:
    clean: Dict[str, Any] = {
        split_name: sorted({int(i) for i in indices})
        for split_name, indices in assigned.items()
        if indices
    }
    payload_for_hash = {key: clean[key] for key in sorted(clean)}
    split_hash = hashlib.sha256(
        json.dumps(payload_for_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    clean["metadata"] = {
        "split_type": split_type,
        "split_sizes": [float(value) for value in split_sizes],
        "split_counts": {key: len(value) for key, value in payload_for_hash.items()},
        "has_validation": bool(clean.get("val")),
        "random_state": int(random_state),
        "split_hash": split_hash,
    }
    return [clean]


def build_repeated_kfold_split_payloads(
    *,
    df: pd.DataFrame,
    n_splits: int,
    n_repeats: int,
    random_state: int,
) -> Dict[str, List[Dict[str, Any]]]:
    n_rows = len(df)
    if n_rows < n_splits:
        raise InvalidPredictionInputError("Cross-validation requires at least n_splits rows.")
    if n_splits < 2:
        raise InvalidPredictionInputError("Cross-validation requires n_splits >= 2.")
    if n_repeats < 1:
        raise InvalidPredictionInputError("Cross-validation requires n_repeats >= 1.")

    payloads: Dict[str, List[Dict[str, Any]]] = {}
    splitter = RepeatedKFold(
        n_splits=int(n_splits),
        n_repeats=int(n_repeats),
        random_state=int(random_state),
    )
    for run_index, (train_idx, test_idx) in enumerate(splitter.split(np.arange(n_rows)), start=1):
        repeat_index = ((run_index - 1) // n_splits) + 1
        fold_index = ((run_index - 1) % n_splits) + 1
        label = f"cv_repeat_{repeat_index}_fold_{fold_index}"
        assigned = {
            "train": [int(idx) for idx in train_idx.tolist()],
            "test": [int(idx) for idx in test_idx.tolist()],
        }
        payload = _finalize_split(
            assigned,
            split_type="cross_validation",
            split_sizes=[len(train_idx) / n_rows, len(test_idx) / n_rows],
            random_state=random_state,
        )
        payload[0]["metadata"].update(
            {
                "cv_repeat": repeat_index,
                "cv_fold": fold_index,
                "cv_run_index": run_index,
                "n_splits": int(n_splits),
                "n_repeats": int(n_repeats),
            }
        )
        payloads[label] = payload
    return payloads


def build_full_train_split_payload(*, df: pd.DataFrame) -> List[Dict[str, Any]]:
    n_rows = len(df)
    if n_rows < 1:
        raise InvalidPredictionInputError("Final refit requires at least one row.")
    train_indices = list(range(n_rows))
    split_hash = hashlib.sha256(
        json.dumps({"train": train_indices}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return [
        {
            "train": train_indices,
            "metadata": {
                "split_type": "final_refit",
                "split_sizes": [1.0],
                "split_counts": {"train": int(n_rows)},
                "has_validation": False,
                "split_hash": split_hash,
                "final_refit": True,
            },
        }
    ]
