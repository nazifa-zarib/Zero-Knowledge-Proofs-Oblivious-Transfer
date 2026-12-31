"""
Assignment 2: Privacy-Preserving Federated Learning for ECG Arrhythmia Classification

Run in VS Code:
    python -m pip install -r requirements.txt
    python ecg_federated_assignment.py

The script downloads MIT-BIH through WFDB on its first run, preprocesses annotated
beats, creates record-wise train/validation/test partitions, simulates IID and
Non-IID hospitals, trains FedAvg models, trains a centralized reference model,
and saves metrics/plots under ./results.

Important:
- Raw ECG recordings are processed locally by this simulation script.
- This is a research/teaching simulation, not a clinically validated system.
- Record-wise splitting helps reduce leakage between train, validation and test.
"""

from __future__ import annotations

import copy
import json
import random
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# 1. Project configuration
# ---------------------------------------------------------------------------

SEED = 27
DATA_DIRECTORY = Path("data") / "mitdb"
RESULT_DIRECTORY = Path("results")

CLIENT_COUNT = 5
COMMUNICATION_ROUNDS = 15
LOCAL_EPOCHS = 2
CLIENT_FRACTION = 1.0
BATCH_SIZE = 128
LEARNING_RATE = 0.001
DIRICHLET_ALPHA = 0.35

# MIT-BIH is sampled at 360 Hz. Each beat window contains 0.2 s before
# and 0.4 s after the annotated R-peak: 216 samples in total.
SAMPLES_BEFORE = 72
SAMPLES_AFTER = 144
EXPECTED_SAMPLE_RATE = 360

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
NUMBER_OF_CLASSES = len(CLASS_NAMES)

# AAMI-style grouping of MIT-BIH annotation symbols.
AAMI_SYMBOL_GROUPS = {
    "N": {"N", "L", "R", "e", "j"},
    "S": {"A", "a", "J", "S"},
    "V": {"V", "E"},
    "F": {"F"},
    "Q": {"/", "f", "Q", "?"},
}

RECORD_IDS = [
    "100", "101", "102", "103", "104", "105", "106", "107",
    "108", "109", "111", "112", "113", "114", "115", "116",
    "117", "118", "119", "121", "122", "123", "124", "200",
    "201", "202", "203", "205", "207", "208", "209", "210",
    "212", " with_spaces ", "213", "214", "215", "217", "219",
    "220", "221", "222", "223", "228", "230", "231", "232",
    "233", "234",
]
# Remove the accidental whitespace placeholder and keep valid database IDs.
RECORD_IDS = [record.strip() for record in RECORD_IDS if record.strip()]


# ---------------------------------------------------------------------------
# 2. Reproducibility and device
# ---------------------------------------------------------------------------

def set_random_seed(seed: int = SEED) -> None:
    """Set random seeds so that experiments are more reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    """Use a CUDA GPU when available; otherwise use the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 3. ECG preprocessing and dataset loading
# ---------------------------------------------------------------------------

def map_annotation_to_class(symbol: str) -> str | None:
    """Map an MIT-BIH beat annotation to one of five AAMI classes."""
    for class_name, symbols in AAMI_SYMBOL_GROUPS.items():
        if symbol in symbols:
            return class_name
    return None


def bandpass_filter(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply a Butterworth band-pass filter to reduce baseline/noise effects."""
    low_cutoff = 0.5
    high_cutoff = min(40.0, sample_rate / 2.0 - 1.0)
    if high_cutoff <= low_cutoff:
        return signal.astype(np.float32)

    filter_sections = butter(
        3,
        [low_cutoff, high_cutoff],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    return sosfiltfilt(filter_sections, signal).astype(np.float32)


def normalize_beat(beat: np.ndarray) -> np.ndarray:
    """Apply per-beat z-score normalization."""
    mean_value = float(np.mean(beat))
    standard_deviation = float(np.std(beat))
    if standard_deviation < 1e-8:
        return np.zeros_like(beat, dtype=np.float32)
    return ((beat - mean_value) / standard_deviation).astype(np.float32)


def download_database_if_needed() -> None:
    """Download the public MIT-BIH Arrhythmia Database when it is not present."""
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    if not any(DATA_DIRECTORY.glob("*.dat")):
        print("Downloading MIT-BIH Arrhythmia Database (first run only)...")
        wfdb.dl_database("mitdb", dl_dir=str(DATA_DIRECTORY))
    else:
        print(f"Using existing MIT-BIH files in: {DATA_DIRECTORY.resolve()}")


def load_mitbih_beats() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read ECG records and annotations.

    Returns:
        beat_array: (number_of_beats, 216)
        label_array: integer class IDs
        record_groups: record ID associated with each beat
    """
    download_database_if_needed()

    beat_segments: List[np.ndarray] = []
    beat_labels: List[int] = []
    record_groups: List[str] = []

    successful_records = 0

    for record_id in RECORD_IDS:
        try:
            record = wfdb.rdrecord(str(DATA_DIRECTORY / record_id))
            annotation = wfdb.rdann(str(DATA_DIRECTORY / record_id), "atr")
        except Exception as error:
            warnings.warn(f"Skipping record {record_id}: {error}")
            continue

        sample_rate = int(record.fs)
        if sample_rate != EXPECTED_SAMPLE_RATE:
            warnings.warn(
                f"Record {record_id} has sampling rate {sample_rate}; "
                f"expected {EXPECTED_SAMPLE_RATE}. Skipping it."
            )
            continue

        # Prefer the modified-lead-II channel when it is available.
        channel_names = [name.upper() for name in record.sig_name]
        selected_channel = 0
        for candidate in ("MLII", "II"):
            if candidate in channel_names:
                selected_channel = channel_names.index(candidate)
                break

        raw_signal = record.p_signal[:, selected_channel].astype(np.float32)
        filtered_signal = bandpass_filter(raw_signal, sample_rate)

        beats_from_this_record = 0

        for sample_index, symbol in zip(annotation.sample, annotation.symbol):
            class_name = map_annotation_to_class(symbol)
            if class_name is None:
                continue

            left_edge = int(sample_index) - SAMPLES_BEFORE
            right_edge = int(sample_index) + SAMPLES_AFTER

            # Ignore beats too close to a recording boundary.
            if left_edge < 0 or right_edge > len(filtered_signal):
                continue

            beat = filtered_signal[left_edge:right_edge]
            if len(beat) != SAMPLES_BEFORE + SAMPLES_AFTER:
                continue
            if not np.all(np.isfinite(beat)):
                continue

            beat_segments.append(normalize_beat(beat))
            beat_labels.append(CLASS_TO_ID[class_name])
            record_groups.append(record_id)
            beats_from_this_record += 1

        if beats_from_this_record:
            successful_records += 1
            print(f"Loaded record {record_id}: {beats_from_this_record:,} beats")

    if not beat_segments:
        raise RuntimeError(
            "No ECG beats were loaded. Check the dataset download and file paths."
        )

    beat_array = np.stack(beat_segments).astype(np.float32)
    label_array = np.asarray(beat_labels, dtype=np.int64)
    group_array = np.asarray(record_groups)

    print(f"\nRecords used: {successful_records}")
    print(f"Total usable beats: {len(beat_array):,}")
    print("Class counts:", dict(Counter(label_array.tolist())))

    return beat_array, label_array, group_array


# ---------------------------------------------------------------------------
# 4. Record-wise train / validation / test partition
# ---------------------------------------------------------------------------

def group_train_validation_test_split(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Split by recording ID, rather than randomly splitting individual beats.

    This reduces the chance that beats from the same recording appear in
    both training and held-out evaluation sets.
    """
    first_split = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=SEED
    )
    train_validation_indices, test_indices = next(
        first_split.split(features, labels, groups)
    )

    remaining_features = features[train_validation_indices]
    remaining_labels = labels[train_validation_indices]
    remaining_groups = groups[train_validation_indices]

    second_split = GroupShuffleSplit(
        n_splits=1, test_size=0.1875, random_state=SEED + 1
    )
    train_relative_indices, validation_relative_indices = next(
        second_split.split(
            remaining_features, remaining_labels, remaining_groups
        )
    )

    train_indices = train_validation_indices[train_relative_indices]
    validation_indices = train_validation_indices[validation_relative_indices]

    partitions = {
        "train_x": features[train_indices],
        "train_y": labels[train_indices],
        "train_groups": groups[train_indices],
        "validation_x": features[validation_indices],
        "validation_y": labels[validation_indices],
        "validation_groups": groups[validation_indices],
        "test_x": features[test_indices],
        "test_y": labels[test_indices],
        "test_groups": groups[test_indices],
    }

    print("\nRecord-wise partition:")
    for split_name in ("train", "validation", "test"):
        group_values = partitions[f"{split_name}_groups"]
        label_values = partitions[f"{split_name}_y"]
        print(
            f"  {split_name:10s}: {len(label_values):7,} beats, "
            f"{len(np.unique(group_values)):2d} records, "
            f"classes={dict(Counter(label_values.tolist()))}"
        )

    return partitions


# ---------------------------------------------------------------------------
# 5. Simulated hospital/client partitions
# ---------------------------------------------------------------------------

def make_iid_clients(
    features: np.ndarray,
    labels: np.ndarray,
    client_count: int,
) -> List[np.ndarray]:
    """Distribute each class approximately evenly among clients."""
    rng = np.random.default_rng(SEED)
    client_indices: List[List[int]] = [[] for _ in range(client_count)]

    for class_id in range(NUMBER_OF_CLASSES):
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)
        class_chunks = np.array_split(class_indices, client_count)

        for client_id, chunk in enumerate(class_chunks):
            client_indices[client_id].extend(chunk.tolist())

    return [
        np.asarray(sorted(indices), dtype=np.int64)
        for indices in client_indices
    ]


def make_non_iid_clients(
    labels: np.ndarray,
    client_count: int,
    dirichlet_alpha: float = DIRICHLET_ALPHA,
) -> List[np.ndarray]:
    """
    Create label-skewed clients using a Dirichlet distribution.

    Smaller alpha generally produces stronger differences in class
    proportions between simulated hospitals.
    """
    rng = np.random.default_rng(SEED + 10)
    client_indices: List[List[int]] = [[] for _ in range(client_count)]

    for class_id in range(NUMBER_OF_CLASSES):
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)

        proportions = rng.dirichlet(
            np.full(client_count, dirichlet_alpha)
        )
        split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
        class_chunks = np.split(class_indices, split_points)

        for client_id, chunk in enumerate(class_chunks):
            client_indices[client_id].extend(chunk.tolist())

    # A few clients may be empty for very small classes. Rebalance by moving
    # a small number of examples from the largest client when necessary.
    for empty_client in range(client_count):
        if not client_indices[empty_client]:
            donor = max(range(client_count), key=lambda idx: len(client_indices[idx]))
            if len(client_indices[donor]) > 1:
                client_indices[empty_client].append(client_indices[donor].pop())

    return [
        np.asarray(sorted(indices), dtype=np.int64)
        for indices in client_indices
    ]


def split_client_train_validation(
    client_indices: List[np.ndarray],
    labels: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create a local train/validation split for every simulated client."""
    local_splits = []

    for client_id, indices in enumerate(client_indices):
        if len(indices) < 2:
            local_splits.append((indices, np.asarray([], dtype=np.int64)))
            continue

        local_labels = labels[indices]
        try:
            train_ids, validation_ids = train_test_split(
                indices,
                test_size=0.15,
                random_state=SEED + client_id,
                stratify=local_labels,
            )
        except ValueError:
            train_ids, validation_ids = train_test_split(
                indices,
                test_size=0.15,
                random_state=SEED + client_id,
            )

        local_splits.append((train_ids, validation_ids))

    return local_splits


def print_client_distribution(
    client_splits: List[Tuple[np.ndarray, np.ndarray]],
    labels: np.ndarray,
    title: str,
) -> None:
    print(f"\n{title} client label distribution:")
    for client_id, (train_indices, validation_indices) in enumerate(client_splits):
        counts = Counter(labels[train_indices].tolist())
        readable_counts = {
            CLASS_NAMES[class_id]: counts.get(class_id, 0)
            for class_id in range(NUMBER_OF_CLASSES)
        }
        print(
            f"  Client {client_id + 1}: "
            f"train={len(train_indices):,}, "
            f"validation={len(validation_indices):,}, "
            f"classes={readable_counts}"
        )


# ---------------------------------------------------------------------------
# 6. Lightweight 1D-CNN
# ---------------------------------------------------------------------------

class ECGConvNet(nn.Module):
    """A compact 1D convolutional network for heartbeat classification."""

    def __init__(self, class_count: int = NUMBER_OF_CLASSES):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(64, class_count),
        )

    def forward(self, input_signal: torch.Tensor) -> torch.Tensor:
        input_signal = input_signal.unsqueeze(1)
        extracted_features = self.feature_extractor(input_signal)
        return self.classifier(extracted_features)


def make_data_loader(
    features: np.ndarray,
    labels: np.ndarray,
    shuffle: bool,
) -> DataLoader:
    tensor_features = torch.from_numpy(features.astype(np.float32))
    tensor_labels = torch.from_numpy(labels.astype(np.int64))
    dataset = TensorDataset(tensor_features, tensor_labels)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        drop_last=False,
    )


# ---------------------------------------------------------------------------
# 7. Local training and FedAvg
# ---------------------------------------------------------------------------

def train_local_model(
    model: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    epochs: int = LOCAL_EPOCHS,
) -> None:
    """Train a copy of the global model on one client's local training data."""
    if len(features) == 0:
        return

    model.train()
    data_loader = make_data_loader(features, labels, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for batch_features, batch_labels in data_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            logits = model(batch_features)
            loss = loss_function(logits, batch_labels)
            loss.backward()
            optimizer.step()


def fedavg_aggregate(
    client_state_dicts: List[dict],
    client_sample_counts: List[int],
) -> dict:
    """
    Weighted FedAvg aggregation.

    Each client's contribution is weighted by its number of local training
    examples. Floating-point model parameters are averaged; integer buffers
    (for example BatchNorm counters) are copied from the first client.
    """
    total_samples = sum(client_sample_counts)
    if total_samples == 0:
        raise ValueError("FedAvg cannot aggregate zero local samples.")

    aggregated_state = copy.deepcopy(client_state_dicts[0])

    for parameter_name in aggregated_state:
        first_value = client_state_dicts[0][parameter_name]

        if torch.is_floating_point(first_value):
            weighted_value = torch.zeros_like(first_value)
            for state_dict, sample_count in zip(
                client_state_dicts, client_sample_counts
            ):
                client_weight = sample_count / total_samples
                weighted_value += state_dict[parameter_name] * client_weight
            aggregated_state[parameter_name] = weighted_value
        else:
            aggregated_state[parameter_name] = first_value.clone()

    return aggregated_state


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    features: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Return one probability vector per ECG beat."""
    model.eval()
    data_loader = make_data_loader(
        features,
        np.zeros(len(features), dtype=np.int64),
        shuffle=False,
    )
    probability_batches = []

    for batch_features, _ in data_loader:
        logits = model(batch_features.to(device))
        probability_batches.append(torch.softmax(logits, dim=1).cpu().numpy())

    if not probability_batches:
        return np.empty((0, NUMBER_OF_CLASSES), dtype=np.float32)

    return np.concatenate(probability_batches, axis=0)


def evaluate_model(
    model: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
) -> dict:
    """Calculate classification metrics on a supplied evaluation partition."""
    probabilities = predict_probabilities(model, features, device)
    predictions = probabilities.argmax(axis=1)

    result = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "predictions": predictions,
        "probabilities": probabilities,
    }

    # AUC needs the evaluated data to contain enough class examples.
    try:
        result["roc_auc_macro_ovr"] = float(
            roc_auc_score(
                labels,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=np.arange(NUMBER_OF_CLASSES),
            )
        )
    except ValueError:
        result["roc_auc_macro_ovr"] = None

    try:
        one_hot_labels = np.eye(NUMBER_OF_CLASSES)[labels]
        result["pr_auc_macro"] = float(
            average_precision_score(
                one_hot_labels,
                probabilities,
                average="macro",
            )
        )
    except ValueError:
        result["pr_auc_macro"] = None

    return result


def run_federated_training(
    experiment_name: str,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    client_splits: List[Tuple[np.ndarray, np.ndarray]],
    test_features: np.ndarray,
    test_labels: np.ndarray,
    device: torch.device,
) -> Tuple[nn.Module, List[dict]]:
    """Run multiple communication rounds of simulated FedAvg."""
    global_model = ECGConvNet().to(device)
    round_history: List[dict] = []

    for round_number in range(1, COMMUNICATION_ROUNDS + 1):
        selected_client_count = max(
            1, int(np.ceil(CLIENT_FRACTION * len(client_splits)))
        )
        selected_clients = random.sample(
            range(len(client_splits)), selected_client_count
        )

        local_states = []
        local_sample_counts = []

        for client_id in selected_clients:
            local_train_indices, _ = client_splits[client_id]
            if len(local_train_indices) == 0:
                continue

            local_model = ECGConvNet().to(device)
            local_model.load_state_dict(global_model.state_dict())

            train_local_model(
                local_model,
                train_features[local_train_indices],
                train_labels[local_train_indices],
                device,
            )

            local_states.append(copy.deepcopy(local_model.state_dict()))
            local_sample_counts.append(len(local_train_indices))

        if not local_states:
            raise RuntimeError("No client participated in this communication round.")

        global_model.load_state_dict(
            fedavg_aggregate(local_states, local_sample_counts)
        )

        test_metrics = evaluate_model(
            global_model, test_features, test_labels, device
        )
        round_history.append({
            "round": round_number,
            "accuracy": test_metrics["accuracy"],
            "f1_macro": test_metrics["f1_macro"],
            "f1_weighted": test_metrics["f1_weighted"],
        })

        print(
            f"{experiment_name:10s} | round {round_number:02d}/"
            f"{COMMUNICATION_ROUNDS} | "
            f"accuracy={test_metrics['accuracy']:.4f} | "
            f"macro-F1={test_metrics['f1_macro']:.4f}"
        )

    return global_model, round_history


# ---------------------------------------------------------------------------
# 8. Centralized reference model
# ---------------------------------------------------------------------------

def run_centralized_training(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    device: torch.device,
) -> nn.Module:
    """
    Train the same architecture on pooled training data.

    The total number of centralized epochs is set to rounds × local epochs
    to provide a simple reference. This is not an exactly compute-matched
    comparison because client sampling and communication have different costs.
    """
    centralized_model = ECGConvNet().to(device)
    total_epochs = COMMUNICATION_ROUNDS * LOCAL_EPOCHS

    print(f"\nTraining centralized reference for {total_epochs} epochs...")
    train_local_model(
        centralized_model,
        train_features,
        train_labels,
        device,
        epochs=total_epochs,
    )
    return centralized_model


# ---------------------------------------------------------------------------
# 9. Results, plots and report files
# ---------------------------------------------------------------------------

def save_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    experiment_name: str,
) -> None:
    matrix = confusion_matrix(
        labels,
        predictions,
        labels=np.arange(NUMBER_OF_CLASSES),
    )

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, interpolation="nearest")
    figure.colorbar(image, ax=axis)

    axis.set(
        xticks=np.arange(NUMBER_OF_CLASSES),
        yticks=np.arange(NUMBER_OF_CLASSES),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted class",
        ylabel="True class",
        title=f"Confusion Matrix - {experiment_name}",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")

    threshold = matrix.max() / 2.0 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                format(matrix[row, column], "d"),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(
        RESULT_DIRECTORY / f"{experiment_name.lower()}_confusion_matrix.png",
        dpi=160,
    )
    plt.close(figure)


def save_training_curves(histories: Dict[str, List[dict]]) -> None:
    for metric_name in ("accuracy", "f1_macro"):
        figure, axis = plt.subplots(figsize=(8, 5))

        for experiment_name, history in histories.items():
            axis.plot(
                [entry["round"] for entry in history],
                [entry[metric_name] for entry in history],
                marker="o",
                label=experiment_name,
            )

        axis.set_xlabel("Communication round")
        axis.set_ylabel(metric_name.replace("_", " ").title())
        axis.set_title(f"{metric_name.replace('_', ' ').title()} vs. Round")
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(
            RESULT_DIRECTORY / f"{metric_name}_by_round.png",
            dpi=160,
        )
        plt.close(figure)


def save_final_evaluation(
    experiment_name: str,
    model: nn.Module,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    device: torch.device,
) -> dict:
    metrics = evaluate_model(model, test_features, test_labels, device)

    print(f"\n{experiment_name} final test metrics")
    for metric_name, metric_value in metrics.items():
        if metric_name not in {"predictions", "probabilities"}:
            print(f"  {metric_name:22s}: {metric_value}")

    print("\nPer-class report:")
    print(
        classification_report(
            test_labels,
            metrics["predictions"],
            labels=np.arange(NUMBER_OF_CLASSES),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    save_confusion_matrix(
        test_labels,
        metrics["predictions"],
        experiment_name,
    )

    return {
        key: value
        for key, value in metrics.items()
        if key not in {"predictions", "probabilities"}
    }


def main() -> None:
    set_random_seed()
    RESULT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    device = choose_device()

    print("=" * 72)
    print("PRIVACY-PRESERVING FEDERATED LEARNING FOR ECG ARRHYTHMIA")
    print("=" * 72)
    print(f"Compute device: {device}")

    # Phase A: data preparation and record-wise hold-out.
    all_features, all_labels, all_record_groups = load_mitbih_beats()
    partitions = group_train_validation_test_split(
        all_features, all_labels, all_record_groups
    )

    train_x = partitions["train_x"]
    train_y = partitions["train_y"]
    test_x = partitions["test_x"]
    test_y = partitions["test_y"]

    # The validation partition is kept separate from the final test set.
    # It can be used for model selection in an extended experiment.
    validation_x = partitions["validation_x"]
    validation_y = partitions["validation_y"]
    print(
        f"\nHeld-out validation set: {len(validation_y):,} beats. "
        "It is not used for final test evaluation."
    )

    # Phase B: create simulated client shards.
    iid_indices = make_iid_clients(train_x, train_y, CLIENT_COUNT)
    non_iid_indices = make_non_iid_clients(
        train_y, CLIENT_COUNT, DIRICHLET_ALPHA
    )

    iid_client_splits = split_client_train_validation(iid_indices, train_y)
    non_iid_client_splits = split_client_train_validation(non_iid_indices, train_y)

    print_client_distribution(iid_client_splits, train_y, "IID")
    print_client_distribution(non_iid_client_splits, train_y, "Non-IID")

    # Phase C: federated experiments.
    histories: Dict[str, List[dict]] = {}
    final_results: Dict[str, dict] = {}

    print("\nStarting IID FedAvg experiment...")
    iid_model, histories["Federated IID"] = run_federated_training(
        "IID",
        train_x,
        train_y,
        iid_client_splits,
        test_x,
        test_y,
        device,
    )
    final_results["Federated IID"] = save_final_evaluation(
        "Federated IID", iid_model, test_x, test_y, device
    )

    print("\nStarting Non-IID FedAvg experiment...")
    non_iid_model, histories["Federated Non-IID"] = run_federated_training(
        "Non-IID",
        train_x,
        train_y,
        non_iid_client_splits,
        test_x,
        test_y,
        device,
    )
    final_results["Federated Non-IID"] = save_final_evaluation(
        "Federated Non-IID", non_iid_model, test_x, test_y, device
    )

    # Centralized reference: same architecture, pooled training partition.
    centralized_model = run_centralized_training(train_x, train_y, device)
    final_results["Centralized"] = save_final_evaluation(
        "Centralized", centralized_model, test_x, test_y, device
    )

    # Save final metrics and communication-round histories.
    metrics_table = pd.DataFrame(final_results).T
    metrics_table.to_csv(RESULT_DIRECTORY / "final_metrics.csv", index=True)

    with open(RESULT_DIRECTORY / "round_histories.json", "w", encoding="utf-8") as file:
        json.dump(histories, file, indent=2)

    save_training_curves(histories)

    iid_macro_f1 = final_results["Federated IID"]["f1_macro"]
    non_iid_macro_f1 = final_results["Federated Non-IID"]["f1_macro"]
    macro_f1_gap = iid_macro_f1 - non_iid_macro_f1

    summary = {
        "dataset": "MIT-BIH Arrhythmia Database",
        "model": "Lightweight 1D-CNN",
        "federated_algorithm": "FedAvg",
        "client_count": CLIENT_COUNT,
        "communication_rounds": COMMUNICATION_ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "dirichlet_alpha": DIRICHLET_ALPHA,
        "iid_minus_non_iid_macro_f1_gap": macro_f1_gap,
        "note": (
            "A positive gap means IID macro-F1 is higher than Non-IID "
            "macro-F1 on this held-out test partition."
        ),
        "results": final_results,
    }

    with open(RESULT_DIRECTORY / "experiment_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 72)
    print("EXPERIMENT FINISHED")
    print("=" * 72)
    print(metrics_table.round(4).to_string())
    print(f"\nIID - Non-IID Macro-F1 gap: {macro_f1_gap:.4f}")
    print(f"All output files have been saved in: {RESULT_DIRECTORY.resolve()}")


if __name__ == "__main__":
    main()
