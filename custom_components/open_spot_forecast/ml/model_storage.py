"""Save and load the trained price models (``.storage/…_model.npz``).

Training takes minutes on a small device, so the fitted models outlive a
restart and serve every run between two scheduled trainings. One ``.npz``
file per region holds, as plain numeric arrays (no pickle: loading never
executes code):

* the price model, the near-term model and the cross-border stage-1 models
  (``NumpyGradientBoosting``: hyperparameters, base prediction and the trees'
  node arrays),
* the gas price band edges,
* a JSON header with the format version, the semantics version
  (``MODEL_SEMANTICS_VERSION``), the integration version, the feature names,
  the model options (``TrainingInfoMixin.model_options``), the training time
  and the training sample count.

A file whose header does not match the running code or options is unusable:
the caller trains a new model. The file is written to a temporary name and
renamed, so a crash never leaves a half-written model; a failed write removes
the temporary file.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from .gbm import HistogramTree, NumpyGradientBoosting

_LOGGER = logging.getLogger(__name__)

# Bump when the layout changes: older files are then retrained, not loaded
MODEL_FILE_VERSION = 1

# What the saved trees mean. Bump in every change that alters the model's
# inputs, target or training without renaming a feature or changing the
# layout: how a feature is built (gas band coding, the near-term lag input,
# NaN handling), which rows are trained on, the target. Files with another
# value are retrained, not loaded. The integration version in the header
# does the same for a release; this constant also covers installs from
# main, whose manifest version only changes in a release
# (docs/retrain_schedule.md).
MODEL_SEMANTICS_VERSION = 1

_TREE_FIELDS = ("feature", "threshold", "default_left", "left", "right", "value")


def model_to_arrays(prefix: str, model: NumpyGradientBoosting) -> dict[str, Any]:
    """Return the arrays of a fitted (or empty) model, keys starting ``prefix``."""
    trees = model.trees
    arrays: dict[str, Any] = {
        f"{prefix}.sizes": np.array([len(t.feature) for t in trees], dtype=np.int64),
        f"{prefix}.depths": np.array([t.depth for t in trees], dtype=np.int64),
    }
    for name in _TREE_FIELDS:
        parts = [getattr(tree, name) for tree in trees]
        arrays[f"{prefix}.{name}"] = (
            np.concatenate(parts) if parts else np.empty(0, dtype=float)
        )
    return arrays


def model_header(model: NumpyGradientBoosting) -> dict[str, Any]:
    """Return the JSON-ready scalars of a model."""
    return {
        "params": model.get_params(),
        "initial_prediction": model.initial_prediction,
        "n_features": model.n_features,
    }


def model_from_arrays(
    prefix: str, header: dict[str, Any], arrays: Any
) -> NumpyGradientBoosting:
    """Rebuild a model from ``model_to_arrays`` / ``model_header``.

    Raises:
        KeyError, ValueError, TypeError: The data is inconsistent.
    """
    model = NumpyGradientBoosting(**header["params"])
    model.initial_prediction = header["initial_prediction"]
    model.n_features = header["n_features"]
    sizes = arrays[f"{prefix}.sizes"]
    depths = arrays[f"{prefix}.depths"]
    columns = {name: arrays[f"{prefix}.{name}"] for name in _TREE_FIELDS}
    if len(sizes) != len(depths) or any(
        len(column) != int(sizes.sum()) for column in columns.values()
    ):
        raise ValueError(f"inconsistent arrays for {prefix}")
    start = 0
    for size, depth in zip(sizes.tolist(), depths.tolist(), strict=True):
        end = start + size
        model.trees.append(
            HistogramTree(
                feature=columns["feature"][start:end].tolist(),
                threshold=columns["threshold"][start:end].tolist(),
                default_left=columns["default_left"][start:end].tolist(),
                left=columns["left"][start:end].tolist(),
                right=columns["right"][start:end].tolist(),
                value=columns["value"][start:end].tolist(),
                depth=depth,
            )
        )
        start = end
    return model


def save_model_file(
    path: Path,
    header: dict[str, Any],
    models: dict[str, NumpyGradientBoosting | None],
    gas_edges: np.ndarray,
) -> None:
    """Write the models atomically (blocking).

    Args:
        path: The ``.npz`` file.
        header: JSON-ready facts (feature names, model options, trained_at, …);
            the format and semantics versions and the models' scalars are added.
        models: Named models; ``None`` (an unfitted stage-1 fold) is kept as such.
        gas_edges: The gas price band edges of the training.
    """
    arrays: dict[str, Any] = {"gas_edges": np.asarray(gas_edges, dtype=float)}
    entries: dict[str, Any] = {}
    for index, (name, model) in enumerate(models.items()):
        if model is None:
            entries[name] = None
            continue
        prefix = f"m{index}"
        entries[name] = {"prefix": prefix, **model_header(model)}
        arrays.update(model_to_arrays(prefix, model))
    full = {
        **header,
        "version": MODEL_FILE_VERSION,
        "semantics_version": MODEL_SEMANTICS_VERSION,
        "models": entries,
    }
    arrays["header"] = np.array(json.dumps(full))
    temporary = path.with_name(path.name + ".tmp")
    try:
        with open(temporary, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(temporary, path)
    finally:
        # Gone after the rename; left behind only by a failed write
        temporary.unlink(missing_ok=True)


def load_model_file(
    path: Path,
) -> tuple[dict[str, Any], dict[str, NumpyGradientBoosting | None], np.ndarray] | None:
    """Read a model file (blocking).

    Returns:
        ``(header, models, gas_edges)``, or None when the file is missing,
        corrupt or of another format or semantics version (logged).
    """
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as arrays:
            header = json.loads(str(arrays["header"]))
            if (
                header.get("version") != MODEL_FILE_VERSION
                or header.get("semantics_version") != MODEL_SEMANTICS_VERSION
            ):
                _LOGGER.info(
                    "Saved model has format %s and semantics %s, not used",
                    header.get("version"),
                    header.get("semantics_version"),
                )
                return None
            models: dict[str, NumpyGradientBoosting | None] = {
                name: None
                if entry is None
                else model_from_arrays(entry["prefix"], entry, arrays)
                for name, entry in header["models"].items()
            }
            gas_edges = np.array(arrays["gas_edges"], dtype=float)
    except Exception as err:
        _LOGGER.warning("Saved model %s is unreadable, retraining: %s", path, err)
        return None
    return header, models, gas_edges
