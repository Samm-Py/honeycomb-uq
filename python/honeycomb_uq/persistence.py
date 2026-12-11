"""Saved surrogates and construction checkpoints (UQ_DESIGN.md, "Persistence implementation").

Files are NumPy ``.npz`` archives holding arrays and one JSON metadata string. They
are read with ``allow_pickle=False``, carry a format version and a SHA-256 digest of
every array and of the metadata, and are written atomically (temporary file, then
rename), so a crash never leaves a complete-looking partial file.
"""
from dataclasses import fields
import json
import os
import uuid
import zipfile
from hashlib import sha256
from math import comb
from pathlib import Path
import numpy as np
from .distributions import MARGINALS, Empirical, Independent, MultivariateNormal

FORMAT = "sparrow-srom"     # the file format's tag, kept from the library's first name: older files load
FORMAT_VERSION = 2   # 2 (2026-10-02): adds the cell lookup metric; version-1 files used physical cells
CONVENTION = "normalized D^alpha f / alpha!, graded by total order, multi_indices ordering (v1)"


def _digest(array):
    array = np.ascontiguousarray(array)
    return sha256(f"{array.dtype.str}{array.shape}".encode()+array.tobytes()).hexdigest()


def _plain(value):
    """JSON-ready copy: NumPy scalars and arrays become Python numbers and lists."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if value is None or isinstance(value, str):
        return value
    return repr(value)


def _write(path, kind, arrays, metadata):
    path = Path(path)
    arrays = {name: np.ascontiguousarray(a) for name, a in arrays.items()}
    metadata = {"format": FORMAT, "format_version": FORMAT_VERSION, "kind": kind, **metadata,
                "checksums": {name: _digest(a) for name, a in arrays.items()}}
    text = json.dumps(_plain(metadata))
    payload = {**arrays, "metadata": np.array(text), "metadata_sha256": np.array(sha256(text.encode()).hexdigest())}
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "wb") as handle:
            np.savez(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read(path, kind):
    try:
        handle = open(path, "rb")
    except OSError as error:
        raise ValueError(f"{path} is not a readable Honeycomb UQ file: {error}") from error
    with handle:   # opened here so a failed parse cannot leak the file
        try:
            data = np.load(handle, allow_pickle=False)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
            raise ValueError(f"{path} is not a readable Honeycomb UQ file: {error}") from error
        if not hasattr(data, "files") or "metadata" not in data.files or "metadata_sha256" not in data.files:
            raise ValueError(f"{path} is not a Honeycomb UQ file")
        try:
            text = str(data["metadata"][()])
            if sha256(text.encode()).hexdigest() != str(data["metadata_sha256"][()]):
                raise ValueError("metadata checksum mismatch")
            metadata = json.loads(text)
            arrays = {name: data[name] for name in data.files if name not in ("metadata", "metadata_sha256")}
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
            raise ValueError(f"{path} is corrupted: {error}") from error
    if metadata.get("format") != FORMAT:
        raise ValueError(f"{path} is not a Honeycomb UQ file")
    if metadata.get("format_version", 0) > FORMAT_VERSION:
        raise ValueError(f"{path} uses format version {metadata['format_version']}; this library reads up to "
                         f"{FORMAT_VERSION}. Upgrade honeycomb_uq to load it.")
    if metadata.get("kind") != kind:
        raise ValueError(f"{path} is a {metadata.get('kind')} file, not a {kind}")
    checksums = metadata["checksums"]
    if set(checksums) != set(arrays):
        raise ValueError(f"{path} is corrupted: its arrays do not match its metadata")
    for name, expected in checksums.items():
        if _digest(arrays[name]) != expected:
            raise ValueError(f"{path} is corrupted: checksum mismatch in {name!r}")
    return metadata, arrays


def _pack(rows):
    rows = [np.asarray(r, dtype=np.float64).ravel() for r in rows]
    offsets = np.cumsum([0]+[len(r) for r in rows]).astype(np.int64)
    return (np.concatenate(rows) if rows else np.empty(0)), offsets


def _unpack(flat, offsets):
    return [flat[a:b] for a, b in zip(offsets[:-1], offsets[1:])]


# Input laws.

def _law_record(law, include):
    if law is None or not include:
        return None, {}
    if type(law) is MultivariateNormal:
        return {"type": "MultivariateNormal"}, {"law_mean": law.mean, "law_covariance": law.covariance}
    if type(law) is Empirical:
        return {"type": "Empirical", "points": int(law.size)}, {"law_points": law.points}
    if type(law) is Independent and all(type(m) in MARGINALS for m in law.marginals):
        marginals = [{"type": type(m).__name__, **{f.name: getattr(m, f.name) for f in fields(m)}}
                     for m in law.marginals]
        return {"type": "Independent", "marginals": marginals}, {}
    raise ValueError(f"cannot save the input law {type(law).__name__!r}: only the built-in laws are supported. "
                     "Use include_distribution=False to save the surrogate without its law.")


def _law_from(record, arrays):
    if record is None:
        return None
    if record["type"] == "MultivariateNormal":
        return MultivariateNormal(arrays["law_mean"], arrays["law_covariance"])
    if record["type"] == "Empirical":
        return Empirical(arrays["law_points"])
    families = {cls.__name__: cls for cls in MARGINALS}
    return Independent([families[m["type"]](**{k: v for k, v in m.items() if k != "type"})
                        for m in record["marginals"]])


# Validation reports keep tuples and numeric dictionary keys, which JSON flattens.

def _report_record(report):
    from .validation import ValidationReport
    arrays = {f"validation_{name}": getattr(report, name)
              for name in ("points", "model_values", "predictions", "cell_ids", "order_rmse")}
    record = {f.name: getattr(report, f.name) for f in fields(ValidationReport)
              if f"validation_{f.name}" not in arrays}
    return _plain(record), arrays


def _report_from(record, arrays):
    from .validation import ValidationReport
    pair = lambda v: tuple(float(x) for x in v)
    values = dict(record)
    values["cells"] = None if record["cells"] is None else tuple(record["cells"])
    values["bias_interval"], values["rmse_interval"] = pair(record["bias_interval"]), pair(record["rmse_interval"])
    values["abs_error_quantiles"] = {float(level): (float(v), pair(iv))
                                     for level, (v, iv) in record["abs_error_quantiles"].items()}
    moments = {}
    for key, entry in record["moments"].items():
        if key == "raw":
            moments["raw"] = {int(q): {**e, "interval": pair(e["interval"])} for q, e in entry.items()}
        else:
            moments[key] = {**entry, "interval": pair(entry["interval"])}
    values["moments"] = moments
    if record["tolerance"] is not None:
        values["tolerance"] = {**record["tolerance"], "fraction_interval": pair(record["tolerance"]["fraction_interval"])}
    diagnostics = dict(record["diagnostics"])
    diagnostics["failed_cells"] = {int(k): v for k, v in diagnostics.get("failed_cells", {}).items()}
    values["diagnostics"] = diagnostics
    for name in ("points", "model_values", "predictions", "cell_ids", "order_rmse"):
        array = arrays[f"validation_{name}"].copy()
        array.setflags(write=False)
        values[name] = array
    return ValidationReport(**values)


# Surrogates.

def save_surrogate(surrogate, path, include_distribution=True):
    from . import __version__
    n, d = surrogate.input_srom.support.shape
    if getattr(surrogate, "cap", None) is not None and not include_distribution:
        raise ValueError("this surrogate clamps beyond its cap, which needs its input law; save it with the law")
    law, law_arrays = _law_record(surrogate.distribution, include_distribution)
    coefficients, coefficient_offsets = _pack(surrogate.coefficient_rows)
    arrays = {"support": surrogate.input_srom.support, "probabilities": surrogate.input_srom.probabilities,
              "orders": np.asarray(surrogate.orders, dtype=np.int64),
              "ranks": np.asarray(surrogate.ranks, dtype=np.int64),
              "coefficients": coefficients, "coefficient_offsets": coefficient_offsets, **law_arrays}
    directional = surrogate.directions is not None
    if directional:
        arrays["bases"], arrays["basis_offsets"] = _pack(surrogate.directions)
        arrays["coordinate_maps"], arrays["map_offsets"] = _pack(surrogate.coordinate_maps)
    if surrogate._lookup_weights is not None:
        arrays["lookup_weights"] = np.asarray(surrogate._lookup_weights, dtype=np.float64)
    selection = getattr(surrogate, "order_selection", None)
    validation, validation_arrays = (None, {}) if surrogate.validation is None else _report_record(surrogate.validation)
    arrays.update(validation_arrays)
    metadata = {
        "library_version": __version__, "convention": CONVENTION, "dimension": d, "n_cells": n,
        "directional": directional, "order": surrogate.order, "construction_id": surrogate.construction_id,
        "construction_diagnostics": surrogate.construction_diagnostics,
        "input_srom_diagnostics": surrogate.input_srom.diagnostics, "distribution": law,
        "distribution_included": bool(include_distribution and surrogate.distribution is not None),
        "order_selection": None if selection is None else {f.name: getattr(selection, f.name)
                                                           for f in fields(selection)},
        "validation": validation,
        "max_coefficients_per_cell": int(max(surrogate.coefficient_counts)),
        "lookup_metric": surrogate.lookup_metric,
    }
    _write(path, "surrogate", arrays, metadata)


def load_surrogate(cls, path):
    from .optimizer import InputSROM
    from .orders import OrderSelection
    from .surrogate import _layout
    metadata, arrays = _read(path, "surrogate")
    if metadata.get("convention") != CONVENTION:
        raise ValueError(f"{path} uses an unknown coefficient convention: {metadata.get('convention')!r}")
    input_srom = InputSROM(arrays["support"], arrays["probabilities"], metadata["input_srom_diagnostics"])
    law = _law_from(metadata["distribution"], arrays)
    rows = _unpack(arrays["coefficients"], arrays["coefficient_offsets"])
    ranks = arrays["ranks"]
    d = metadata["dimension"]
    bases = None
    if metadata["directional"]:
        bases = [b.reshape(d, int(r)) for b, r in zip(_unpack(arrays["bases"], arrays["basis_offsets"]), ranks)]
    order = metadata["order"]
    limit = max(1000000, metadata["max_coefficients_per_cell"])
    # The bases passed their conditioning limit when built; do not re-impose the default here.
    weights = arrays.get("lookup_weights")   # absent in version-1 files: physical cells
    if weights is not None:
        weights = weights.copy()
        weights.setflags(write=False)
    layout = _layout(input_srom, order, bases, limit, max(256*1024**2, 8*len(arrays["coefficients"])), law,
                     float(np.finfo(float).max), weights)
    if bases is not None:
        # Recomputed pseudo-inverses may differ from the saved ones in the last bits on another
        # machine; check they agree to rounding, then use the saved maps so predictions match exactly.
        saved = [m.reshape(int(r), d) for m, r in zip(_unpack(arrays["coordinate_maps"], arrays["map_offsets"]), ranks)]
        for k, (old, new) in enumerate(zip(saved, layout[3])):
            if not np.allclose(old, new, rtol=1e-8, atol=1e-12*max(1., float(np.max(np.abs(old))))):
                raise ValueError(f"{path}: cell {k} coordinate map disagrees with its basis")
        for m in saved:
            m.setflags(write=False)
        layout = (*layout[:3], tuple(saved), *layout[4:])
    metric = metadata.get("lookup_metric") or {"kind": "physical"}
    result = cls._finalize(input_srom, rows, order, law, layout, limit, weights=weights, metric=metric)
    result._attach_selection(None)
    result.construction_id = metadata["construction_id"]
    result.construction_diagnostics = metadata["construction_diagnostics"]
    selection = metadata["order_selection"]
    if selection is not None:
        result.order_selection = OrderSelection(**{**selection, "orders": tuple(selection["orders"]),
                                                   "statuses": tuple(selection["statuses"]),
                                                   "rounds": tuple(selection["rounds"])})
    if metadata["validation"] is not None:
        result.validation = _report_from(metadata["validation"], arrays)
    return result


# Construction checkpoints.

class Checkpoint:
    """Completed jets of one construction, saved after every chunk of anchors.

    Opening an existing file checks that it belongs to the same construction setup
    (provider, anchors, ranks, bases, coefficient convention) and raises, naming the
    difference, if it does not.
    """

    def __init__(self, path, provider, support, ranks, bases, every):
        self.path, self.every = Path(path), int(every)
        if self.every < 1:
            raise ValueError("checkpoint_every must be a positive integer")
        self.provider = provider
        self.support = np.ascontiguousarray(support, dtype=np.float64)
        self.ranks = np.asarray(ranks, dtype=np.int64)
        self.bases = None if bases is None else [np.ascontiguousarray(b, dtype=np.float64) for b in bases]
        n = len(self.support)
        self.stored_orders = np.full(n, -1, dtype=np.int64)
        self.rows = [np.empty(0)]*n
        self.reused, self.writes = [], 0
        if self.path.exists():
            self._resume()

    def _resume(self):
        metadata, arrays = _read(self.path, "checkpoint")
        differences = []
        if metadata["convention"] != CONVENTION:
            differences.append("coefficient convention")
        if metadata["provider"] != self.provider:
            differences.append(f"provider ({metadata['provider']!r} saved, {self.provider!r} now)")
        if arrays["support"].shape != self.support.shape:
            differences.append(f"anchor count or dimension ({arrays['support'].shape} saved, {self.support.shape} now)")
        else:
            moved = np.flatnonzero(np.any(arrays["support"] != self.support, axis=1))
            if len(moved):
                differences.append(f"anchor locations (first differing anchor {int(moved[0])})")
            changed = np.flatnonzero(arrays["ranks"] != self.ranks)
            if len(changed):
                differences.append(f"ranks (first differing anchor {int(changed[0])})")
            if metadata["directional"] != (self.bases is not None):
                differences.append("full versus directional derivatives")
            elif self.bases is not None and not len(changed):
                saved = _unpack(arrays["bases"], arrays["basis_offsets"])
                for k, (old, new) in enumerate(zip(saved, self.bases)):
                    if not np.array_equal(old, new.ravel()):
                        differences.append(f"direction bases (first differing anchor {k})")
                        break
        if differences:
            raise ValueError(f"checkpoint {self.path} belongs to a different construction: "
                             + "; ".join(differences) + ". Use another checkpoint path or remove this file.")
        self.stored_orders = arrays["stored_orders"].copy()
        self.rows = [r.copy() for r in _unpack(arrays["coefficients"], arrays["coefficient_offsets"])]

    def row(self, k, order):
        """The saved jet of anchor k truncated to ``order``, or None if none of that order is saved."""
        if self.stored_orders[k] < order:
            return None
        self.reused.append(int(k))
        return self.rows[k][:comb(int(self.ranks[k])+order, order)].copy()

    def chunks(self, ids):
        return [ids[i:i+self.every] for i in range(0, len(ids), self.every)]

    def record(self, ids, rows, order):
        for k, row in zip(ids, rows):
            if order >= self.stored_orders[k]:
                self.stored_orders[k], self.rows[k] = order, np.array(row, dtype=np.float64)
        arrays = {"support": self.support, "ranks": self.ranks, "stored_orders": self.stored_orders}
        arrays["coefficients"], arrays["coefficient_offsets"] = _pack(self.rows)
        if self.bases is not None:
            arrays["bases"], arrays["basis_offsets"] = _pack(self.bases)
        _write(self.path, "checkpoint", arrays, {"convention": CONVENTION, "provider": self.provider,
                                                 "directional": self.bases is not None})
        self.writes += 1

    def diagnostics(self):
        return {"path": str(self.path), "reused_anchors": sorted(set(self.reused)), "writes": self.writes,
                "anchors_per_write": self.every}
