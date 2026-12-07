"""Canonical, data-value-only receipts for solver dispatch arguments.

This module is intentionally not wired into a worker. It supports deterministic
engineering checks and placeholder-only tests; it never opens project data,
invokes a solver, or writes receipts to disk.
"""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np


RECEIPT_KIND = "solver_dispatch_argument_receipt_v1"


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _digest_json(value: Any) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _normalise(value: Any, active: set[int] | None = None) -> dict[str, Any]:
    """Return a deterministic JSON node, rejecting values with unstable reprs."""
    if value is None:
        return {"type": "none"}
    if isinstance(value, np.ndarray):
        if type(value) is not np.ndarray:
            raise TypeError("NumPy ndarray subclasses require an explicit plain-array adapter")
        dtype = value.dtype
        if dtype.hasobject or dtype.fields is not None or dtype.kind == "V" or dtype.metadata:
            raise TypeError("Object, structured, void, or metadata-bearing arrays are unsupported")
        raw = value.tobytes(order="C")
        flags = value.flags
        return {
            "type": "ndarray",
            "dtype": dtype.str,
            "shape": [int(dim) for dim in value.shape],
            "strides": [int(stride) for stride in value.strides],
            "c_contiguous": bool(flags.c_contiguous),
            "f_contiguous": bool(flags.f_contiguous),
            "aligned": bool(flags.aligned),
            "writeable": bool(flags.writeable),
            "owns_data": bool(flags.owndata),
            "nbytes": int(value.nbytes),
            "content_sha256": _digest_bytes(raw),
        }

    # NumPy scalar checks precede Python's numeric checks because, for example,
    # np.float64 is also an instance of Python float on supported runtimes.
    if isinstance(value, np.generic):
        dtype = value.dtype
        if dtype.hasobject or dtype.fields is not None or dtype.kind == "V" or dtype.metadata:
            raise TypeError("Object, structured, void, or metadata-bearing NumPy scalars are unsupported")
        raw = np.asarray(value).tobytes(order="C")
        return {
            "type": "numpy_scalar",
            "dtype": dtype.str,
            "content_sha256": _digest_bytes(raw),
        }

    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": str(value)}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite Python floats are not canonical receipt values")
        return {"type": "float", "hex": value.hex()}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, bytes):
        return {"type": "bytes", "length": len(value), "sha256": _digest_bytes(value)}

    if isinstance(value, complex):
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise ValueError("Non-finite Python complex numbers are not canonical receipt values")
        return {"type": "complex", "real_hex": value.real.hex(), "imag_hex": value.imag.hex()}

    if active is None:
        active = set()

    if is_dataclass(value) and not isinstance(value, type):
        params = getattr(type(value), "__dataclass_params__", None)
        if params is None or not params.frozen:
            raise TypeError("Only frozen dataclass instances are supported in solver receipts")
        object_id = id(value)
        if object_id in active:
            raise ValueError("Cyclic dataclasses are not canonical receipt values")
        active.add(object_id)
        try:
            return {
                "type": "dataclass",
                "class": f"{type(value).__module__}.{type(value).__qualname__}",
                "fields": [[item.name, _normalise(getattr(value, item.name), active)]
                           for item in sorted(fields(value), key=lambda row: row.name)],
            }
        finally:
            active.remove(object_id)

    if isinstance(value, Mapping):
        object_id = id(value)
        if object_id in active:
            raise ValueError("Cyclic mappings are not canonical receipt values")
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Mapping keys must be strings for canonical receipts")
        active.add(object_id)
        try:
            return {
                "type": "mapping",
                "items": [[key, _normalise(value[key], active)] for key in sorted(value)],
            }
        finally:
            active.remove(object_id)

    if isinstance(value, (list, tuple)):
        object_id = id(value)
        if object_id in active:
            raise ValueError("Cyclic sequences are not canonical receipt values")
        active.add(object_id)
        try:
            return {
                "type": "tuple" if isinstance(value, tuple) else "list",
                "items": [_normalise(item, active) for item in value],
            }
        finally:
            active.remove(object_id)

    raise TypeError(f"Unsupported receipt value type: {type(value).__module__}.{type(value).__qualname__}")


def _array_inventory(node: dict[str, Any], path: list[str | int] | None = None) -> list[dict[str, Any]]:
    """Expose nested array metadata without exposing array values."""
    if path is None:
        path = []
    if node["type"] == "ndarray":
        return [{"path": path, **{key: node[key] for key in (
            "dtype", "shape", "strides", "writeable", "nbytes", "content_sha256")}}]
    found: list[dict[str, Any]] = []
    if node["type"] in ("mapping", "dataclass"):
        items = node["items"] if node["type"] == "mapping" else node["fields"]
        for key, value in items:
            found.extend(_array_inventory(value, [*path, key]))
    elif node["type"] in ("list", "tuple"):
        for index, value in enumerate(node["items"]):
            found.extend(_array_inventory(value, [*path, index]))
    return found


def canonical_fingerprint(value: Any) -> dict[str, Any]:
    """Fingerprint a value and expose useful root-level shape/type metadata."""
    node = _normalise(value)
    fingerprint: dict[str, Any] = {"type": node["type"], "sha256": _digest_json(node)}
    if node["type"] == "ndarray":
        for key in (
            "dtype", "shape", "strides", "c_contiguous", "f_contiguous",
            "aligned", "writeable", "owns_data", "nbytes", "content_sha256",
        ):
            fingerprint[key] = node[key]
    elif node["type"] in ("mapping", "list", "tuple"):
        fingerprint["item_count"] = len(node["items"])
        if node["type"] == "mapping":
            fingerprint["keys"] = [item[0] for item in node["items"]]
    elif node["type"] == "bytes":
        fingerprint["length"] = node["length"]
    arrays = _array_inventory(node)
    if arrays:
        fingerprint["arrays"] = arrays
    return fingerprint


def _fingerprint_named_values(values: Mapping[str, Any], *, field: str) -> dict[str, dict[str, Any]]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{field} must be a mapping")
    if any(not isinstance(key, str) for key in values):
        raise TypeError(f"{field} keys must be strings")
    return {key: canonical_fingerprint(values[key]) for key in sorted(values)}


def _deadline_at_binding(
    positional_args: tuple[Any, ...],
    keyword_args: Mapping[str, Any],
    deadline_binding: Mapping[str, Any],
) -> Any:
    if not isinstance(deadline_binding, Mapping):
        raise TypeError("deadline_binding must be a mapping")
    kind = deadline_binding.get("kind")
    if kind == "keyword" and set(deadline_binding) == {"kind", "key"}:
        key = deadline_binding["key"]
        if not isinstance(key, str) or key not in keyword_args:
            raise ValueError("Deadline keyword binding does not exist in call arguments")
        return keyword_args[key]
    if kind == "positional" and set(deadline_binding) == {"kind", "index"}:
        index = deadline_binding["index"]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(positional_args):
            raise ValueError("Deadline positional binding index is invalid")
        return positional_args[index]
    raise ValueError("deadline_binding must identify one keyword or positional argument")


def build_dispatch_receipt(
    *,
    solver: str,
    positional_args: tuple[Any, ...],
    keyword_args: Mapping[str, Any],
    deadline: int | float | np.integer | np.floating,
    deadline_binding: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a receipt for exact call arguments plus named upstream context.

    ``deadline_binding`` must point to the deadline value in the represented
    call, preventing a separately recorded but different timeout from passing.
    Context is for relevant upstream values not present in the direct call,
    such as tracking/camera state when a solver API does not accept them.
    """
    if not isinstance(solver, str) or not solver.strip():
        raise ValueError("solver must be a non-empty string")
    if not isinstance(positional_args, tuple):
        raise TypeError("positional_args must be a tuple matching the call site")
    if not isinstance(keyword_args, Mapping):
        raise TypeError("keyword_args must be a mapping")
    if any(not isinstance(key, str) for key in keyword_args):
        raise TypeError("keyword argument names must be strings")
    if context is None:
        context = {}
    if not isinstance(context, Mapping):
        raise TypeError("context must be a mapping")

    actual_deadline = _deadline_at_binding(positional_args, keyword_args, deadline_binding)
    recorded_deadline_fp = canonical_fingerprint(deadline)
    actual_deadline_fp = canonical_fingerprint(actual_deadline)
    if recorded_deadline_fp["sha256"] != actual_deadline_fp["sha256"]:
        raise ValueError("Recorded deadline differs from the value bound at the call site")
    # Monotonic deadlines are expected to be finite real values. Preserve the
    # original typed fingerprint as well as a readable exact float encoding.
    if isinstance(deadline, (bool, np.bool_, complex, np.complexfloating)) or not isinstance(
        deadline, (int, float, np.integer, np.floating)
    ):
        raise TypeError("deadline must be a finite real numeric value")
    try:
        deadline_number = float(deadline)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("deadline cannot be represented as a finite Python float") from exc
    if not math.isfinite(deadline_number):
        raise ValueError("deadline must be finite")

    receipt: dict[str, Any] = {
        "kind": RECEIPT_KIND,
        "solver": solver,
        "positional_args": [canonical_fingerprint(value) for value in positional_args],
        "keyword_args": _fingerprint_named_values(keyword_args, field="keyword_args"),
        "context": _fingerprint_named_values(context, field="context"),
        "deadline_binding": dict(deadline_binding),
        "deadline": {
            "value_type": f"{type(deadline).__module__}.{type(deadline).__qualname__}",
            "float_hex": deadline_number.hex(),
            "sha256": recorded_deadline_fp["sha256"],
        },
    }
    receipt["argument_set_sha256"] = _digest_json(receipt)
    return receipt


def require_unchanged_dispatch_state(before: Mapping[str, Any], after: Mapping[str, Any]) -> None:
    """Raise if two dispatch snapshots do not bind the same values and state."""
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        raise TypeError("before and after must be dispatch receipts")
    if before.get("kind") != RECEIPT_KIND or after.get("kind") != RECEIPT_KIND:
        raise ValueError("Unexpected dispatch receipt kind")
    if before.get("argument_set_sha256") != after.get("argument_set_sha256"):
        raise ValueError("Solver dispatch arguments or tracked object state changed")
