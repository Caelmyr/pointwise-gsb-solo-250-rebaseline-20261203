"""Typed image results and lossless, hash-bound local result packs."""

from dataclasses import dataclass
from enum import IntFlag
from io import BytesIO
from zipfile import BadZipFile, ZipFile
import math

import numpy as np
from numpy.lib import format as npformat

from .native import InputError, compact_json, digest, key_value, read_json, zip_bytes

FORMAT = "emitterledger-analysis/1"
SOURCE_COUNT_VERSION = "emitterledger-optics/source-count-1.1"
LIMIT_RAW = 40 * 1024**2
LIMIT_LAYERS = 24


class Reason(IntFlag):
    MISSING_FRAME = 1
    MISSING_DARK = 2
    MISSING_OPEN = 4
    LOW_OPEN_SIGNAL = 8
    CODE_AT_FLOOR = 16
    CODE_AT_CEILING = 32
    OUTSIDE_LINEAR = 64
    CONTACT_UNWITNESSED = 128
    PARTNER_MISSING = 256
    OUTSIDE_REGION = 512
    INCOMPLETE_REPEAT = 1024
    PHYSICAL_RANGE = 2048
    CONTACT_OBSTRUCTED = 4096
    CALIBRATION_LIMIT = 8192
    UNRESOLVED_GEOMETRY = 16384
    INCONSISTENT_CONTACT = 32768


REASON_LABEL = {
    Reason.MISSING_FRAME: "Original masked",
    Reason.MISSING_DARK: "No covered reference",
    Reason.MISSING_OPEN: "Detector reference unavailable",
    Reason.LOW_OPEN_SIGNAL: "Spot signal or reference range too small",
    Reason.CODE_AT_FLOOR: "At detector floor",
    Reason.CODE_AT_CEILING: "At detector ceiling",
    Reason.OUTSIDE_LINEAR: "Outside linear calibration",
    Reason.CONTACT_UNWITNESSED: "This node has no calibrated measurement",
    Reason.PARTNER_MISSING: "Required comparison frame absent at this pixel",
    Reason.OUTSIDE_REGION: "Outside the chosen image region",
    Reason.INCOMPLETE_REPEAT: "Repeat is incomplete here",
    Reason.PHYSICAL_RANGE: "Outside permitted physical range",
    Reason.CONTACT_OBSTRUCTED: "Spot leaves its supported detector area",
    Reason.CALIBRATION_LIMIT: "Scale outside supported reference values",
    Reason.UNRESOLVED_GEOMETRY: "Originals do not resolve the measured geometry",
    Reason.INCONSISTENT_CONTACT: "Incompatible optical support",
}


def mark(flags, condition, reason):
    np.bitwise_or(flags, int(reason), out=flags, where=condition)


def explain(flags):
    return [label for key, label in REASON_LABEL.items() if int(key) & flags]


def finite_stats(values):
    if len(values) == 0:
        return {"minimum": None, "maximum": None, "mean": None, "median": None, "p95": None,
                "rms": None}
    return {"minimum": float(values.min()), "maximum": float(values.max()),
            "mean": float(values.mean()), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95)),
            "rms": float(np.sqrt(np.mean(np.square(values))))}


def _normal(data, flags):
    array = np.asarray(data, dtype=np.float64).copy()
    flags = np.asarray(flags, dtype=np.uint16).copy()
    if array.ndim != 2 or array.shape != flags.shape:
        raise ValueError("Every image result needs one same-grid validity raster.")
    if array.size == 0 or array.size > 580_000:
        raise ValueError("Result layer has an unsupported number of cells.")
    if not np.all(np.isfinite(array[flags == 0])):
        raise ValueError("A supported pixel must be finite.")
    array[flags != 0] = np.nan
    array.flags.writeable = False
    flags.flags.writeable = False
    return array, flags


PALETTES = frozenset({"diverging", "sequential", "phase", "magnitude", "gray", "zones"})


@dataclass(frozen=True)
class Layer:
    identity: str
    title: str
    unit: str
    palette: str
    values: np.ndarray
    flags: np.ndarray
    display_min: float
    display_max: float

    @classmethod
    def build(cls, identity, title, unit, palette, values, flags, bounds):
        key_value(identity, "Layer ID")
        if palette not in PALETTES:
            raise ValueError("Unknown layer palette.")
        values, flags = _normal(values, flags)
        lo, hi = [float(item) for item in bounds]
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError("Display interval must be finite and increasing.")
        return cls(identity, title, unit, palette, values, flags, lo, hi)

    @property
    def valid(self):
        return self.flags == 0

    def description(self):
        return {"id": self.identity, "title": self.title, "unit": self.unit, "palette": self.palette,
                "display_min": self.display_min, "display_max": self.display_max}

    def payload(self):
        supported = self.valid
        counts = {str(int(flag)): int(np.count_nonzero(self.flags & int(flag)))
                  for flag in REASON_LABEL if np.any(self.flags & int(flag))}
        return self.description() | {"width": self.values.shape[1], "height": self.values.shape[0],
            "pixels_supported": int(supported.sum()), "pixels_unavailable": int((~supported).sum()),
            "gap_counts_by_reason": counts, "statistics": finite_stats(self.values[supported])}

    def point(self, column, row):
        flags = int(self.flags[row, column])
        return {"value": float(self.values[row, column]) if flags == 0 else None,
                "unit": self.unit, "flags": flags, "reasons": explain(flags)}


def npy_bytes(array):
    target = BytesIO()
    np.save(target, array, allow_pickle=False)
    return target.getvalue()


def _array_read(data, member_type, shape):
    source = BytesIO(data)
    # Validate the declared shape and representation before NumPy can allocate.
    # The workbench writes simple v1 arrays with no opaque objects or fields.
    if npformat.read_magic(source) != (1,0):
        raise InputError("The preserved numerical layer uses an unsupported encoding.")
    actual_shape, fortran, dtype = npformat.read_array_header_1_0(source,max_header_size=2048)
    if actual_shape != shape or dtype != member_type or fortran:
        raise InputError("Frozen result arrays disagree with their declared image grid.")
    actual_bytes = len(data)-source.tell()
    if actual_bytes != math.prod(shape)*dtype.itemsize:
        raise InputError("The preserved numerical layer length conflicts with its values.")
    return np.frombuffer(data,dtype=dtype,offset=source.tell()).reshape(shape)


@dataclass(frozen=True)
class Analysis:
    operation: str
    version: str
    input_hashes: tuple[str, ...]
    options: dict
    summary: dict
    layers: tuple[Layer, ...]

    def layer(self, name):
        for layer in self.layers:
            if layer.identity == name:
                return layer
        raise InputError(f"This analysis has no image layer named {name}.")

    def base_manifest(self):
        return {"format": FORMAT, "operation": self.operation, "algorithm_version": self.version,
                "input_sha256": list(self.input_hashes), "options": self.options, "summary": self.summary}

    def browser(self):
        return self.base_manifest() | {"layers": [layer.payload() for layer in self.layers]}

    def pack(self):
        members = {}
        manifest = self.base_manifest()
        description = []
        for layer in self.layers:
            prefix = f"arrays/{layer.identity}"
            values_path = f"{prefix}-values.npy"
            flags_path = f"{prefix}-flags.npy"
            members[values_path] = npy_bytes(layer.values)
            members[flags_path] = npy_bytes(layer.flags)
            description.append(layer.description() | {
                "shape": list(layer.values.shape), "values_path": values_path, "flags_path": flags_path,
                "values_sha256": digest(members[values_path]), "flags_sha256": digest(members[flags_path])})
        manifest["layers"] = description
        members["analysis.json"] = compact_json(manifest)
        return zip_bytes(members)


def _unpack_layers(archive, manifest):
    rows = manifest.get("layers")
    if not isinstance(rows, list) or len(rows) > LIMIT_LAYERS:
        raise InputError("The frozen result has an invalid layer inventory.")
    members = {"analysis.json"}
    layers = []
    identities = set()
    for metadata in rows:
        identity = key_value(metadata["id"], "Frozen layer ID")
        if identity in identities:
            raise InputError("The frozen result repeats a layer.")
        identities.add(identity)
        values_path = f"arrays/{identity}-values.npy"
        flags_path = f"arrays/{identity}-flags.npy"
        if metadata["values_path"] != values_path or metadata["flags_path"] != flags_path:
            raise InputError("Frozen result has an unexpected array path.")
        members.update({values_path, flags_path})
        shape = tuple(metadata["shape"])
        if len(shape) != 2 or any(type(n) is not int or not 1 <= n <= 768 for n in shape):
            raise InputError("The frozen result requested an invalid image grid.")
        if math.prod(shape) > 580_000:
            raise InputError("The frozen result requested a grid beyond the size limit.")
        value_bytes = archive.read(values_path)
        flag_bytes = archive.read(flags_path)
        if digest(value_bytes) != metadata["values_sha256"] or digest(flag_bytes) != metadata["flags_sha256"]:
            raise InputError("A preserved result array and its recorded digest disagree.")
        values = _array_read(value_bytes, np.dtype("float64"), shape)
        flags = _array_read(flag_bytes, np.dtype("uint16"), shape)
        layers.append(Layer.build(identity, metadata["title"], metadata["unit"], metadata["palette"],
                                  values, flags, [metadata["display_min"], metadata["display_max"]]))
    if members != set(archive.namelist()) or len(members) != len(archive.namelist()):
        raise InputError("The frozen result has inconsistent members.")
    return tuple(layers)


def unpack_analysis(content):
    try:
        with ZipFile(BytesIO(content)) as archive:
            if sum(member.file_size for member in archive.infolist()) > LIMIT_RAW:
                raise InputError("The frozen result exceeds its size limit.")
            manifest = read_json(archive.read("analysis.json"))
            if manifest.get("format") != FORMAT:
                raise InputError("The frozen result format is not recognized.")
            layers = _unpack_layers(archive, manifest)
            return Analysis(manifest["operation"], manifest["algorithm_version"],
                            tuple(manifest["input_sha256"]), manifest["options"], manifest["summary"], layers)
    except InputError:
        raise
    except (KeyError, TypeError, ValueError, OSError, BadZipFile) as exc:
        raise InputError("The preserved analysis pack is invalid.") from exc
