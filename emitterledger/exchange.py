"""Transfer exact captures, frozen maps and reproducible calculation receipts."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from .display import paint, png_image
from .layers import unpack_analysis
from .native import InputError, compact_json, digest, is_tiff, parse_capture, read_json, zip_bytes
from .operations import measure
from .reporting import domain_csv, replay_check

EXCHANGE = "emitterledger-evidence/1"
MAX_EXCHANGE = 64 * 1024**2
MAX_OPENED = 80 * 1024**2


def _file_inventory(members):
    return {name:{"sha256":digest(raw),"bytes":len(raw)} for name,raw in members.items()}


def _source_paths(originals):
    return [f"sources/capture-{i+1}.{'tiff' if is_tiff(raw) else 'zip'}"
            for i,raw in enumerate(originals)]


def package(metadata, result, result_bytes, originals):
    if metadata["status"] != "saved":
        raise InputError("Save the measurement before exchanging it with the exact source captures.")
    sources = _source_paths(originals)
    members = dict(zip(sources,originals))
    members["result/analysis.zip"] = result_bytes
    members["result/report.csv"] = domain_csv(result)
    for layer in result.layers:
        members[f"display/{layer.identity}.png"] = png_image(paint(layer))
    manifest = {"format":EXCHANGE,"label":metadata["label"],"notes":metadata["notes"],
                "original_created_at":metadata["created_at"],"original_saved_at":metadata["saved_at"],
                "operation":result.operation,"algorithm_version":result.version,"input_sources":sources,
                "analysis_path":"result/analysis.zip","files":_file_inventory(members),
                "acquisition_provenance":result.summary["acquisition_provenance"],
                "display_note":"Rendered PNGs are display-only. Analysis ZIP keeps values and flags."}
    members["manifest.json"] = compact_json(manifest)
    packet = zip_bytes(members)
    if len(packet) > MAX_EXCHANGE:
        raise InputError("The evidence package exceeds the exchange size limit.")
    return packet


def _verify_members(archive):
    members = archive.infolist()
    if len(members) > 28 or any(member.is_dir() or member.flag_bits & 1 for member in members):
        raise InputError("The evidence package contains unsupported archive members.")
    total_open = sum(member.file_size for member in members)
    if total_open > MAX_OPENED:
        raise InputError("The evidence package expands beyond the supported limit.")
    paths = set(archive.namelist())
    if "manifest.json" not in paths or len(paths) != len(members):
        raise InputError("The evidence package is missing its manifest or contains repeated paths.")
    if archive.getinfo("manifest.json").file_size > 96_000:
        raise InputError("The exchange manifest is too large.")
    manifest = read_json(archive.read("manifest.json"))
    if manifest.get("format") != EXCHANGE:
        raise InputError("The evidence format is not recognized.")
    if set(manifest["files"]) != paths-{"manifest.json"}:
        raise InputError("The exchange manifest does not describe the complete archive.")
    for member in paths-{"manifest.json"}:
        record = manifest["files"][member]
        declared_size = archive.getinfo(member).file_size
        if declared_size != record["bytes"] or digest(archive.read(member)) != record["sha256"]:
            raise InputError(f"Evidence bytes do not agree with the manifest for {member}.")
    return manifest


@dataclass(frozen=True)
class Evidence:
    label: str
    notes: str | None
    analysis: object
    analysis_bytes: bytes
    captures: tuple
    capture_bytes: tuple[bytes, ...]
    replay: dict
    exchange_sha256: str

    def public(self):
        return {"label":self.label,"notes":self.notes,"operation":self.analysis.operation,
                "engine":self.analysis.version,"sha256":self.exchange_sha256,
                "capture_titles":[capture.title for capture in self.captures],
                "capture_sha256":[capture.input_hash for capture in self.captures],
                "replay":self.replay}


def _parse_archive(archive,payload):
    verified = _verify_members(archive)
    location = verified["analysis_path"]
    roots = verified["input_sources"]
    if location != "result/analysis.zip" or not isinstance(roots,list) or not 1 <= len(roots) <= 6:
        raise InputError("The evidence manifest refers to an unsupported analysis or source path.")
    if any(raw not in (f"sources/capture-{i}.zip",f"sources/capture-{i}.tiff")
           for i,raw in enumerate(roots,1)):
        raise InputError("The evidence manifest refers to an unsupported analysis or source path.")
    analysis_bytes = archive.read(location)
    frozen = unpack_analysis(analysis_bytes)
    expected = set(roots) | {location,"result/report.csv"}
    expected |= {f"display/{layer.identity}.png" for layer in frozen.layers}
    if expected != set(verified["files"]):
        raise InputError("The archive contains unexpected data or misses required evidence.")
    if verified["operation"] != frozen.operation or verified["algorithm_version"] != frozen.version:
        raise InputError("The saved operation and algorithm version disagree within the exchange.")
    if archive.read("result/report.csv") != domain_csv(frozen):
        raise InputError("The report CSV does not describe the preserved analysis.")
    for layer in frozen.layers:
        rendered = png_image(paint(layer))
        if archive.read(f"display/{layer.identity}.png") != rendered:
            raise InputError(f"The archived display differs from the numerical result layer {layer.identity}.")
    originals = tuple(archive.read(path) for path in roots)
    if roots != _source_paths(originals):
        raise InputError("An archived detector observation disagrees with its declared source file type.")
    captures = tuple(parse_capture(one) for one in originals)
    if frozen.input_hashes != tuple(source.input_hash for source in captures):
        raise InputError("The preserved result references different original captures.")
    if verified.get("acquisition_provenance") != [source.public() for source in captures]:
        raise InputError("The archived provenance disagrees with the original acquisition declarations.")
    if frozen.operation == "local-anchor-footprint":
        extras = {}
        roles = frozen.options.get("source_roles") or ["scene", "pulse", "return"]
        for cap, role in zip(captures[1:], roles[1:]):
            extras[role] = cap
        regenerated = measure(frozen.operation, captures[0], frozen.options, None, extras=extras)
    else:
        repeated = captures[1] if len(captures) == 2 else None
        regenerated = measure(frozen.operation,captures[0],frozen.options,repeated)
    review = replay_check(frozen,regenerated)
    if not review["ok"]:
        raise InputError("Independent replay cannot reproduce the preserved result and support.")
    return Evidence(verified["label"],verified["notes"],frozen,analysis_bytes,captures,originals,
                    review,digest(payload))


def inspect_evidence(payload):
    if not payload or len(payload) > MAX_EXCHANGE:
        raise InputError("Choose an evidence ZIP of at most 64 MiB.")
    try:
        with ZipFile(BytesIO(payload),mode="r") as archive:
            return _parse_archive(archive,payload)
    except InputError:
        raise
    except (BadZipFile, OSError, EOFError, KeyError, TypeError, AttributeError, RuntimeError, ValueError) as exc:
        raise InputError("The evidence ZIP could not be validated.") from exc
