"""Immutable, bounded native observation packages for local optical emission measurements."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as npformat

VERSION = "emitterledger-observation/1"
MAX_ZIP = 32 * 1024**2
MAX_EXPANDED = 64 * 1024**2
MAX_CELLS = 9_000_000
KEY = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class InputError(ValueError):
    """The caller can correct the input and try again."""


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    return value


def string_value(value, label, length=100):
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} is required.")
    cleaned = value.strip()
    if len(cleaned) > length or any(ord(ch) < 32 for ch in cleaned):
        raise InputError(f"{label} contains unsupported characters or is too long.")
    return cleaned


def key_value(value, label):
    text = string_value(value, label, 40)
    if not KEY.fullmatch(text):
        raise InputError(f"{label} must use lowercase letters, numbers, hyphens or underscores.")
    return text


def float_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InputError(f"{label} needs a numeric value.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return float(value)


def int_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{label} needs a whole number.")
    if not minimum <= value <= maximum:
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return value


def points(value, shape, label="Point"):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError(f"{label} needs column and row coordinates.")
    height, width = shape
    return (int_value(value[0], f"{label} column", 0, width - 1),
            int_value(value[1], f"{label} row", 0, height - 1))


def digest(data):
    return sha256(data).hexdigest()


def _json_scalar(element):
    if isinstance(element,np.generic):
        return element.item()
    raise TypeError(f"Unsupported JSON summary value {type(element).__name__}.")


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False,default=_json_scalar).encode("utf-8")


def _reject_constant(name):
    raise InputError(f"A metadata number may not use {name}.")


def _unique_keys(items):
    record = {}
    for name, value in items:
        if name in record:
            raise InputError(f"Metadata repeats the key {name}.")
        record[name] = value
    return record


def read_json(data):
    try:
        return json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Metadata must contain valid UTF-8 JSON.") from exc


def zip_bytes(files):
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, payload in sorted(files.items()):
            member = ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compresslevel=6)
    return output.getvalue()


FIELDS = frozenset({
    "camera", "camera_support", "camera_clock", "dark", "dark_support",
    "flat", "flat_support", "flat_level", "calibration", "calibration_support",
    "calibration_sites", "fiducials", "fiducial_support", "fiducial_clock", "fiducial_sites",
})
MAX_FRAMES = 480
MAX_DIMENSION = 320
KINDS = {"Procedural teaching observation", "Instrument observation", "Instrument observation subset", "Imported observation"}


@dataclass(frozen=True)
class Capture:
    info: dict
    fields: dict
    input_hash: str

    @property
    def title(self):
        return self.info["title"]

    @property
    def sensor(self):
        return self.info["sensor"]

    @property
    def shape(self):
        return self.fields["camera"].shape[1:]

    @property
    def pitch(self):
        return self.sensor.get("object_pitch_nm")

    def array(self, key):
        return self.fields.get(key)

    def support(self, family):
        key = "fiducial_support" if family=="fiducials" else family+"_support"
        pixels = self.fields[family]
        shared = self.fields.get(key)
        if shared is None:
            return np.ones(pixels.shape, dtype=bool)
        return np.broadcast_to(shared, pixels.shape).astype(bool,copy=False)

    def frame(self, index, family="camera"):
        stack = self.fields.get(family)
        if stack is None or not 0 <= index < len(stack):
            raise InputError(f"No observed frame {index} in {family}.")
        return stack[index],self.support(family)[index]

    def clock(self, family, index):
        key = {"camera":"camera_clock","fiducials":"fiducial_clock"}.get(family)
        track = self.fields.get(key)
        output={"index":int(index),"family":family,"frame_id":None,"exposure_mid_s":None}
        if track is not None:
            output["frame_id"]=int(track[index,0])
            output["exposure_mid_s"]=float(track[index,1])
        return output

    def public(self):
        shape = self.shape
        channels = {key:len(self.fields[key]) for key in
                    ("camera","dark","flat","calibration","fiducials") if key in self.fields}
        return {"title":self.title,"provenance":self.info["provenance"],
                "instrument":self.info["instrument"],"capture_sha256":self.input_hash,
                "width":shape[1],"height":shape[0],"camera_frames":channels["camera"],
                "family_counts":channels,"available":sorted(self.fields),
                "sensor":self.sensor,"source_note":self.info.get("source_note",""),
                "ruler":self.info.get("ruler")}


def npy_bytes(array):
    target=BytesIO()
    np.save(target,np.ascontiguousarray(array),allow_pickle=False)
    return target.getvalue()


def read_numerical(payload,label,cell_cap=MAX_CELLS):
    stream=BytesIO(payload)
    try:
        if npformat.read_magic(stream)!=(1,0):
            raise InputError(f"{label} needs NPY version 1.")
        shape,fortran,data_type=npformat.read_array_header_1_0(stream,max_header_size=4096)
    except InputError:
        raise
    except (ValueError,EOFError) as exc:
        raise InputError(f"{label} is not a valid numerical array.") from exc
    if not 1<=len(shape)<=3 or any(size<1 for size in shape):
        raise InputError(f"{label} uses an invalid numerical shape.")
    size=math.prod(shape)
    if data_type.kind not in "biuf" or data_type.itemsize not in (1,2,4,8) or fortran or size>cell_cap:
        raise InputError(f"{label} exceeds the supported numerical representation.")
    if size*data_type.itemsize!=len(payload)-stream.tell():
        raise InputError(f"The byte count of {label} differs from its declared extent.")
    return np.frombuffer(payload,dtype=data_type,offset=stream.tell()).reshape(shape)


def _stack(value,label,shape=None):
    if value.ndim!=3 or not 1<=len(value)<=MAX_FRAMES or any(not 16<=v<=MAX_DIMENSION for v in value.shape[1:]):
        raise InputError(f"{label} must contain 1 to {MAX_FRAMES} equally sized 16–{MAX_DIMENSION} pixel frames.")
    if shape is not None and value.shape[1:]!=shape:
        raise InputError(f"{label} is on a different physical detector grid.")
    if value.dtype.kind!="u" or value.dtype.itemsize!=2:
        raise InputError(f"{label} must contain native unsigned 16-bit counts.")


def _clock(table,count,label):
    if table.shape!=(count,2):
        raise InputError(f"{label} needs one frame counter and original timestamp per exposure.")
    counters,seconds=table.T
    if np.any(counters!=np.rint(counters)) or np.any(counters<0) or np.any(counters>2**45):
        raise InputError(f"{label} contains invalid original frame counters.")
    if np.any(np.diff(counters)<=0) or np.any(np.diff(seconds)<=0):
        raise InputError(f"{label} counters and timestamps must increase.")


def _validate_sites(mapping,image_size):
    width,height=image_size[1],image_size[0]
    known=mapping.get("fiducial_sites")
    if known is not None:
        if known.ndim!=2 or known.shape[1]!=2 or not 2<=len(known)<=36 or "fiducials" not in mapping:
            raise InputError("Fiducial sites need two to 36 fixed positions and their independent detector frames.")
        if np.any(known[:,0]<0) or np.any(known[:,0]>=width) or np.any(known[:,1]<0) or np.any(known[:,1]>=height):
            raise InputError("A fixed optical mark is outside the detector.")
        if len(np.unique(known,axis=0))!=len(known):
            raise InputError("The fixed mark coordinates must distinguish all physical landmarks.")
    scan=mapping.get("calibration_sites")
    if scan is not None:
        if "calibration" not in mapping or scan.shape!=(len(mapping["calibration"]),4):
            raise InputError("Each independent PSF exposure needs x, y, calibrated z and holdout flag.")
        x,y,z,holdout=scan.T
        if np.any((x<0)|(x>=width)|(y<0)|(y>=height)|(np.abs(z)>100_000)):
            raise InputError("An independent PSF position is out of measurement range.")
        if not np.isin(holdout,(0,1)).all():
            raise InputError("Set each PSF holdout flag to zero or one.")


def _validate_fields(mapping):
    camera=mapping.get("camera")
    if camera is None:
        raise InputError("An observation must include native detector frames.")
    _stack(camera,"Camera")
    for family in ("camera","dark","flat","calibration","fiducials"):
        key="fiducial_support" if family=="fiducials" else family+"_support"
        frames=mapping.get(family)
        support=mapping.get(key)
        if frames is not None:
            _stack(frames,family.capitalize(),camera.shape[1:])
        if support is not None:
            if frames is None or support.shape not in (frames.shape,frames.shape[1:]):
                raise InputError(f"The independent support for {family} does not match its original frames.")
            if not np.isin(support,(0,1)).all():
                raise InputError(f"Support for {family} must be binary.")
    for key,family in (("camera_clock","camera"),("fiducial_clock","fiducials")):
        if key in mapping:
            if family not in mapping:
                raise InputError(f"{key} refers to a missing image acquisition.")
            _clock(mapping[key],len(mapping[family]),key)
    if "flat_level" in mapping:
        flat=mapping["flat_level"]
        if "flat" not in mapping or flat.shape!=(len(mapping["flat"]),) or np.any(flat<0):
            raise InputError("Illumination levels need one nonnegative original value per flat exposure.")
    _validate_sites(mapping,camera.shape[1:])
    for key in ("camera_clock","fiducial_clock","flat_level","calibration_sites","fiducial_sites"):
        if key in mapping and not np.isfinite(mapping[key]).all():
            raise InputError(f"{key} contains non-finite measurements.")


def validate_capture(header,fields,source):
    title=string_value(header.get("title"),"Observation title",110)
    if header.get("provenance") not in KINDS:
        raise InputError("Declare the observation's source or mark it as an imported original of unspecified origin.")
    string_value(header.get("instrument"),"Instrument",125)
    if header.get("source_note") is not None:
        string_value(header["source_note"],"Source note",1100)
    if header.get("field_id") is not None:
        string_value(header["field_id"],"Optical field identity",90)
    sensor=object_value(header.get("sensor"),"Instrument detector calibration")
    bounds={"object_pitch_nm":(.01,100_000),"detector_pitch_um":(.05,1000),
            "gain_e_per_adu":(.001,100),"ceiling_adu":(1,65535),
            "read_noise_e":(0,1000),"exposure_ms":(.0001,60000),"offset_adu":(0,65535)}
    for key,(floor,ceiling) in bounds.items():
        if key in sensor:
            float_value(sensor[key],key.replace("_"," "),floor,ceiling)
    ruler=header.get("ruler")
    if ruler is not None:
        ruler=object_value(ruler,"Independent physical ruler")
        float_value(ruler.get("pitch_nm"),"Ruler marker spacing",.01,1e6)
        float_value(ruler.get("axis_degrees",0),"Ruler detector direction",-360,360)
    _validate_fields(fields)
    for array in fields.values():
        array.flags.writeable=False
    return Capture(header | {"title":title},fields,digest(source))


def build_capture(header,fields):
    items={}
    index={}
    for name,array in fields.items():
        if name not in FIELDS:
            raise ValueError(f"Unknown measurement field {name}")
        body=npy_bytes(array)
        items[f"observations/{name}.npy"]=body
        index[name]={"sha256":digest(body),"size":len(body)}
    items["observation.json"]=compact_json(header | {"format":VERSION,"fields":index})
    return zip_bytes(items)


def _parse_zip(payload):
    with ZipFile(BytesIO(payload)) as archive:
        entries=archive.infolist()
        names=set(archive.namelist())
        if len(entries)>len(FIELDS)+1 or sum(z.file_size for z in entries)>MAX_EXPANDED:
            raise InputError("Observation exceeds the expanded size or member budget.")
        if len(names)!=len(entries) or any(z.flag_bits & 1 or z.is_dir() for z in entries):
            raise InputError("Observation contains duplicate, encrypted or directory members.")
        if "observation.json" not in names or archive.getinfo("observation.json").file_size>120_000:
            raise InputError("Observation needs a bounded observation.json index.")
        header=object_value(read_json(archive.read("observation.json")),"Observation manifest")
        if header.get("format")!=VERSION:
            raise InputError("This native observation format is unsupported.")
        index=object_value(header.get("fields"),"Observation inventory")
        if any(key not in FIELDS for key in index) or names!={f"observations/{key}.npy" for key in index}|{"observation.json"}:
            raise InputError("Observation contains unsupported or mismatched array names.")
        fields={}
        for key,contents in index.items():
            contents=object_value(contents,f"Role of {key}")
            data=archive.read(f"observations/{key}.npy")
            if contents!= {"sha256":digest(data),"size":len(data)}:
                raise InputError(f"The original array {key} disagrees with its declared digest or size.")
            fields[key]=read_numerical(data,key)
    return validate_capture(header,fields,payload)


def _parse_tiff(payload):
    from PIL import Image
    from PIL import UnidentifiedImageError

    try:
        with Image.open(BytesIO(payload),formats=["TIFF"]) as image:
            if image.mode not in {"I;16","I;16L","I;16B"}:
                raise InputError("Import unsigned grayscale 16-bit TIFF image pages.")
            width,height=image.size
            if not (16<=width<=MAX_DIMENSION and 16<=height<=MAX_DIMENSION):
                raise InputError(f"Detector TIFF frames must be 16–{MAX_DIMENSION} pixels per axis.")
            pages=image.n_frames
            if not 1<=pages<=MAX_FRAMES or width*height*pages>MAX_CELLS:
                raise InputError("The TIFF has too many detector samples.")
            frames=[]
            for index in range(pages):
                image.seek(index)
                if image.mode not in {"I;16","I;16L","I;16B"} or image.size!=(width,height):
                    raise InputError("All TIFF pages must share the original detector grid and count encoding.")
                frames.append(np.array(image,dtype=np.uint16))
    except (UnidentifiedImageError,OSError,EOFError) as exc:
        raise InputError("The TIFF cannot be completed from the retained bytes.") from exc
    header={"title":"Imported detector TIFF","provenance":"Imported observation","instrument":"User TIFF camera stack",
            "sensor":{"ceiling_adu":65535},
            "source_note":"Native pages retained. Observation origin, physical clock and scale are unspecified."}
    return validate_capture(header,{"camera":np.stack(frames)},payload)


def is_tiff(payload):
    return payload[:4] in {b"II*\0",b"MM\0*",b"II+\0",b"MM\0+"}


def parse_capture(payload):
    if not payload or len(payload)>MAX_ZIP:
        raise InputError("The native observation is empty or exceeds 32 MiB.")
    try:
        return _parse_tiff(payload) if is_tiff(payload) else _parse_zip(payload)
    except (BadZipFile,EOFError,RuntimeError,OverflowError) as exc:
        raise InputError("The observation cannot be decoded from the retained bytes.") from exc
