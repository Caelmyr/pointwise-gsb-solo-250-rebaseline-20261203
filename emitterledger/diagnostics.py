"""Detector-frame quality inspections on the retained measured pixel support."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .geometry import Box
from .layers import Layer,Reason
from .native import InputError,float_value,object_value
from .detector import family_number
from .source_tools import contours,cover,lineaments,optical_quality,quality,registration,scale,texture,transects
from .source_tools.values import InputError as SharedInputError


@dataclass(frozen=True)
class Diagnostic:
    name: str
    routine: object
    quantity: str
    unit: str
    color: str
    extent: tuple[float,float] | None
    compare: bool = False


GATES = MappingProxyType({
    "reference-flat":Diagnostic("Detector uniformity",quality.flatness_grid,"Fractional departure","fraction","diverging",(-.25,.25)),
    "edge-spread":Diagnostic("Slanted-edge sharpness",optical_quality.inspect_edge,"Detector fraction","fraction","sequential",(0,1)),
    "focus-tiles":Diagnostic("Tile contrast",quality.focus_grid,"Relative sharpness","ratio","sequential",(0,.5)),
    "contrast-grid":Diagnostic("Directional contrast",quality.symmetry_check,"Contrast difference","fraction","sequential",(0,.2)),
    "support-distance":Diagnostic("Distance to missing detector support",cover.survey_gap,"Mask clearance","mm","sequential",None),
    "intensity-contours":Diagnostic("Detector contours",contours.draw_contours,"Smoothed response","fraction","sequential",(0,1)),
    "edge-density":Diagnostic("Reference edge density",texture.edge_density,"Edge strength","fraction","magnitude",(0,.1)),
    "edge-network":Diagnostic("Connected reference markings",lineaments.measured_edge_network,"Edge strength","fraction","magnitude",(0,.15)),
    "fiducial-corners":Diagnostic("Reference fiducial corners",lineaments.survey_distinctness,"Corner strength","fraction","magnitude",(0,.1)),
    "surface-noise":Diagnostic("Local pattern variation",texture.surface_roughness,"Local response spread","fraction","magnitude",(0,.08)),
    "readout-direction":Diagnostic("Directional readout structure",texture.surface_direction,"Native response direction","degrees","phase",(0,180)),
    "periodic-readout":Diagnostic("Periodic readout structure",texture.ripple_spectrum,"Windowed response","fraction","sequential",(0,1)),
    "ruler":Diagnostic("Reference ruler length",scale.scale_crosscheck,"Detector fraction","fraction","sequential",(0,1)),
    "known-area":Diagnostic("Known target area",scale.polygon_scale,"Detector fraction","fraction","sequential",(0,1)),
    "path-distance":Diagnostic("Length along a detector path",scale.distance_read,"Detector fraction","fraction","sequential",(0,1)),
    "strip-profile":Diagnostic("Detector strip response",transects.transect,"Detector fraction","fraction","sequential",(0,1)),
    "boundary-return":Diagnostic("Read a boundary on both originals",transects.boundary_difference,"Detector fraction","fraction","sequential",(0,1),True),
    "compare-placement":Diagnostic("Compare detector placements",registration.registration_report,"Reprojected detector fraction","fraction","sequential",(0,1),True),
    "compare-intensity":Diagnostic("Registered response difference",registration.paired_light,"Relative detector change","fraction","diverging",(-.25,.25),True),
    "compare-overlay":Diagnostic("Registered overlay",registration.overlay_payload,"Comparison detector fraction","fraction","sequential",(0,1),True),
})


@dataclass(frozen=True)
class Pitch:
    mm_per_pixel: float


@dataclass(frozen=True)
class NativePlane:
    plane: np.ndarray
    valid: np.ndarray
    metadata: Pitch

    @property
    def shape(self):
        return self.plane.shape


def public_gates():
    return [{"id":key,"title":row.name,"second_required":row.compare} for key,row in GATES.items()]


def _picture(capture,index,settings):
    family = settings.get("diagnostic_family","camera")
    if family not in ("camera","dark","flat","calibration","fiducials"):
        raise InputError("Choose an optical detector family.")
    native,support = capture.frame(index,family)
    top = float_value(settings.get("diagnostic_reference_adu",capture.sensor.get("ceiling_adu",65535)),
                      "Physical normalization reference",1,1e9)
    pitch = settings.get("diagnostic_pitch_um",capture.sensor.get("detector_pitch_um"))
    mm_per_pixel = float_value(pitch,"Measured detector pixel pitch",.001,10000)/1000 if pitch else 1.
    return NativePlane(native.astype(float)/top,support,Pitch(mm_per_pixel)),capture.clock(family,index),pitch is not None


def _settings(frame,gate,value):
    science = object_value(value.get("diagnostic_settings",{}),"Native image diagnostic settings").copy()
    box = Box.parse(value.get("roi"),frame.shape)
    x0,x1 = box.left,box.right-1
    y0,y1 = box.top,box.bottom-1
    if x1<=x0 or y1<=y0:
        raise InputError("Select a diagnostic area at least two pixels wide and high.")
    if gate in ("strip-profile","path-distance","boundary-return"):
        science.setdefault("points", [[x0,(y0+y1)/2],[x1,(y0+y1)/2]])
    else:
        science.setdefault("points", [[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
    for key in ("markers","references","reference_area_mm2"):
        if key in value:
            science[key] = value[key]
    return science


def inspect(capture,settings,alternate):
    key = settings.get("diagnostic","reference-flat")
    gate = GATES.get(key)
    if gate is None:
        raise InputError("Choose a supported original detector diagnostic.")
    pick = settings.get("diagnostic_family","camera")
    index = family_number(capture,settings,pick)
    before,before_clock,physical = _picture(capture,index,settings)
    if key in ("known-area","ruler","path-distance","support-distance") and not physical:
        raise InputError("This metric needs a calibrated physical detector pitch.")
    arguments = [before]
    frames = [before_clock]
    prep = _settings(before,key,settings)
    if gate.compare:
        other = alternate or capture
        new_index = settings.get("comparison_frame",1 if index==0 else 0)
        if (other.input_hash==capture.input_hash and new_index==index):
            raise InputError("Choose a separate original detector observation.")
        later,meta,_ = _picture(other,new_index,settings)
        if later.shape!=before.shape:
            raise InputError("These native comparison diagnostics require the same detector geometry.")
        arguments.append(later)
        frames.append(meta)
    try:
        rows, raster = gate.routine(*arguments,prep)
    except SharedInputError as exc:
        raise InputError(str(exc)) from exc
    main = raster["main"]
    available = np.asarray(raster["support"],dtype=bool)&np.isfinite(main)
    flags = np.where(available,0,int(Reason.MISSING_FRAME))
    extent = gate.extent
    if extent is None:
        field = main[available]
        extent = (0,max(float(np.quantile(field,.98)) if len(field) else 0,.0001))
    output = Layer.build("diagnostic",gate.quantity,gate.unit,gate.color,main,flags,extent)
    results = [output]
    for name,pixels in raster.items():
        if name in ("main","support") or not isinstance(pixels,np.ndarray):
            continue
        if pixels.shape==main.shape and pixels.dtype==bool and len(results)<5:
            identifier = name.replace("_","-")
            results.append(Layer.build(f"support-{identifier}",name.replace("_"," ").title(),
                                       "selection","zones",pixels,np.zeros(main.shape,dtype=np.uint16),(0,1)))
    return tuple(results), {"diagnostic":gate.name,"original_frame_counters":frames,
                            "original_support_pixels":int(available.sum()),"detail":rows}
