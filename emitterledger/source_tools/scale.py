"""Read original photo lengths and validate a stored survey scale."""

from dataclasses import dataclass

import numpy as np

from .colour import luminance_from_frame
from .spatial import along_line, image_points, polygon_area, read_polygon, sample
from .values import InputError, mapping, rounded, sequence, value_range


@dataclass(frozen=True)
class Segment:
    label: str
    pixels: float
    length_mm: float
    supported: float
    angle: float
    points: list

    def implied_scale(self):
        return self.length_mm / self.pixels


def _normal_distance(points):
    x,y = points[-1]-points[0]
    angle = np.degrees(np.arctan2(y,x))%180
    total = np.linalg.norm(np.diff(points,axis=0),axis=1).sum()
    return float(total), float(angle)


def reference_segment(frame, values):
    row=mapping(values,"Scale reference")
    positions=image_points(row.get("points"),frame.shape,"Scale endpoint",2,2)
    actual=value_range(row.get("length_mm"),"Reference length in millimetres",.02,6000)
    distance,angle=_normal_distance(positions)
    if distance < 3:
        raise InputError("Scale markers must lie at least three image pixels apart.")
    traverse=along_line(positions,1,1)
    observed,share=sample(np.ones(frame.shape),frame.valid,traverse.pixels)
    return Segment(str(row.get("label","Measured line"))[:90],distance,actual,float(np.mean(np.isfinite(observed))),angle,positions.tolist())


def scale_crosscheck(frame, params):
    entries=sequence(params.get("references"),"Known scale lines",1,12)
    references=[reference_segment(frame,source) for source in entries]
    minimum=value_range(params.get("min_coverage",.88),"Minimum line coverage",.2,1)
    tolerance=value_range(params.get("relative_tolerance",.055),"Scale disagreement tolerance",.002,.6)
    actual=frame.metadata.mm_per_pixel
    rows=[]
    kept=[]
    px,valid=luminance_from_frame(frame)
    fitted=np.zeros(frame.shape,dtype=bool)
    for entry in references:
        implied=entry.implied_scale()
        ratio=implied/actual-1
        qualifying=entry.supported>=minimum
        agrees=qualifying and abs(ratio)<=tolerance
        rows.append({
            "line":entry.label,"angle_degrees":rounded(entry.angle),"indicated_mm_per_pixel":rounded(implied,6),
            "difference_fraction":rounded(ratio,7),"supported_fraction":rounded(entry.supported,5),
            "agrees_with_record":bool(agrees),"markers":entry.points,
        })
        if qualifying:
            kept.append(implied)
            pixels=along_line(np.asarray(entry.points),.8,1).pixels
            pxs,pys=np.rint(pixels).astype(int).T
            clip=(pxs>=0)&(pys>=0)&(pxs<frame.shape[1])&(pys<frame.shape[0])
            fitted[pys[clip],pxs[clip]]=True
    combined=bool(kept and all(row["agrees_with_record"] for row in rows if row["supported_fraction"]>=minimum))
    return {
        "title":"Surface scale cross-check",
        "statistics":{
            "recorded_mm_per_pixel":actual,"tested_lines":len(references),"measurable_lines":len(kept),
            "line_median_scale":rounded(np.median(kept),6) if kept else None,"agrees":combined,
        },
        "references":rows,
        "decision":{"usable":combined,"reason":"Qualified lines agree with the recorded section scale." if combined else "One or more tested lines have insufficient scale evidence."},
        "legend":"Scale checks use the physically measured length and the source photo pixel positions.",
    }, {"main":px,"support":valid,"path":fitted}


def polygon_scale(frame, params):
    polygon, selected=read_polygon(params.get("points"),frame.shape)
    determined=value_range(params.get("reference_area_mm2",10),"Known patch area (mm²)",.00001,5e7)
    minimum=value_range(params.get("minimum_coverage",.75),"Known-area support fraction",.05,1)
    count=int(selected.sum())
    if count < 4:
        raise InputError("Choose a known section patch containing at least four image pixel centres.")
    visible=frame.valid & selected
    theoretical=polygon_area(polygon)
    if theoretical<=0:
        raise InputError("The geometric area of this patch cannot be evaluated.")
    inferred=np.sqrt(determined/theoretical)
    stated=frame.metadata.mm_per_pixel
    measured=count*(stated)**2
    coverage=int(visible.sum())/count
    px,valid=luminance_from_frame(frame)
    return {
        "title":"Known-area calibration check","annotation":polygon.tolist(),
        "statistics":{
            "known_area_mm2":determined,"current_sampled_area_mm2":rounded(measured,6),
            "inferred_mm_per_pixel":rounded(inferred,6),"recorded_mm_per_pixel":stated,
            "measured_fraction":rounded(coverage,5),"grid_pixels":count,
        },
        "decision":{"usable":coverage>=minimum,"reason":"The reference area is supported." if coverage>=minimum else "The known area has insufficient measured coverage."},
    }, {"main":px,"support":valid,"selection":visible}


def distance_read(frame, params):
    points=image_points(params.get("points"),frame.shape,"Measured route points",2,27)
    unit=frame.metadata.mm_per_pixel
    spacing=value_range(params.get("spacing_mm",max(.002,unit)),"Check interval (mm)",.002,100)
    data,valid=luminance_from_frame(frame)
    trajectory=along_line(points,spacing/unit,frame.metadata.mm_per_pixel)
    values,samples=sample(data,valid,trajectory.pixels)
    valid_path=np.isfinite(values)
    length=float(trajectory.length)
    indices=trajectory.segment
    segments=[]
    for idx,length_px in enumerate(np.linalg.norm(np.diff(points,axis=0),axis=1)):
        focus=indices==idx
        count=int(focus.sum())
        kept=int((focus & valid_path).sum())
        segments.append({
            "segment":idx+1,"length_mm":rounded(length_px*unit,5),"stations":count,
            "observed":kept,"support_fraction":rounded(kept/count,5) if count else None,
        })
    return {
        "title":"Measured section distance",
        "annotation":points.tolist(),"statistics":{"distance_mm":rounded(length,5),"stations":len(values),"observed":int(valid_path.sum())},
        "segments":segments,"legend":"Sheet length comes from the stored source scale. Measurements with no detector support are displayed separately.",
    }, {"main":data,"support":valid}
