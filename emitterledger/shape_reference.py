"""Normalize independently measured empirical optical profiles on their supported grids."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates

from .detector import observe
from .localize import Search,fit_point
from .native import InputError,float_value,int_value


@dataclass(frozen=True)
class PointKernel:
    recorded: int
    width: tuple
    depth_nm: float
    holdout: bool
    pattern: np.ndarray
    valid: np.ndarray
    model: np.ndarray

    def public(self):
        return {"original_calibration_index":self.recorded,"recorded_z_nm":self.depth_nm,"held_out":self.holdout,
                "estimated_sigma_px":list(self.width),"count":int(self.valid.sum())}


def _recentre(image,support,pattern_x,pattern_y,floor):
    weights=map_coordinates(support.astype(float),[pattern_y,pattern_x],order=1,mode="constant",cval=0.)
    interior=weights>=floor
    pixels=map_coordinates(np.where(support,image,0.),[pattern_y,pattern_x],order=1,mode="constant",cval=0.)
    return np.divide(pixels,weights,out=np.zeros_like(pixels),where=interior),interior


def _model_profile(fit,window_x,window_y):
    start_col,start_row,_,_=fit.window.bounding()
    shape=fit.predicted.shape
    in_data=np.isfinite(fit.predicted)
    model=np.zeros(shape)
    model[in_data]=np.maximum(fit.predicted[in_data]-fit.offset,0.)
    normalized,valid=_recentre(model,in_data,window_x-start_col,window_y-start_row,.999)
    charge=float(normalized[valid].sum())
    return (normalized/charge if charge>0 else normalized),valid


def _observed(capture,detector,settings):
    target=capture.array("calibration_sites")
    if target is None or len(target)<4:
        raise InputError("Empirical profile recovery needs four or more separately marked optical exposures.")
    radius=int_value(settings.get("kernel_radius",4),"Empirical profile radius",2,11)
    scale=int_value(settings.get("kernel_oversample",3),"Empirical profile sampling",1,6)
    support_limit=float_value(settings.get("kernel_support",.998),"Minimum resampled detector support",.50,1.)
    requested=float_value(settings.get("kernel_reference_z_nm",0.),"Reference physical depth",-100000.,100000.)
    band=float_value(settings.get("kernel_depth_width_nm",185.),"Half-width of the recorded depth range",1.,100000.)
    row,col=np.indices((2*radius*scale+1,)*2,dtype=float)
    grid_x=col/scale-radius
    grid_y=row/scale-radius
    search=Search.parse(settings)
    rows=[]
    skipped=[]
    for index,(x,y,depth,held_out) in enumerate(target):
        if abs(depth-requested)>band:
            continue
        plane=observe(capture,detector,index,"calibration")
        try:
            fitting=fit_point(plane,x,y,search)
            if not fitting.good:
                raise InputError("The profile cannot be aligned to a qualified optical centre.")
            mark=fitting.sources[0]
            measure,usable=_recentre(plane.values,plane.usable,grid_x+mark.x,grid_y+mark.y,support_limit)
            core=np.maximum(measure-fitting.offset,0.)
            estimate,there=_model_profile(fitting,grid_x+mark.x,grid_y+mark.y)
            common=usable&there
            charge=float(np.sum(core[common]))
            if charge<10 or int(common.sum())<=10:
                raise InputError("The original kernel does not retain enough signal or common support.")
        except InputError as exc:
            skipped.append({"index":index,"reason":str(exc)})
            continue
        rows.append(PointKernel(index,(mark.width_x,mark.width_y),float(depth),bool(held_out),core/charge,common,
                                estimate))
    return rows,skipped,np.hypot(grid_x,grid_y),1./scale


def _aggregate(rows,minimum):
    base=np.stack([one.pattern for one in rows])
    valid=np.stack([one.valid for one in rows])
    present=np.sum(valid,axis=0)
    adequate=present>=minimum
    total=np.sum(np.where(valid,base,0.),axis=0)
    centre=np.divide(total,present,out=np.full(total.shape,np.nan),where=adequate)
    return centre,adequate,present


def _fraction(pixels,support,distance,radii):
    total=pixels[support].sum()
    if total<=0:
        raise InputError("The kernel has no usable encircled measured signal.")
    return [float(np.sum(pixels[support & (distance<=value)])/total) for value in radii]


def _profile_edge(radii,energy,threshold):
    if energy[-1]<threshold:
        return None
    return float(np.interp(threshold,energy,radii))


def _return_rows(aggregate,usable,holdout):
    rows=[]
    for one in holdout:
        common=usable&one.valid
        if not common.any():
            rows.append(one.public() | {"overlap_pixels":0,"difference_total_variation":None})
            continue
        early=aggregate[common]
        repeat=one.pattern[common]
        if min(early.sum(),repeat.sum())<=0:
            distance=None
        else:
            distance=float(.5*np.abs(early/early.sum()-repeat/repeat.sum()).sum())
        rows.append(one.public() | {"overlap_pixels":int(common.sum()),"difference_total_variation":distance})
    return rows


def compare(capture,detector,settings):
    kernels,excluded,distance,step=_observed(capture,detector,settings)
    trained=tuple(row for row in kernels if not row.holdout)
    reserve=tuple(row for row in kernels if row.holdout)
    if len(trained)<2:
        raise InputError("Choose a depth band with two or more independent fitted profile originals.")
    minimum=int_value(settings.get("kernel_minimum_visits",2),"Minimum overlapping kernel observations",1,len(trained))
    empirical,selected,coverage=_aggregate(trained,minimum)
    gauss=np.mean([row.model for row in trained],axis=0)
    difference=np.where(selected,empirical-gauss,np.nan)
    integer=np.linspace(0.,float(distance.max()),max(8,int(round(distance.max()/step))+1))
    profile=_fraction(empirical,selected,distance,integer)
    model_profile=_fraction(gauss,selected,distance,integer)
    holdout=_return_rows(empirical,selected,reserve)
    radial={"radius_px":integer.tolist(),"observed_encircled":profile,"expected_encircled":model_profile}
    return empirical,difference,coverage,{
        "source_originals":[row.public() for row in trained],"excluded_originals":excluded,
        "independent_holdout":holdout,"common_kernel_support":int(selected.sum()),"output_pitch_px":step,
        "empirical_50_percent_radius_px":_profile_edge(integer,profile,.5),
        "empirical_80_percent_radius_px":_profile_edge(integer,profile,.8),
        "model_80_percent_radius_px":_profile_edge(integer,model_profile,.8),
        "encircled_energy":radial}
