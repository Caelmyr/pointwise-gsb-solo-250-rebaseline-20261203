"""Detector dark response, independent flats, and original signal support."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.ndimage import median_filter

from .native import InputError, float_value, int_value

SIGMA_MAD=1.482602


@dataclass(frozen=True)
class DetectorCalibration:
    dark: np.ndarray
    dark_support: np.ndarray
    flat: np.ndarray
    flat_support: np.ndarray
    dark_scatter: np.ndarray
    dark_samples: np.ndarray
    flat_samples: np.ndarray
    gain: float
    read_noise: float
    calibrated: bool
    ceiling: float
    fit_rows: tuple
    test_rows: tuple

    def apply(self,raw,support,*,channel="camera"):
        mask=support & self.dark_support & self.flat_support & (raw<self.ceiling)
        electron_equivalent=(raw.astype(float)-self.dark)*self.gain
        corrected=np.divide(electron_equivalent,self.flat,out=np.full_like(electron_equivalent,np.nan),where=mask)
        variances=np.maximum(electron_equivalent,0)+self.read_noise**2+(self.gain*self.dark_scatter)**2
        variances=np.divide(variances,self.flat**2,out=np.full_like(corrected,np.nan),where=mask)
        return Signal(raw,corrected,variances,mask,channel)


@dataclass(frozen=True)
class Signal:
    raw: np.ndarray
    values: np.ndarray
    variances: np.ndarray
    usable: np.ndarray
    family: str

    @property
    def shape(self):
        return self.raw.shape


def family_number(capture,settings,family="camera",key="frame"):
    stack=capture.array(family)
    if stack is None:
        raise InputError(f"The observation has no separate {family} detector frames.")
    return int_value(settings.get(key,0),key.replace("_"," ").capitalize(),0,len(stack)-1)


def time_rows(capture):
    n=len(capture.array("camera"))
    return [capture.clock("camera",index) for index in range(n)]


def bounded_indices(capture,settings,*,limit=140):
    count=len(capture.array("camera"))
    start=int_value(settings.get("first_frame",0),"First frame",0,count-1)
    stop=int_value(settings.get("last_frame",min(count-1,start+limit-1)),"Last frame",start,count-1)
    step=int_value(settings.get("step",1),"Frame stride",1,80)
    selection=tuple(range(start,stop+1,step))
    if len(selection)>limit:
        raise InputError(f"Choose up to {limit} sample exposures for one analysis.")
    return selection


def _median_supported(values,axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.nanmedian(values,axis=axis)


def _filled(value,support,neutral):
    return np.where(support,value,neutral)


def _dark_statistics(source,limit):
    values=source.array("dark")
    shape=source.shape
    if values is None:
        fallback=source.sensor.get("offset_adu",0.)
        return (np.full(shape,fallback),np.ones(shape,dtype=bool),np.zeros(shape),
                np.zeros(shape,dtype=np.int16))
    valid=source.support("dark") & (values<limit)
    many=np.sum(valid,axis=0)
    planes=np.where(valid,values.astype(float),np.nan)
    median=_median_supported(planes)
    variance=SIGMA_MAD*_median_supported(np.abs(planes-median))
    use=(many>=min(3,len(planes))) & np.isfinite(median)
    return (_filled(median,use,0.),use,_filled(variance,use,0.),many)


def _fit_response(levels,measured,mask,dark_ok,flat_limit):
    present=np.where(mask,measured,0.)
    dosed=np.where(mask,levels[:,None,None],0.)
    denominator=np.sum(dosed**2,axis=0)
    supported=(denominator>0) & dark_ok
    slope=np.divide(np.sum(present*dosed,axis=0),denominator,
                    out=np.zeros(denominator.shape),where=supported)
    observed=np.count_nonzero(mask & (levels[:,None,None]>0),axis=0)
    use=supported & (observed>=min(4,len(levels))) & (slope>0)
    valid=slope[use]
    if not len(valid):
        raise InputError("The independent illumination series has no usable detector response.")
    relative=slope/np.median(valid)
    use &= (relative>=1/flat_limit) & (relative<=flat_limit)
    if not use.any():
        raise InputError("No detector pixels meet the physical flat-response range.")
    return relative,use,observed,slope


def _rows(known,levels,measured,support,slope,relative):
    rows=[]
    normal=float(np.median(slope[relative]))
    for level in known:
        valid=support[levels==level] & relative
        adjusted=np.divide(measured[levels==level],slope,
                           out=np.zeros_like(measured[levels==level]),where=valid)
        volume=adjusted[valid]
        measured_level=float(np.median(volume)) if len(volume) else None
        spread=float(SIGMA_MAD*np.median(np.abs(volume-measured_level))) if len(volume) else None
        rows.append({"physical_illumination":float(level),"exposures":int(np.count_nonzero(levels==level)),
                     "supported_values":int(valid.sum()),"returned_level":measured_level,"robust_spread":spread,
                     "median_digital_response_per_recorded_unit":normal,
                     "relative_error":(measured_level-level)/level if measured_level is not None and level>0 else None})
    return tuple(rows)


def _flat_statistics(source,dark,dark_ok,ceiling,options):
    stack=source.array("flat")
    scale=source.array("flat_level")
    if stack is None or scale is None:
        shape=source.shape
        return np.ones(shape),np.ones(shape,dtype=bool),np.zeros(shape,dtype=int),(),()
    valid=source.support("flat") & (stack<ceiling) & dark_ok
    measured=stack.astype(float)-dark
    levels=np.unique(scale[scale>0])
    if len(levels)<3:
        raise InputError("At least three positive observed flat levels are needed for independent response checking.")
    requested=options.get("validation_level")
    if requested is None:
        reserved=(float(levels[len(levels)//2]),)
    else:
        level=float_value(requested,"Held-out level",.000001,1e7)
        if level not in levels:
            raise InputError("The selected illumination level is missing from the original calibration series.")
        reserved=(level,)
    training=tuple(float(value) for value in levels if value not in reserved)
    flat_limit=float_value(options.get("flat_ratio_limit",2.0),"Response ratio limit",1.05,8.)
    train_rows=np.isin(scale,training)
    relative,use,counts,absolute=_fit_response(scale[train_rows],measured[train_rows],valid[train_rows],dark_ok,flat_limit)
    return (_filled(relative,use,1.),use,counts,_rows(training,scale,measured,valid,absolute,use),
            _rows(reserved,scale,measured,valid,absolute,use))


def calibrate(capture,options):
    ceiling=capture.sensor.get("ceiling_adu",65535.)
    gain=capture.sensor.get("gain_e_per_adu",1.)
    noise=capture.sensor.get("read_noise_e",0.)
    zero,with_zero,scatter,count=_dark_statistics(capture,ceiling)
    gain_plane,with_gain,flat_count,fit,test=_flat_statistics(capture,zero,with_zero,ceiling,options)
    return DetectorCalibration(zero,with_zero,gain_plane,with_gain,scatter,count,flat_count,gain,noise,
                               "gain_e_per_adu" in capture.sensor,ceiling,fit,test)


def observe(capture,detector,index,family="camera"):
    raw,valid=capture.frame(index,family)
    return detector.apply(raw,valid,channel=family)


def running_noise(signal,aperture=7):
    work=np.where(signal.usable,signal.values,np.nan)
    usable=work[signal.usable]
    if len(usable)<9:
        raise InputError("The selected detector plane has too few original valid readings.")
    background=np.median(usable)
    filled=np.where(signal.usable,work,background)
    local=median_filter(filled,size=aperture,mode="nearest")
    if not np.any(local>0):
        local=np.clip(local,0,None)
    scatter=SIGMA_MAD*np.median(np.abs((work-local)[signal.usable]))
    noise=np.sqrt(np.maximum(local,0)+max(scatter,1.0)**2)
    return local,noise,float(scatter)


def temporal_pixel(capture,family,coordinates,detector):
    x,y=coordinates
    stack=capture.array(family)
    if stack is None:
        raise InputError("The selected original channel is absent.")
    rows=[]
    for index in range(len(stack)):
        signal=observe(capture,detector,index,family)
        valid=bool(signal.usable[y,x])
        exposed=bool(capture.support(family)[index,y,x])
        rows.append(capture.clock(family,index) | {"raw_adu":int(signal.raw[y,x]),"independent_support":exposed,
                    "usable":valid,
                    "value":float(signal.values[y,x]) if valid else None,
                    "variance":float(signal.variances[y,x]) if valid else None})
    return rows


def gain_audit(capture,detector,options):
    frame=family_number(capture,options)
    corrected=observe(capture,detector,frame)
    true_support=capture.support("camera")[frame]
    signal=corrected.values[corrected.usable]
    return corrected,{"original_frame":capture.clock("camera",frame),
        "reported_gain_e_per_adu":detector.gain if detector.calibrated else None,
        "measurement_unit":"electron equivalent" if detector.calibrated else "ADU equivalent",
        "independent_dark_covered_pixels":int(np.count_nonzero(detector.dark_samples)),
        "independent_response_fit_pixels":int(np.count_nonzero(detector.flat_samples)),
        "raw_masked_pixels":int(np.count_nonzero(~true_support)),
        "raw_saturated_pixels":int(np.count_nonzero(true_support & (corrected.raw>=detector.ceiling))),
        "calibrated_pixels":len(signal),
        "signal_median":float(np.median(signal)) if len(signal) else None,
        "fit_illuminations":list(detector.fit_rows),"held_out_illuminations":list(detector.test_rows)}
