"""Independent point-spread calibration and signed local optical depth."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

from .detector import observe
from .localize import Search,fit_point,localize_frame
from .native import InputError,float_value


@dataclass(frozen=True)
class CalibrationPoint:
    index: int
    z_nm: float
    measured_x: float
    measured_y: float
    point: object
    held_out: bool
    nominal_x: float
    nominal_y: float

    def public(self):
        return {"calibration_index":self.index,"reference_z_nm":self.z_nm,"holdout":self.held_out,
                "measured_x_px":self.measured_x,"measured_y_px":self.measured_y,
                "reference_x_px":self.nominal_x,"reference_y_px":self.nominal_y,
                "x_sigma_px":self.point.width_x,"y_sigma_px":self.point.width_y,
                "signal":self.point.intensity}


@dataclass(frozen=True)
class WidthModel:
    z_min: float
    z_max: float
    x_fitter: PchipInterpolator
    y_fitter: PchipInterpolator
    sampled_z: np.ndarray
    sampled_x: np.ndarray
    sampled_y: np.ndarray
    residual_width_px: float
    training: tuple
    independent: tuple
    skipped: tuple
    model_order: int
    training_rms: float

    def widths(self,z):
        return np.stack((self.x_fitter(z),self.y_fitter(z)),axis=-1)

    def chart(self):
        xs=self.sampled_z
        return {"z_nm":xs.tolist(),"calibrated_x_sigma_px":self.sampled_x.tolist(),
                "calibrated_y_sigma_px":self.sampled_y.tolist()}


def _prepare(capture,detector,settings):
    series=capture.array("calibration_sites")
    if series is None:
        raise InputError("This operation needs an independent original axial point-spread calibration stack.")
    half=Search.parse(settings)
    rows=[]
    rejected=[]
    for index,(x,y,z,check) in enumerate(series):
        frame=observe(capture,detector,index,"calibration")
        try:
            result=fit_point(frame,x,y,half)
            if not result.good:
                raise InputError("The measured calibration pupil has inadequate original support or conditioning.")
            found=result.sources[0]
            if np.hypot(x-found.x,y-found.y)>1.6:
                raise InputError("The fitted spot leaves its independently marked calibration point.")
        except InputError as exc:
            rejected.append({"calibration_index":index,"reference_z_nm":float(z),"reason":str(exc)})
            continue
        rows.append(CalibrationPoint(index,float(z),found.x,found.y,found,bool(check),float(x),float(y)))
    training=tuple(point for point in rows if not point.held_out)
    independent=tuple(point for point in rows if point.held_out)
    return training,independent,tuple(rejected)


def _fit_curve(pieces,orders):
    known=np.asarray([p.z_nm for p in pieces])
    widths=np.asarray([[p.point.width_x,p.point.width_y] for p in pieces])
    powers=orders
    basis=(known.max()-known.min())/2
    mid=(known.max()+known.min())/2
    z=(known-mid)/basis
    vandermonde=np.polynomial.chebyshev.chebvander(z,powers)
    if np.linalg.matrix_rank(vandermonde)<=powers:
        raise InputError("The original axial coordinates cannot support the selected calibration curve.")
    coef=np.linalg.lstsq(vandermonde,widths,rcond=None)[0]
    predicted=vandermonde@coef
    return lambda physical: np.polynomial.chebyshev.chebvander((physical-mid)/basis,powers)@coef, widths-predicted


def calibrate(capture,detector,settings):
    training,validation,skipped=_prepare(capture,detector,settings)
    count=len(set(p.z_nm for p in training))
    if count<5:
        raise InputError("At least five distinct supported training depths are needed.")
    order=min(4,count-1)
    predict,residual=_fit_curve(training,order)
    left=min(p.z_nm for p in training)
    right=max(p.z_nm for p in training)
    pixels=np.linspace(left,right,141)
    read=predict(pixels)
    if np.any(read<=.35):
        raise InputError("The point-spread calibration spans a nonphysical width.")
    ix=PchipInterpolator(pixels,read[:,0],extrapolate=False)
    iy=PchipInterpolator(pixels,read[:,1],extrapolate=False)
    absolute=[]
    for one in validation:
        if left<=one.z_nm<=right:
            one_widths=np.array([one.point.width_x,one.point.width_y])
            absolute.extend((one_widths-predict(np.array([one.z_nm]))[0]).tolist())
    rms=float(np.sqrt(np.mean(residual**2)))
    independently=float(np.sqrt(np.mean(np.asarray(absolute)**2))) if len(absolute) else None
    return WidthModel(left,right,ix,iy,pixels,read[:,0],read[:,1],max(rms,.012,independently or .0),
                      training,validation,skipped,order,rms)


def _minima(result):
    middle=(result[1:-1]<=result[:-2]) & (result[1:-1]<=result[2:])
    local=(np.flatnonzero(middle)+1).tolist()
    if result[0]<result[1]:
        local.insert(0,0)
    if result[-1]<result[-2]:
        local.append(len(result)-1)
    return local


def estimate_depth(spot,model,settings):
    widths=np.array([spot.width_x,spot.width_y])
    loss=np.sum(((model.widths(model.sampled_z)-widths)/model.residual_width_px)**2,axis=1)
    possibilities=[]
    for index in _minima(loss):
        a=model.sampled_z[max(index-1,0)]
        b=model.sampled_z[min(index+1,len(model.sampled_z)-1)]
        check=minimize_scalar(lambda z:float(np.sum(((model.widths(z)-widths)/model.residual_width_px)**2)),
                              bounds=(a,b),method="bounded")
        possibilities.append((float(check.fun),float(check.x)))
    if not possibilities:
        raise InputError("No allowed depth yields a supported width interpretation.")
    possibilities.sort()
    best,z=possibilities[0]
    slope=np.array([model.x_fitter.derivative()(z),model.y_fitter.derivative()(z)])
    rate=float(np.hypot(*slope))
    precision=model.residual_width_px/rate if rate>1e-10 else None
    max_residual=float_value(settings.get("axial_max_residual",4.),"Axial residual limit in fit deviations",1.,25.)
    ambiguity=float_value(settings.get("axial_ambiguity_delta",3.8),"Ambiguity score margin",.5,30.)
    resolved=not (len(possibilities)>1 and possibilities[1][0]-best<ambiguity)
    inside=bool(model.z_min+.5<z<model.z_max-.5)
    suitable=bool(resolved and inside and best<=max_residual**2 and precision is not None)
    return {"z_nm":z if suitable else None,"closest_calibrated_z_nm":z,"depth_precision_nm":precision if suitable else None,
            "residual_score":math.sqrt(best),"competing_minima":len(possibilities),
            "alternatives_nm":[row[1] for row in possibilities[:5]],
            "status":"qualified" if suitable else "outside support or axial branch unresolved"}


def review_model(model,settings):
    independent=[]
    for point in model.independent:
        predicted=estimate_depth(point.point,model,settings)
        tested=predicted["z_nm"]
        independent.append(point.public() | predicted | {"depth_error_nm":tested-point.z_nm if tested is not None else None})
    errors=[row["depth_error_nm"] for row in independent if row["depth_error_nm"] is not None]
    return {"curve":model.chart(),"calibration_range_nm":[model.z_min,model.z_max],
            "training_count":len(model.training),"calibration_curve_order":model.model_order,
            "independent_count":len(independent),"independent_depth_count":len(errors),
            "independent_depth_rmse_nm":float(np.sqrt(np.mean(np.asarray(errors)**2))) if errors else None,
            "training_width_rmse_px":model.training_rms,
            "combined_width_uncertainty_px":model.residual_width_px,
            "fit_originals":[row.public() for row in model.training],"independent_originals":independent,
            "excluded_originals":list(model.skipped)}


def read_axial_frame(capture,detector,index,settings,model):
    signal,fits,rejected,_,_=localize_frame(capture,detector,index,settings)
    solved=[]
    depth=np.full(capture.shape,np.nan)
    confidence=np.full(capture.shape,np.nan)
    for row in fits:
        spot=row.sources[0]
        classified=estimate_depth(spot,model,settings)
        result=spot.columns(capture.pitch) | classified
        solved.append(result)
        x,y=int(round(spot.x)),int(round(spot.y))
        if (classified["z_nm"] is not None and 0<=x<capture.shape[1] and 0<=y<capture.shape[0]
                and signal.usable[y,x]):
            depth[y,x]=classified["z_nm"]
            confidence[y,x]=classified["depth_precision_nm"]
    return solved,rejected,depth,confidence
