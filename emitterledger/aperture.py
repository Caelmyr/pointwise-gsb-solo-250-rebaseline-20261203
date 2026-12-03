"""Original-frame aperture traces at fixed specimen coordinates."""

from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import median_filter

from .detector import bounded_indices,observe
from .drift import history
from .native import InputError,float_value,int_value


@dataclass(frozen=True)
class Aperture:
    row: float
    column: float
    signal_radius: float
    inner_radius: float
    outer_radius: float
    required_support: float

    def coordinates(self,shape,transform=None):
        loc=np.array([self.column,self.row])
        x,y=transform.map(loc) if transform is not None else loc
        max_x,max_y=shape[1],shape[0]
        left,top=max(0,int(np.floor(x-self.outer_radius-1))),max(0,int(np.floor(y-self.outer_radius-1)))
        right,bottom=min(max_x,int(np.ceil(x+self.outer_radius+1))),min(max_y,int(np.ceil(y+self.outer_radius+1)))
        yy,xx=np.mgrid[top:bottom,left:right]
        target=np.column_stack([xx.ravel(),yy.ravel()])
        physical=transform.correction(target) if transform is not None else target
        points=(physical-loc).reshape((*xx.shape,2))
        radius=np.hypot(points[:,:,0],points[:,:,1])
        return np.s_[top:bottom,left:right],radius<=self.signal_radius,(radius>=self.inner_radius)&(radius<=self.outer_radius)


def _plan(settings,shape):
    column=float_value(settings.get("aperture_column",shape[1]/3),"Specimen reference column",0.,float(shape[1]-1))
    row=float_value(settings.get("aperture_row",shape[0]/3),"Specimen reference row",0.,float(shape[0]-1))
    radius=float_value(settings.get("aperture_radius",2.8),"Signal aperture radius",.8,12.)
    low=float_value(settings.get("background_inner",radius+1.0),"Inner background annulus",radius+.1,16.)
    high=float_value(settings.get("background_outer",low+2.5),"Outer background annulus",low+.2,25.)
    needed=float_value(settings.get("minimum_aperture_support",.72),"Minimum original support fraction",.2,1.)
    return Aperture(row,column,radius,low,high,needed)


def _counts(signal,roi,within,ring,required,expected):
    valid=signal.usable[roi]
    observed=valid&within
    reference=valid&ring
    count=int(np.count_nonzero(observed))
    known=int(np.count_nonzero(reference))
    area=int(max(expected,1))
    support=min(count/area,1.)
    reference_support=known/max(int(ring.sum()),1)
    base={"supported_aperture_pixels":count,"annulus_pixels":known,"aperture_coverage":support,
          "annulus_coverage":reference_support}
    if support<required or reference_support<required or known<5:
        return base | {"counts":None,"variance":None,"baseline":None,"status":"Insufficient original signal or background support"}
    pixels=signal.values[roi]
    bg=float(np.median(pixels[reference]))
    residual=float(1.482602*np.median(np.abs(pixels[reference]-bg)))
    flux=float(np.sum(pixels[observed]-bg))
    variance=float(np.sum(signal.variances[roi][observed])+count**2*residual**2/known)
    return base | {"counts":flux,"variance":variance,"baseline":bg,"status":"Supported original aperture and annulus"}


def traces(capture,calibration,settings):
    select=bounded_indices(capture,settings)
    plan=_plan(settings,capture.shape)
    mode=settings.get("aperture_coordinate_mode","native")
    if mode not in ("native","stationary"):
        raise InputError("Choose native detector or fixed specimen coordinates.")
    clock=history(capture,calibration,settings) if mode=="stationary" else None
    template,interior,ring=plan.coordinates(capture.shape)
    guessed=max(int(np.ceil(math.pi*plan.signal_radius**2*.87)),int(interior.sum()))
    marked=np.zeros(capture.shape,dtype=int)
    slice_=marked[template]
    slice_[interior]=1
    slice_[ring]=2
    data=[]
    for index in select:
        transform=clock.status(index) if clock else None
        row=capture.clock("camera",index)
        if clock is not None and transform is None:
            data.append(row | {"counts":None,"variance":None,"baseline":None,"status":"No measured local reference at this exposure"})
            continue
        camera=observe(capture,calibration,index)
        active,leftover,bg=plan.coordinates(capture.shape,transform)
        data.append(row | _counts(camera,active,leftover,bg,plan.required_support,guessed))
    finite=np.array([row["counts"] if row["counts"] is not None else np.nan for row in data])
    if not np.isfinite(finite).any():
        raise InputError("None of the selected images supports both the narrow aperture and its annulus.")
    typical=float(np.nanmedian(finite))
    observed=np.where(np.isfinite(finite),finite,typical)
    clean=int_value(settings.get("trace_smoothing",5),"Median display window",1,19)
    running=median_filter(observed,size=clean)
    running[~np.isfinite(finite)]=np.nan
    spread=np.array([np.sqrt(row["variance"]) if row["variance"] is not None else np.nan for row in data])
    time=np.vstack((finite,running,spread))
    coverage={"aperture_centre_px":[plan.column,plan.row],"local_coordinate_mode":mode,"parameters_from_source":True,
              "circle_radius_px":plan.signal_radius,"annulus_radius_px":[plan.inner_radius,plan.outer_radius],
              "required_original_coverage":plan.required_support,"camera_trace":data,
              "valid_exposure_count":int(np.isfinite(finite).sum()),"trace_median":typical}
    return marked,time,coverage
