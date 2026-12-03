"""Point evidence from pixel-integrated camera likelihood and held support."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.optimize import least_squares
from scipy.special import erf

from .detector import observe,running_noise
from .native import InputError,float_value,int_value

SQRT2=math.sqrt(2)
ROOT2PI=math.sqrt(2*math.pi)


@dataclass(frozen=True)
class Search:
    threshold: float
    half: int
    max_points: int
    psf_sigma: float
    keep_edge: float

    @classmethod
    def parse(cls,options):
        return cls(float_value(options.get("signal_sigma",4.0),"Detection threshold",1.25,25.),
                   int_value(options.get("fit_radius",4),"Fit radius",3,9),
                   int_value(options.get("max_spots",26),"Maximum spots per frame",1,120),
                   float_value(options.get("initial_width_px",1.18),"Expected width",.5,3.2),
                   float_value(options.get("minimum_window_support",.64),"Window support floor",.2,1.))


@dataclass(frozen=True)
class Candidate:
    column: int
    row: int
    significance: float
    base: float
    max_count: float

    def public(self):
        return {"column":self.column,"row":self.row,"snr":self.significance,
                "regional_background":self.base,"corrected_peak":self.max_count}


@dataclass(frozen=True)
class Window:
    col0: int
    row0: int
    image: np.ndarray
    sigma: np.ndarray
    valid: np.ndarray

    @property
    def shape(self):
        return self.image.shape

    def coordinates(self):
        y,x=np.indices(self.shape)
        return x[self.valid]+self.col0,y[self.valid]+self.row0

    def pixels(self):
        return self.image[self.valid]

    def bounding(self):
        height,width=self.shape
        return self.col0,self.row0,self.col0+width,self.row0+height

    def image_mask(self, raster, fill=np.nan):
        empty=np.full(self.shape,fill,dtype=float)
        empty[self.valid]=raster
        return empty


@dataclass(frozen=True)
class Spot:
    x: float
    y: float
    width_x: float
    width_y: float
    intensity: float
    nsx: float | None
    nsy: float | None
    covariance_xy: float | None

    def columns(self,pitch=None):
        scale=pitch if pitch is not None else 1.
        return {"x_px":self.x,"y_px":self.y,"sigma_x_px":self.width_x,"sigma_y_px":self.width_y,
                "signal":self.intensity,
                "precision_x_px":self.nsx,"precision_y_px":self.nsy,"covariance_xy_px2":self.covariance_xy,
                "x_nm":self.x*scale if pitch is not None else None,"y_nm":self.y*scale if pitch is not None else None,
                "precision_x_nm":self.nsx*scale if self.nsx is not None and pitch is not None else None,
                "precision_y_nm":self.nsy*scale if self.nsy is not None and pitch is not None else None}


@dataclass(frozen=True)
class Result:
    sources: tuple
    offset: float
    observations: int
    residual_rms: float
    negative_log_likelihood: float
    criterion: float
    rank: int
    good: bool
    window: Window
    predicted: np.ndarray
    residual: np.ndarray

    def public(self,pitch):
        return {"sources":[row.columns(pitch) for row in self.sources],"background":self.offset,
                "original_pixels":self.observations,"residual_rms":self.residual_rms,
                "negative_log_likelihood":self.negative_log_likelihood,"bic":self.criterion,
                "information_rank":self.rank,"position_qualified":self.good,
                "detector_box_ltrb":list(self.window.bounding())}


def _smoothed_signal(data,valid,sigma):
    strength=gaussian_filter(np.where(valid,data,0.),sigma,mode="nearest")
    weight=gaussian_filter(valid.astype(float),sigma,mode="nearest")
    return np.divide(strength,weight,out=np.zeros_like(strength),where=weight>.2),weight


def discover(signal,settings):
    search=Search.parse(settings)
    local,noise,scatter=running_noise(signal)
    enhanced,coverage=_smoothed_signal(signal.values-local,signal.usable,.72)
    score=enhanced/noise
    found=(score==maximum_filter(score,size=3)) & (score>=search.threshold) & (coverage>.6) & signal.usable
    if settings.get("search_box") is not None:
        from .geometry import Box
        zone=Box.parse(settings["search_box"],signal.shape)
        found &= zone.mask(signal.shape)
    candidates=[]
    for row,column in zip(*np.nonzero(found)):
        candidates.append(Candidate(int(column),int(row),float(score[row,column]),float(local[row,column]),
                                    float(signal.values[row,column])))
    candidates.sort(key=lambda item:(-item.significance,item.row,item.column))
    return candidates[:search.max_points],score,local,scatter


def make_window(signal,x,y,radius,min_coverage):
    h,w=signal.shape
    x0=max(int(math.floor(x))-radius,0)
    y0=max(int(math.floor(y))-radius,0)
    x1=min(int(math.floor(x))+radius+1,w)
    y1=min(int(math.floor(y))+radius+1,h)
    region=np.s_[y0:y1,x0:x1]
    available=signal.usable[region]
    if not available.size or np.mean(available)<min_coverage or np.count_nonzero(available)<22:
        raise InputError("Too little native support remains in the point fitting window.")
    return Window(x0,y0,signal.values[region],signal.variances[region],available)


def _integrated(axis,center,sigma):
    high=(axis+.5-center)/sigma
    low=(axis-.5-center)/sigma
    counts=.5*(erf(high/SQRT2)-erf(low/SQRT2))
    at_high=np.exp(-.5*high**2)/ROOT2PI
    at_low=np.exp(-.5*low**2)/ROOT2PI
    shift=(at_low-at_high)/sigma
    stretch=(low*at_low-high*at_high)/sigma
    return counts,shift,stretch


def _prediction(p,x,y,count):
    expected=np.full(x.shape,p[0],dtype=float)
    matrix=np.empty((len(x),1+5*count))
    matrix[:,0]=1.
    for spot in range(count):
        ix=1+5*spot
        col,row,amp,sx,sy=p[ix:ix+5]
        px,cx,wx=_integrated(x,col,sx)
        py,cy,wy=_integrated(y,row,sy)
        expected+=amp*px*py
        matrix[:,ix:ix+5]=np.column_stack((amp*cx*py,amp*px*cy,px*py,amp*wx*py,amp*px*wy))
    return expected,matrix


def _starting(window,centres,default_width,mode,minimum_signal):
    actual=window.pixels()
    base=max(0.,float(np.quantile(actual,.28)))
    remainder=np.maximum(actual-base,0.)
    total=float(remainder.sum())
    if total<minimum_signal:
        raise InputError("The original patch contains too little background-subtracted signal.")
    x0,y0,x1,y1=window.bounding()
    initial=[base]
    lower=[0.]
    upper=[max(50.,float(np.max(actual)+abs(base)+10))]
    for x,y in centres:
        initial.extend([np.clip(x,x0-.25,x1-.75),np.clip(y,y0-.25,y1-.75),
                        max(1.,total/len(centres)),default_width,default_width])
        # Preserve distinct seeded positions while permitting overlapping physical beams.
        reach=2.2 if mode=="joint" else 2.8
        lower.extend([max(x-reach,x0-.4),max(y-reach,y0-.4),.1,.58,.58])
        upper.extend([min(x+reach,x1-.6),min(y+reach,y1-.6),max(200.,4*total),4.0,4.0])
    if np.any(np.asarray(lower)>=np.asarray(upper)):
        raise InputError("A spot seed is outside its supported native fitting window.")
    return np.clip(initial,np.asarray(lower)+1e-6,np.asarray(upper)-1e-6),np.asarray(lower),np.asarray(upper)


def _position_support(window,packed):
    x0,y0,x1,y1=window.bounding()
    cent_x,cent_y=packed[:2]
    # Get the nearest sampled pixel without permitting a fit to move past the input support.
    if not (x0-.25<=cent_x<=x1-.75 and y0-.25<=cent_y<=y1-.75):
        return False
    row=int(np.clip(round(cent_y)-y0,0,window.shape[0]-1))
    col=int(np.clip(round(cent_x)-x0,0,window.shape[1]-1))
    region=window.valid[max(row-1,0):row+2,max(col-1,0):col+2]
    return int(region.sum())>=min(5,region.size)


def fit(window,centres,search,mode="single", *, minimum_signal=10.):
    if not 1<=len(centres)<=2:
        raise InputError("A native fit admits one or two optical emitters.")
    x,y=window.coordinates()
    source=window.pixels()
    size=len(source)
    params,lower,upper=_starting(window,centres,search.psf_sigma,mode,minimum_signal)
    variance=np.maximum(window.sigma[window.valid],1.)
    read=np.median(np.maximum(variance-np.maximum(source,0),1.))
    observed=np.maximum(source+read,0.)

    def discrepancy(p):
        guess,jacobian=_prediction(p,x,y,len(centres))
        mean=guess+read
        delta=mean-observed
        log_contribution=np.zeros_like(observed)
        positive=observed>0
        log_contribution[positive]=observed[positive]*np.log(observed[positive]/mean[positive])
        length=np.sqrt(np.maximum(2.*(delta+log_contribution),0.))
        residual=np.copysign(length,delta)
        near=np.abs(residual)<1e-5
        residual[near]=delta[near]/np.sqrt(mean[near])
        derivative=np.divide(1.-observed/mean,residual,out=1./np.sqrt(mean),where=~near)
        return residual,jacobian*derivative[:,None]

    def residual(p):
        return discrepancy(p)[0]
    def linear(p):
        return discrepancy(p)[1]
    outcome=least_squares(residual,params,jac=linear,bounds=(lower,upper),max_nfev=48,
                          x_scale="jac",ftol=1e-5,xtol=1e-5,gtol=1e-5)
    estimates=outcome.x
    model,gradient=_prediction(estimates,x,y,len(centres))
    effective=model+read
    # Poisson deviance with the independently estimated additive variance floor.
    likelihood=float(np.sum(effective-observed*np.log(np.maximum(effective,1e-8))))
    info=gradient.T @ (gradient/np.maximum(effective,1e-7)[:,None])
    rank=int(np.linalg.matrix_rank(info))
    inverse=np.linalg.pinv(info,rcond=1e-12)
    models=[]
    support_good=True
    for index in range(len(centres)):
        ix=1+5*index
        col,row,amp,width,height=estimates[ix:ix+5]
        clean=_position_support(window,estimates[ix:ix+5]) and rank==len(estimates)
        support_good &= clean
        stdev_x=float(np.sqrt(max(inverse[ix,ix],0))) if clean else None
        stdev_y=float(np.sqrt(max(inverse[ix+1,ix+1],0))) if clean else None
        covariance=float(inverse[ix,ix+1]) if clean else None
        models.append(Spot(float(col),float(row),float(width),float(height),float(amp),stdev_x,stdev_y,covariance))
    difference=source-model
    error=float(np.sqrt(np.mean(difference**2)))
    valid=bool(outcome.success and support_good and all(row.intensity>=25 for row in models))
    return Result(tuple(models),float(estimates[0]),size,error,likelihood,
                  2*likelihood+len(estimates)*math.log(size),rank,valid,window,window.image_mask(model),
                  window.image_mask(difference))


def fit_point(signal,x,y,search):
    return fit(make_window(signal,x,y,search.half,search.keep_edge),[(x,y)],search)


def _pair_seeds(signal,x,y,guess):
    primary=np.asarray([x,y],dtype=float)
    if guess is not None:
        return (tuple(primary),tuple(guess))
    xt,yt=int(round(x)),int(round(y))
    result=[]
    for dx,dy in ((1.75,0),(-1.75,0),(0,1.75),(0,-1.75),(1.3,1.3),(-1.3,1.3)):
        check_x=int(round(xt+dx))
        check_y=int(round(yt+dy))
        if 0<=check_x<signal.shape[1] and 0<=check_y<signal.shape[0] and signal.usable[check_y,check_x]:
            result.append((signal.values[check_y,check_x],primary+[dx,dy]))
    if not result:
        raise InputError("The original patch gives no supported second-source seed.")
    result.sort(key=lambda row:row[0],reverse=True)
    return (tuple(primary),tuple(result[0][1]))


def compare_pair(signal,x,y,settings,second=None):
    search=Search.parse(settings)
    seeds=_pair_seeds(signal,x,y,second)
    center=np.mean(seeds,axis=0)
    window=make_window(signal,*center,min(search.half+2,9),search.keep_edge)
    single=fit(window,[tuple(center)],search,minimum_signal=0.)
    dual=fit(window,seeds,search,"joint",minimum_signal=0.)
    a,b=dual.sources
    separation=float(np.hypot(a.x-b.x,a.y-b.y))
    minimum=float_value(settings.get("minimum_separation_px",.58),"Minimum supported splitting",.15,6.)
    evidence=float_value(settings.get("evidence_bic",8.),"Required information advantage",0.,100.)
    dual_passes=dual.good and separation>=minimum and single.criterion-dual.criterion>=evidence
    chosen=dual if dual_passes else single if single.good else None
    return chosen,{"single":single,"pair":dual,"pair_separation_px":separation,
                   "pair_bic_advantage":single.criterion-dual.criterion,
                   "adopted_sources":len(chosen.sources) if chosen else 0,
                   "requested_information_advantage":evidence}


def localize_frame(capture,detector,index,settings):
    plane=observe(capture,detector,index)
    candidates,score,local,_=discover(plane,settings)
    search=Search.parse(settings)
    fits=[]
    missed=[]
    for row in candidates:
        try:
            current=fit_point(plane,row.column,row.row,search)
        except InputError as exc:
            missed.append(row.public() | {"reason":str(exc)})
            continue
        if current.good:
            fits.append(current)
        else:
            missed.append(row.public() | {"reason":"Position uncertainty or native support was not identifiable."})
    return plane,tuple(fits),missed,score,local
