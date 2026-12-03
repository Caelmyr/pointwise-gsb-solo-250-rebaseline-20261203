"""Independent fixed optical marks and time-supported specimen coordinate transfer."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .detector import observe
from .localize import Search,fit_point
from .native import InputError,float_value,int_value


@dataclass(frozen=True)
class Marker:
    index: int
    physical_x: float
    physical_y: float
    image_x: float
    image_y: float
    fit_precision: float

    @property
    def nominal(self):
        return self.physical_x,self.physical_y

    @property
    def observed(self):
        return self.image_x,self.image_y

    @property
    def shift(self):
        return self.image_x-self.physical_x,self.image_y-self.physical_y

    def public(self):
        return {"marker":self.index,"reference_column":self.physical_x,"reference_row":self.physical_y,
                "measured_column":self.image_x,"measured_row":self.image_y,"precision_px":self.fit_precision}


@dataclass(frozen=True)
class DriftFrame:
    number: int
    frame_id: int
    time: float
    mode: str
    offset: np.ndarray
    linear: np.ndarray
    good: tuple
    checked: tuple
    rms: float

    def map(self,positions):
        return np.asarray(positions)@self.linear.T+self.offset

    def correction(self,positions):
        return (np.asarray(positions)-self.offset)@np.linalg.inv(self.linear).T

    def public(self):
        return {"fiducial_index":self.number,"frame_id":self.frame_id,"time_s":self.time,"mode":self.mode,
                "translation_x_px":float(self.offset[0]),"translation_y_px":float(self.offset[1]),
                "native_transform":self.linear.tolist(),"original_marks":[row.public() for row in self.good],
                "holdout_marks":list(self.checked),"rms_px":self.rms}


@dataclass(frozen=True)
class DriftHistory:
    rows: tuple
    missing: tuple
    maximum_gap: float
    camera_clock: np.ndarray
    mode: str

    def reference_span(self,index):
        time=self.camera_clock[index,1]
        seconds=np.asarray([row.time for row in self.rows])
        match=np.flatnonzero(np.isclose(seconds,time,rtol=0.,atol=1e-10))
        if len(match):
            return self.rows[int(match[0])],
        place=int(np.searchsorted(seconds,time))
        if not 0<place<len(seconds):
            return ()
        low=self.rows[place-1]
        high=self.rows[place]
        return (low,high) if high.time-low.time<=self.maximum_gap else ()

    def status(self,index):
        span=self.reference_span(index)
        if not span:
            return None
        if len(span)==1:
            return span[0]
        number,time=self.camera_clock[index]
        low,high=span
        fraction=(time-low.time)/(high.time-low.time)
        linear=low.linear+(high.linear-low.linear)*fraction
        if not .5<=np.linalg.det(linear)<=1.8:
            return None
        return DriftFrame(-1,int(number),float(time),f"interpolated {self.mode}",
                          low.offset+(high.offset-low.offset)*fraction,
                          linear,(),(),low.rms+(high.rms-low.rms)*fraction)

    def public(self):
        return {"independent_observations":[row.public() for row in self.rows],"insufficient_mark_frames":list(self.missing),
                "transfer_model":self.mode,"maximum_interpolation_gap_s":self.maximum_gap,
                "camera_frames_with_reference":sum(self.status(i) is not None for i in range(len(self.camera_clock)))}


def _scan_marks(capture,detector,index,options):
    nominal=capture.array("fiducial_sites")
    image=observe(capture,detector,index,"fiducials")
    threshold=float_value(options.get("max_mark_shift_px",2.4),"Maximum measured marker shift",.1,8.)
    search=Search.parse(options)
    found=[]
    missed=[]
    for marker,(x,y) in enumerate(nominal):
        try:
            read=fit_point(image,float(x),float(y),search)
            spot=read.sources[0]
            if not read.good or spot.intensity<130:
                raise InputError("Insufficient measured mark strength or support.")
            if np.hypot(spot.x-x,spot.y-y)>threshold:
                raise InputError("The optical mark leaves its calibrated search neighbourhood.")
            sig=float(np.hypot(spot.nsx,spot.nsy))
        except InputError as exc:
            missed.append({"marker":marker,"reason":str(exc)})
            continue
        found.append(Marker(marker,float(x),float(y),spot.x,spot.y,sig))
    return tuple(found),tuple(missed)


def _similarity(physical,observed,weights):
    mean=np.average(physical,axis=0,weights=weights)
    other=np.average(observed,axis=0,weights=weights)
    first=(physical-mean)*weights[:,None]
    second=observed-other
    if np.linalg.norm(first)<.3:
        raise InputError("The accepted optical marks do not span a measurable baseline.")
    left,_,right=np.linalg.svd(first.T@second)
    fit=right.T@left.T
    if np.linalg.det(fit)<0:
        right[-1]*=-1
        fit=right.T@left.T
    return other-fit@mean,fit


def _solve(physical,observed,weights,mode):
    if mode=="translation":
        return np.average(observed-physical,axis=0,weights=weights),np.eye(2)
    if mode=="rigid":
        return _similarity(physical,observed,weights)
    mean=physical.mean(axis=0)
    rebuilt=physical-mean
    basis=max(float(np.linalg.norm(rebuilt)),1.)
    support=np.column_stack([np.ones(len(physical)),rebuilt/basis])
    fit,_,rank,values=np.linalg.lstsq(support*np.sqrt(weights)[:,None],
                                    observed*np.sqrt(weights)[:,None],rcond=None)
    if rank!=3 or values[0]/values[-1]>20:
        raise InputError("The supported optical marks do not span a stable two-dimensional affine map.")
    linear=fit[1:].T/basis
    if not .65<=np.linalg.det(linear)<=1.45:
        raise InputError("The recovered optical map leaves the accepted calibrated magnification range.")
    return fit[0]-linear@mean,linear


def _robust_fit(markers,mode,limit):
    order={"translation":1,"rigid":2,"affine":3}[mode]
    if len(markers)<order:
        raise InputError("Too few independent optical marks are measurable.")
    physical=np.array([row.nominal for row in markers])
    observed=np.array([row.observed for row in markers])
    weights=np.array([1/max(row.fit_precision,.015)**2 for row in markers])
    weights/=np.median(weights)
    trials=[tuple(range(len(markers)))]
    if len(markers)>order:
        from itertools import islice
        trials.extend(islice(combinations(range(len(markers)),order),256))
    best=None
    score=None
    for group in trials:
        idx=np.asarray(group)
        try:
            offset,linear=_solve(physical[idx],observed[idx],weights[idx],mode)
        except InputError:
            continue
        predicted=physical@linear.T+offset
        error=np.linalg.norm(predicted-observed,axis=1)
        supported=(error<=limit)
        if int(supported.sum())<order:
            continue
        candidate=(int(supported.sum()),-float(np.mean(error[supported]**2)))
        if score is None or candidate>score:
            best=supported
            score=candidate
    if best is None:
        raise InputError("No physically supported drift map can be calibrated from these marks.")
    offset,linear=_solve(physical[best],observed[best],weights[best],mode)
    predicted=physical@linear.T+offset
    error=np.linalg.norm(predicted-observed,axis=1)
    return offset,linear,tuple(row for row,keep in zip(markers,best) if keep),float(np.sqrt(np.mean(error[best]**2)))


def history(capture,detector,options):
    stream=capture.array("fiducial_clock")
    movie=capture.array("camera_clock")
    landmarks=capture.array("fiducial_sites")
    if stream is None or movie is None or landmarks is None:
        raise InputError("This operation needs original sample times, independent stationary-mark times and their coordinates.")
    mode=options.get("drift_model","affine")
    if mode not in ("translation","rigid","affine"):
        raise InputError("Choose translation, rigid, or affine drift transfer.")
    default_test=len(landmarks)-1 if len(landmarks)>=4 else None
    check=options.get("held_out_marker",default_test)
    if check is not None:
        check=int_value(check,"Held out stationary mark",0,len(landmarks)-1)
    gap=float_value(options.get("maximum_drift_gap_s",.32),"Maximum interpolation interval",.001,10.)
    tolerance=float_value(options.get("marker_residual_px",.25),"Native fixed mark residual limit",.04,4.)
    rows=[]
    missing=[]
    for index,(frame,time) in enumerate(stream):
        marks,absent=_scan_marks(capture,detector,index,options)
        training=tuple(mark for mark in marks if mark.index!=check)
        try:
            offset,linear,inliers,rms=_robust_fit(training,mode,tolerance)
        except InputError as exc:
            missing.append({"index":index,"frame_id":int(frame),"time_s":float(time),"detector_marks":list(absent),"reason":str(exc)})
            continue
        independent=[]
        for mark in marks:
            if mark.index==check:
                error=np.asarray(mark.nominal)@linear.T+offset-np.asarray(mark.observed)
                independent.append(mark.public() | {"native_return_error_px":float(np.linalg.norm(error))})
        undiscovered=[one for one in absent if one["marker"]==check]
        independent+=undiscovered
        rows.append(DriftFrame(index,int(frame),float(time),mode,offset,linear,inliers,tuple(independent),rms))
    if not rows:
        raise InputError("No fixed-mark frame supported a usable optical transfer.")
    return DriftHistory(tuple(rows),tuple(missing),gap,movie,mode)


def history_maps(history,shape):
    y,x=np.indices(shape)
    original=np.column_stack([x.ravel(),y.ravel()])
    choice=history.rows[len(history.rows)//2]
    delta=(choice.map(original)-original).reshape((*shape,2))
    native=np.full((3,len(history.camera_clock)),np.nan)
    for index in range(len(history.camera_clock)):
        row=history.status(index)
        if row is not None:
            center=np.array([[shape[1]/2.,shape[0]/2.]])
            transformed=row.map(center)-center
            native[:,index]=[transformed[0,0],transformed[0,1],row.rms]
    return delta[:,:,0],delta[:,:,1],native
