"""Cross-exposure localization tracks for stationary intermittent optical sites."""

from dataclasses import dataclass,field

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

from . import drift
from .detector import bounded_indices
from .localize import localize_frame
from .native import InputError,float_value,int_value


@dataclass(frozen=True)
class Detection:
    frame: int
    frame_id: int | None
    seconds: float | None
    native_x: float
    native_y: float
    x: float
    y: float
    sx: float
    sy: float
    cross: float
    amplitude: float
    corrections: str

    def public(self,pitch):
        scale=pitch if pitch is not None else 1.
        return {"frame_index":self.frame,"frame_id":self.frame_id,"time_s":self.seconds,
                "source_column_px":self.native_x,"source_row_px":self.native_y,
                "corrected_column_px":self.x,"corrected_row_px":self.y,
                "precision_x":self.sx*scale,"precision_y":self.sy*scale,"covariance_xy":self.cross*scale**2,
                "precision_unit":"nm" if pitch is not None else "px",
                "signal":self.amplitude,"motion_model":self.corrections}


@dataclass
class Track:
    number: int
    detections: list=field(default_factory=list)
    weight_sum: np.ndarray=field(default_factory=lambda:np.zeros((2,2)))
    weighted_position: np.ndarray=field(default_factory=lambda:np.zeros(2))

    def append(self,detection):
        self.detections.append(detection)
        covariance=_covariance(detection)
        weight=np.linalg.pinv(covariance)
        self.weight_sum+=weight
        self.weighted_position+=weight @ [detection.x,detection.y]

    @property
    def position(self):
        return np.linalg.solve(self.weight_sum,self.weighted_position)

    @property
    def uncertainty(self):
        return np.linalg.pinv(self.weight_sum)

    @property
    def last(self):
        return self.detections[-1]


@dataclass(frozen=True)
class EventScout:
    events_by_frame: tuple
    frames: tuple
    no_reference: tuple
    rejected: int
    coordinate_unit: str
    transferred: bool

    @property
    def events(self):
        return tuple(item for pair in self.events_by_frame for item in pair)


def _covariance(event):
    return np.array([[event.sx**2,event.cross],[event.cross,event.sy**2]])+np.eye(2)*1e-6


def _correct_point(spot,warp):
    position=np.array([spot.x,spot.y])
    local=np.array([[spot.nsx**2,spot.covariance_xy],[spot.covariance_xy,spot.nsy**2]])
    if warp is None:
        return position,local
    reverse=np.linalg.inv(warp.linear)
    original=warp.correction(position)
    return original,reverse @ local @ reverse.T + max(warp.rms,.015)**2*np.eye(2)


def sample(capture,detector,settings):
    indices=bounded_indices(capture,settings)
    motion=settings.get("motion_reference")
    is_recorded=(capture.array("fiducial_clock") is not None and capture.array("camera_clock") is not None
                 and capture.array("fiducial_sites") is not None)
    if motion is None:
        motion="independent" if is_recorded else "native"
    if motion not in ("independent","native"):
        raise InputError("Choose native coordinates or independent fixed-mark transfer.")
    transforms=drift.history(capture,detector,settings) if motion=="independent" else None
    rejected=0
    missing=[]
    all_events=[]
    for index in indices:
        native=capture.clock("camera",index)
        warp=transforms.status(index) if transforms is not None else None
        if transforms is not None and warp is None:
            missing.append(native)
            all_events.append(())
            continue
        _,found,discarded,_,_=localize_frame(capture,detector,index,settings)
        rejected+=len(discarded)
        points=[]
        for result in found:
            spot=result.sources[0]
            position,matrix=_correct_point(spot,warp)
            points.append(Detection(index,native["frame_id"],native["exposure_mid_s"],spot.x,spot.y,
                                    float(position[0]),float(position[1]),float(np.sqrt(matrix[0,0])),
                                    float(np.sqrt(matrix[1,1])),float(matrix[0,1]),spot.intensity,
                                    warp.mode if warp is not None else "native detector"))
        all_events.append(tuple(points))
    return EventScout(tuple(all_events),indices,tuple(missing),rejected,"nm" if capture.pitch is not None else "px",
                      transforms is not None)


def _available(track,index,seconds,max_seconds,max_frames):
    last=track.last
    if seconds is not None and last.seconds is not None:
        return seconds-last.seconds<=max_seconds
    return index-last.frame<=max_frames


def _position_cost(track,detection,uncertainty_floor,spatial_limit):
    target=track.position-np.array([detection.x,detection.y])
    distance=float(np.linalg.norm(target))
    if distance>spatial_limit:
        return np.inf
    covariance=track.uncertainty+_covariance(detection)+uncertainty_floor**2*np.eye(2)
    return float(target @ np.linalg.solve(covariance,target))


def association(scout,settings):
    space=float_value(settings.get("link_distance_px",.60),"Spatial association reach",.08,5.)
    floor=float_value(settings.get("identity_floor_px",.10),"Residual physical motion assumption",.005,2.)
    maximum_clock=float_value(settings.get("link_dark_s",.70),"Maximum intervening dark time",.001,100.)
    maximum_frame=int_value(settings.get("link_gap_frames",24),"Maximum frame distance without a clock",1,120)
    confidence=float_value(settings.get("identity_score",12.),"Maximum position score",.2,100.)
    items=[]
    for frame,detections in zip(scout.frames,scout.events_by_frame):
        if not detections:
            continue
        eligible=[row for row in items if _available(row,frame,detections[0].seconds,maximum_clock,maximum_frame)]
        if eligible:
            distance=np.array([[_position_cost(track,event,floor,space) for event in detections] for track in eligible])
            distance[distance>confidence]=1e6
            chosen=linear_sum_assignment(distance)
            assignments={int(j):eligible[int(i)] for i,j in zip(*chosen) if distance[i,j]<1e6}
        else:
            assignments={}
        for key,event in enumerate(detections):
            chosen=assignments.get(key)
            if chosen is None:
                chosen=Track(len(items)+1)
                items.append(chosen)
            chosen.append(event)
    return tuple(items)


def pixel_grid(shape,oversample):
    return (shape[0]*oversample,shape[1]*oversample)


def _splat(grid,x,y,value):
    xi,yi=int(np.floor(x)),int(np.floor(y))
    fx,fy=x-xi,y-yi
    h,w=grid.shape
    for row,col,weight in ((yi,xi,(1-fx)*(1-fy)),(yi+1,xi,(1-fx)*fy),
                           (yi,xi+1,fx*(1-fy)),(yi+1,xi+1,fx*fy)):
        if 0<=row<h and 0<=col<w:
            grid[row,col]+=value*weight


def events_map(shape,events,oversample=2,weighting="events"):
    pixels=np.zeros(pixel_grid(shape,oversample))
    for event in events:
        weight=event.amplitude if weighting=="signal" else 1.
        _splat(pixels,event.x*oversample,event.y*oversample,weight)
    return pixels


def identity_map(shape,tracks,oversample):
    pixels=np.zeros(pixel_grid(shape,oversample))
    for track in tracks:
        point=track.position
        _splat(pixels,point[0]*oversample,point[1]*oversample,1.)
    return gaussian_filter(pixels,sigma=max(.45,.24*oversample))


def _segments(times,cadence):
    if not times:
        return []
    groups=[[times[0]]]
    for earlier,later in zip(times,times[1:]):
        if later[0]-earlier[0]<=cadence:
            groups[-1].append(later)
        else:
            groups.append([later])
    return [{"first_index":segment[0][0],"last_index":segment[-1][0],"first_time_s":segment[0][1],
             "last_time_s":segment[-1][1],"visible_frames":len(segment)} for segment in groups]


def public_track(track,pitch):
    position=track.position
    covariance=track.uncertainty
    native_frame=[row.public(pitch) for row in track.detections]
    return {"identity":track.number,"events":len(native_frame),"x_px":float(position[0]),"y_px":float(position[1]),
            "x_nm":float(position[0]*pitch) if pitch is not None else None,
            "y_nm":float(position[1]*pitch) if pitch is not None else None,
            "precision_x_px":float(np.sqrt(covariance[0,0])),"precision_y_px":float(np.sqrt(covariance[1,1])),
            "first_frame_index":track.detections[0].frame,"last_frame_index":track.last.frame,
            "on_segments":_segments([(row.frame,row.seconds) for row in track.detections],1),
            "observations":native_frame}


def long_table(tracks,pitch,cap=12000):
    rows=[]
    for track in tracks:
        for item in track.detections:
            rows.append({"identity":track.number,**item.public(pitch)})
            if len(rows)>=cap:
                return rows
    return rows


def _nearest_pairs(a,b,limit):
    if not a or not b:
        return [],len(a),len(b)
    p=np.array([t.position for t in a])
    q=np.array([t.position for t in b])
    distance=np.linalg.norm(p[:,None,:]-q[None,:,:],axis=2)
    tries=linear_sum_assignment(np.where(distance<=limit,distance,1e6))
    rows=[]
    for left,right in zip(*tries):
        x=distance[left,right]
        if x<=limit:
            rows.append({"first_identity":a[left].number,"later_identity":b[right].number,
                         "coordinate_distance_px":float(x)})
    return rows,len(a)-len(rows),len(b)-len(rows)


def compare_return(primary,later,settings):
    limit=float_value(settings.get("return_distance_px",.55),"Maximum qualified independent return offset",.10,5.)
    rows,older,remaining=_nearest_pairs(primary,later,limit)
    return {"matched_stationary_hypotheses":rows,"unmatched_first":older,"unmatched_return":remaining,
            "return_dx_max_px":limit,"a_return_preserves_identity_only_when_position_matches":True}


def scout_summary(scout):
    return {"sampled_original_indices":list(scout.frames),"localizations":len(scout.events),
            "frame_locations":[{"frame_index":index,"events":len(row)} for index,row in zip(scout.frames,scout.events_by_frame)],
            "unrelated_marks_or_lost_support":list(scout.no_reference),"unqualified_position_windows":scout.rejected,
            "using_independent_stationary_marks":scout.transferred}
