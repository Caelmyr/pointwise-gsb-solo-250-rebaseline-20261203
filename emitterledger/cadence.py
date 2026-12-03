"""Interval-censored activity evidence from genuinely sampled exposures."""

from dataclasses import dataclass

import numpy as np

from .events import association,sample
from .native import InputError,float_value,int_value


@dataclass(frozen=True)
class DarkInterval:
    identity: int
    start_frame: int
    stop_frame: int
    lower_s: float
    upper_s: float | None
    known_dark: int
    last_observation_missing: bool

    def public(self):
        return {"identity":self.identity,"first_native_index":self.start_frame,"last_native_index":self.stop_frame,
                "supported_dark_lower_s":self.lower_s,"possible_interval_upper_s":self.upper_s,
                "read_absent_frames":self.known_dark,"censored_by_capture_end":self.last_observation_missing}


@dataclass(frozen=True)
class ExposureGrid:
    clock: np.ndarray
    admitted: np.ndarray
    margin: float
    status: str

    @property
    def median_spacing(self):
        return float(np.median(np.diff(self.clock)))


def _time_scope(capture,scout):
    native=capture.array("camera_clock")
    if native is None:
        raise InputError("Timing qualification needs original measured exposure times.")
    if len(native)<3:
        raise InputError("A time observation needs at least three recorded frames.")
    values=native[:,1]
    active=np.zeros(len(values),dtype=bool)
    active[list(scout.frames)]=True
    for row in scout.no_reference:
        active[row["index"]]=False
    spacing=np.diff(values)
    width=capture.sensor.get("exposure_ms")
    if width is None:
        return ExposureGrid(values,active,0.,"Time from original exposure centres")
    shutter=width/1000.
    if shutter>np.min(spacing)*1.02:
        return ExposureGrid(values,active,0.,"Frame centres overlap relative to stated shutter duration")
    return ExposureGrid(values,active,shutter/2.,"Original centres and supplied shutter duration")


def _time_interval(track,a,b,grid):
    found=np.arange(a+1,b)
    missed=found[grid.admitted[found]]
    if not len(missed):
        return None
    # An unobserved interval never adds measured dark time.
    contiguous=np.split(missed,np.flatnonzero(np.diff(missed)!=1)+1)
    lower=max(max(float(grid.clock[block[-1]]-grid.clock[block[0]]-2*grid.margin),0)
              for block in contiguous)
    upper=float(grid.clock[b]-grid.clock[a]+2*grid.margin)
    return DarkInterval(track.number,a,b,lower,upper,len(missed),False)


def _last_interval(track,grid):
    a=track.last.frame
    is_retained=np.flatnonzero(grid.admitted)
    if not len(is_retained) or is_retained[-1]<=a+1:
        return None
    last=int(is_retained[-1])
    observed=np.flatnonzero(grid.admitted[a+1:last+1])+a+1
    groups=np.split(observed,np.flatnonzero(np.diff(observed)!=1)+1)
    lower=max(max(float(grid.clock[block[-1]]-grid.clock[block[0]]-2*grid.margin),0)
              for block in groups)
    return DarkInterval(track.number,a,last,lower,None,len(observed),True)


def intervals(tracks,grid):
    available=[]
    for track in tracks:
        original=[value.frame for value in track.detections]
        for a,b in zip(original,original[1:]):
            item=_time_interval(track,a,b,grid)
            if item is not None:
                available.append(item)
        trailing=_last_interval(track,grid)
        if trailing is not None:
            available.append(trailing)
    return tuple(available)


def certainty(items,ages):
    low=[]
    high=[]
    determined=[]
    for time in ages:
        lasted=sum(row.lower_s>=time for row in items)
        ended=sum(row.upper_s is not None and row.upper_s<time for row in items)
        unknown=len(items)-lasted-ended
        size=max(len(items),1)
        low.append(lasted/size)
        high.append((lasted+unknown)/size)
        determined.append(lasted+ended)
    return np.asarray(low),np.asarray(high),determined


def observed_grid(tracks,grid,limit):
    values=np.full((max(1,min(limit,len(tracks))),len(grid.clock)),np.nan)
    for column,item in enumerate(tracks[:limit]):
        values[column,grid.admitted]=0.
        values[column,[row.frame for row in item.detections]]=1.
    return values


def analyse(capture,detector,settings):
    scout=sample(capture,detector,settings)
    records=association(scout,settings)
    grid=_time_scope(capture,scout)
    required=int_value(settings.get("minimum_reobservations",3),"Minimum recorded events for an interval",2,50)
    retained=tuple(row for row in records if len(row.detections)>=required)
    if not retained:
        raise InputError("No stationary point can support the requested activity sample.")
    spans=intervals(retained,grid)
    if not spans:
        raise InputError("The original visits do not bound any observed dark intervals.")
    longest=max((one.upper_s or one.lower_s for one in spans))
    maximum=float_value(settings.get("time_horizon_s",min(max(grid.median_spacing,longest),50.)),
                        "Review time horizon",.001,200.)
    steps=int_value(settings.get("time_bins",72),"Review time slices",8,400)
    ages=np.linspace(0,maximum,steps)
    certain,possible,determined=certainty(spans,ages)
    grid_mask=observed_grid(retained,grid,72)
    rows=[]
    for record in retained:
        original=np.asarray([one.frame for one in record.detections])
        start=int(original[0])
        end=int(original[-1])
        read=np.count_nonzero(grid.admitted[start:end+1])
        rows.append({"identity":record.number,"recorded_current_duty":len(original)/read,
                     "support_frames_between_observed_endpoints":int(read),
                     "first_detected_time_s":float(grid.clock[start]),"last_detected_time_s":float(grid.clock[end]),
                     "stationary_x_px":float(record.position[0]),"stationary_y_px":float(record.position[1])})
    return grid_mask,np.vstack([certain,possible]),{
        "time_basis":grid.status,"active_exposure_samples":int(grid.admitted.sum()),
        "median_original_interval_s":grid.median_spacing,"supported_intervals":len(spans),
        "dark_interval_bounds":[row.public() for row in spans[:3000]],
        "admitted_provisional_sites":len(retained),"per_site_activity":rows[:500],
        "survival_bounds":{"time_s":ages.tolist(),"guaranteed_fraction":certain.tolist(),
                           "possible_fraction":possible.tolist(),"determinate_intervals":determined},
        "right_censored_intervals":sum(one.last_observation_missing for one in spans),
        "interpretation":"Fractional bounds describe optical event gaps in observed frames with the selected position-link assumptions."}
