"""Independent optical return qualification on calibrated spatial-frequency support."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .detector import calibrate
from .events import events_map,sample
from .geometry import Box
from .native import InputError,float_value,int_value


@dataclass(frozen=True)
class Ring:
    index: int
    frequency: float
    samples: int
    correlation: float | None
    powers: tuple

    def public(self):
        return {"ring_index":self.index,"frequency_cycles_per_unit":self.frequency,"independent_pairs":self.samples,
                "correlation":self.correlation,"power_visit_a":self.powers[0],"power_visit_b":self.powers[1]}


@dataclass(frozen=True)
class SpatialRecord:
    first: np.ndarray
    repeat: np.ndarray
    log_cross: np.ndarray
    log_auto: np.ndarray
    correlation: np.ndarray
    chart: dict


def _window(image):
    h,w=image.shape
    wy=np.hanning(h)
    wx=np.hanning(w)
    field=np.outer(wy,wx)
    average=np.sum(field*image)/np.sum(field)
    return (image-average)*field


def _frequency_grid(shape,increment):
    h,w=shape
    dy=np.fft.fftfreq(h,increment)
    dx=np.fft.fftfreq(w,increment)
    mx,my=np.meshgrid(dx,dy)
    nyquist=1/(2*increment)
    spectral_width=max(abs(dx[1]),abs(dy[1]))
    radius=np.hypot(mx,my)
    ring=np.floor(radius/spectral_width).astype(int)
    # Count conjugate real-image pairs once.
    independent=(my>0)|((my==0)&(mx>0))
    up_to=(radius<=nyquist)&(ring>0)
    return radius,ring,independent & up_to,spectral_width


def _rings(first,second,spacing,least_pairs):
    a=np.fft.fft2(_window(first))
    b=np.fft.fft2(_window(second))
    radius,index,valid,step=_frequency_grid(a.shape,spacing)
    cross=np.real(a*np.conjugate(b))
    ap=np.abs(a)**2
    bp=np.abs(b)**2
    record=[]
    layer=np.full(a.shape,np.nan)
    for group in range(1,int(index[valid].max())+1):
        choice=(index==group)&valid
        count=int(choice.sum())
        if count==0:
            continue
        power_first=float(ap[choice].sum())
        power_second=float(bp[choice].sum())
        base=np.sqrt(power_first*power_second)
        correlation=float(np.clip(cross[choice].sum()/base,-1,1)) if count>=least_pairs and base>1e-10 else None
        if correlation is not None:
            layer[index==group]=correlation
        record.append(Ring(group,float(np.median(radius[choice])),count,correlation,(power_first,power_second)))
    return tuple(record),cross,(ap+bp)/2,layer,step


def _contiguous_resolution(rings,threshold,consecutive):
    positive=None
    outline=None
    num_high=0
    pending=0
    for group in rings:
        if group.correlation is None:
            positive=None
            outline=None
            num_high=0
            pending=0
            continue
        frequency=group.frequency
        corr=group.correlation
        if corr>=threshold:
            num_high+=1
            positive=(frequency,corr)
            outline=None
            pending=0
            continue
        if positive is None or num_high<2:
            continue
        if not pending:
            outline=(frequency,corr)
        pending+=1
        if pending>=consecutive:
            left,up=positive
            right,down=outline
            crossing=left+(right-left)*(up-threshold)/(up-down) if up>down else right
            return {"cutoff_frequency_cycles_per_unit":crossing,"estimated_resolution":1/crossing,
                    "supported_low_frequency_rings":num_high,"resolution_status":"independent crossing"}
    usable=[group.frequency for group in rings if group.correlation is not None]
    return {"cutoff_frequency_cycles_per_unit":None,"estimated_resolution":None,
            "supported_low_frequency_rings":num_high,
            "highest_available_frequency_cycles_per_unit":max(usable) if usable else None,
            "resolution_status":"no qualified independent crossing"}


def _project_profile(image,direction):
    angle=np.deg2rad(direction)
    y,x=np.indices(image.shape)
    orientation=np.cos(angle)*x+np.sin(angle)*y
    origin=float(orientation.min())
    coordinates=np.rint(orientation-origin).astype(int)
    profile=np.bincount(coordinates.ravel(),weights=image.ravel())
    return gaussian_filter1d(profile,.65,mode="nearest")


def _ruler_read(image,physical_pitch,direction,spacing):
    projected=_project_profile(image,direction)
    y=projected-np.mean(projected)
    width=len(y)
    curve=np.correlate(y,y,mode="full")[width-1:]
    if curve[0]<=1e-8:
        return {"estimated_pitch":None,"status":"no supported periodic signal"}
    curve/=curve[0]
    expected=physical_pitch/spacing
    peaks=find_peaks(curve)[0]
    possible=[p for p in peaks if .72*expected<=p<=1.28*expected]
    if not possible:
        return {"estimated_pitch":None,"status":"no reference-range periodic peak"}
    choice=max(possible,key=lambda j:curve[j])
    denominator=curve[choice-1]-2*curve[choice]+curve[choice+1]
    correction=.5*(curve[choice-1]-curve[choice+1])/denominator if abs(denominator)>1e-10 else 0.
    value=(choice+np.clip(correction,-.5,.5))*spacing
    return {"estimated_pitch":float(value),"status":"independently measured periodic peak",
            "relative_pitch_error":float((value-physical_pitch)/physical_pitch),"peak_correlation":float(curve[choice])}


def _ruler_report(primary,repeat,one,two,spacing):
    left=primary.info.get("ruler")
    right=repeat.info.get("ruler")
    if left is None or right is None or primary.pitch is None:
        return None
    if not np.isclose(left["pitch_nm"],right["pitch_nm"]):
        raise InputError("The original ruler visits do not declare the same independent spacing.")
    direction=left.get("axis_degrees",0.)
    if not np.isclose(direction,right.get("axis_degrees",0.)):
        raise InputError("The original ruler visits use different detector directions.")
    known=left["pitch_nm"]
    return {"known_pitch_nm":known,"native_axis_degrees":direction,
            "first_visit":_ruler_read(one,known,direction,spacing),
            "repeat_visit":_ruler_read(two,known,direction,spacing)}


def _roi(capture,options,scale):
    select=Box.parse(options.get("spatial_roi"),capture.shape)
    if min(select.right-select.left,select.bottom-select.top)<12:
        raise InputError("The independent spatial check needs at least 12 native pixels in both directions.")
    return (slice(select.top*scale,select.bottom*scale),slice(select.left*scale,select.right*scale)),select


def qualify(original,repeat,original_detector,settings):
    if repeat is None or original.input_hash==repeat.input_hash:
        raise InputError("Select a separate optical return with independent detector bytes.")
    if original.shape!=repeat.shape or original.pitch!=repeat.pitch:
        raise InputError("Independent Fourier comparison requires the same image grid and calibrated unit.")
    known_first=original.info.get("field_id")
    known_later=repeat.info.get("field_id")
    if known_first is not None and known_later is not None and known_first!=known_later:
        raise InputError("The two observations record different optical fields.")
    detector=calibrate(repeat,settings)
    early=sample(original,original_detector,settings)
    late=sample(repeat,detector,settings)
    if min(len(early.events),len(late.events))<20:
        raise InputError("Both original visits need at least 20 qualified point events.")
    sampling=int_value(settings.get("oversample",3),"Output oversampling",1,6)
    least=int_value(settings.get("minimum_ring_pairs",5),"Actual half-plane pairs per shell",3,80)
    horizon=int_value(settings.get("resolution_consecutive_below",2),"Consecutive below-threshold rings",1,6)
    threshold=float_value(settings.get("frc_threshold",1/7),"Independent ring threshold",.02,.95)
    roi,box=_roi(original,settings,sampling)
    a=events_map(original.shape,early.events,sampling)[roi]
    b=events_map(repeat.shape,late.events,sampling)[roi]
    if min(a.sum(),b.sum())<15:
        raise InputError("The selected common image region has too few supported point events.")
    step=(original.pitch or 1.)/sampling
    stats,cross,auto,ring,df=_rings(a,b,step,least)
    limits=_contiguous_resolution(stats,threshold,horizon)
    ruler=_ruler_report(original,repeat,a,b,step)
    chart={"coordinate_unit":"nm" if original.pitch else "native px",
           "ring_interval_cycles_per_unit":df,"threshold":threshold,"minimum_pairs":least,
           "detector_roi_ltrb":box.as_list(),"grid_pitch":step,"first_events_in_view":float(a.sum()),
           "repeat_events_in_view":float(b.sum()),"first_source":original.input_hash,"repeat_source":repeat.input_hash,
           "first_frames_kept":list(early.frames),"repeat_frames_kept":list(late.frames),
           "independent_rings":[row.public() for row in stats],"independent_ruler":ruler,**limits}
    shift=np.fft.fftshift
    return SpatialRecord(a,b,shift(np.sign(cross)*np.log1p(np.abs(cross))),shift(np.log1p(auto)),shift(ring),chart)
