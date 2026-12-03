"""Reproducible teaching detector observations of fixed inert light sources."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import erf

from .native import InputError,build_capture

WIDTH=68
HEIGHT=54
PITCH=105.
GAIN=1.28
READ_NOISE=1.9
X,Y=np.meshgrid(np.arange(WIDTH),np.arange(HEIGHT))
ANCHORS=np.array([[8.2,7.6],[59.5,8.8],[8.8,45.5],[57.9,43.8],[34.2,27.1],[44.3,14.2]])
BOW_ANCHORS=np.array([[8.2,7.6],[59.5,8.8],[8.8,45.5],[57.9,43.8],
                      [20.2,19.1],[28.3,35.7],[42.1,12.3],[47.4,36.8],[39.2,27.8]])

@dataclass(frozen=True)
class Scene:
    key: str
    title: str
    seed: int
    frame_count: int=54
    cadence: float=.035
    mark_warp: float=.10
    dense: bool=False
    axial: bool=False
    ruler: bool=False
    probability: float=.27
    native_start: int=12000
    field_curvature_nm: float=0.
    focal_plane_bow: float=0.


SCENES={entry.key:entry for entry in (
    Scene("reference","Sparse film · reference visit",101),
    Scene("return","Sparse film · independent slower visit",137,55,.064,.15,probability=.18,native_start=48000),
    Scene("crowded","Close pair · shared exposure and mask",233,48,.031,.08,dense=True,native_start=21000),
    Scene("local-drift","Fixed landmarks · masked affine motion",289,56,.038,.48,native_start=29000),
    Scene("local-bow","Fixed landmarks · non-affine focal-plane return",293,58,.038,.25,
          native_start=31000,focal_plane_bow=1.30),
    Scene("axial","Depth array · independent PSF sweep",317,51,.037,.10,axial=True,native_start=34000),
    Scene("axial-return","Depth array · curved optical return",347,52,.039,.15,axial=True,
          native_start=37000,field_curvature_nm=125.),
    Scene("ruler-a","Ruler pattern · first optical visit",373,68,.041,.09,ruler=True,native_start=50100),
    Scene("ruler-b","Ruler pattern · independent optical visit",419,67,.046,.17,ruler=True,probability=.23,native_start=52200),
)}


def public_scenes():
    return [{"id":value.key,"title":value.title,"kind":"Procedural teaching observation"} for value in SCENES.values()]


def source_sigma(z):
    scale=500.
    return float(1.05*np.sqrt(1+((z-180)/scale)**2)),float(1.10*np.sqrt(1+((z+150)/scale)**2))


def target_point(x,y,z,energy,curvature=0.):
    lateral=((x-WIDTH/2)/26.)**2 + ((y-HEIGHT/2)/22.)**2
    sx,sy=source_sigma(z+curvature*lateral)
    bound=np.sqrt(2.)
    gx=.5*(erf((X+.5-x)/(bound*sx))-erf((X-.5-x)/(bound*sx)))
    gy=.5*(erf((Y+.5-y)/(bound*sy))-erf((Y-.5-y)/(bound*sy)))
    return energy*gx*gy


def detector_fixture(seed):
    rand=np.random.default_rng(seed)
    gain_field=1+.06*np.sin(X/12)-.045*np.cos(Y/9)+rand.normal(0,.012,X.shape)
    offset=94.+1.4*np.cos(X/8)+1.2*np.sin(Y/4)
    offset[5,31]+=18.
    offset[17,58]+=25.
    return gain_field,offset


def read_detector(rand,incident,response,offset):
    shot=rand.poisson(np.clip(incident*response,0,40_000))
    return np.rint(np.clip(offset+(shot+rand.normal(0,READ_NOISE,shot.shape))/GAIN,0,65535)).astype(np.uint16)


def make_support(count,affected=None):
    planes=np.ones((count,HEIGHT,WIDTH),dtype=bool)
    planes[:,5,31]=False
    planes[:,17,58]=False
    if affected is not None:
        affected(planes)
    return planes


def detector_references(rand,response,offset):
    dark=np.stack([read_detector(rand,np.zeros(X.shape),response,offset) for _ in range(12)])
    levels=np.repeat([16.,40.,92.,200.,380.,740.],4)
    flat=np.stack([read_detector(rand,np.full(X.shape,level),response,offset) for level in levels])
    return {"dark":dark,"dark_support":make_support(len(dark)),"flat":flat,
            "flat_support":make_support(len(flat)),"flat_level":levels}


def _ruler_positions():
    points=[]
    for row in (12.3,17.4,23.6,29.8,36.0,42.1):
        for column in np.arange(12.8,56.1,4.25):
            points.append((column,row+0.17*np.sin(column/8),0.))
    return np.asarray(points)


def site_positions(scene):
    if scene.ruler:
        return _ruler_positions()
    sites=np.array([[14.25,11.62,0.],[24.88,12.43,0.],[42.33,10.73,0.],
                    [52.83,19.21,0.],[21.45,21.31,0.],[34.47,20.53,0.],
                    [12.62,30.81,0.],[23.37,37.72,0.],[35.41,32.6,0.],
                    [46.62,31.07,0.],[55.71,38.73,0.],[39.22,42.82,0.]])
    if scene.axial:
        sites[:,2]=[-340,-270,-190,-110,-55,22,75,130,170,230,290,350]
    if scene.dense:
        sites=np.concatenate(([[30.3,26.1,0.],[32.5,26.47,0.]],sites))
    return sites


def move(scene,sites,frame):
    sec=frame*scene.cadence
    t=frame/max(scene.frame_count-1,1)
    shifted=np.array(sites,dtype=float,copy=True)
    dx=.42*np.sin(1.8*sec)+.34*t
    dy=.20*np.sin(2.4*sec)-.34*t
    a=scene.mark_warp*np.sin(1.48*sec)
    x,y=shifted[:,0].copy(),shifted[:,1].copy()
    shifted[:,0]+=dx+a*(x-WIDTH/2)/15
    shifted[:,1]+=dy-.58*a*(y-HEIGHT/2)/13+.12*t*(x-WIDTH/2)/20
    if scene.focal_plane_bow:
        curved_x=(x-39.0)/11.
        curved_y=(y-28.0)/9.5
        amplitude=scene.focal_plane_bow*np.sin(1.55*sec)
        local=amplitude*np.exp(-(curved_x**2+curved_y**2))
        shifted[:,0]+=local*(1.-.17*curved_y)
        shifted[:,1]+=local*(-.43+.19*curved_x)
    return shifted


def exposure_state(rand,scene,sites):
    states=np.zeros((scene.frame_count,len(sites)),dtype=bool)
    previous=np.zeros(len(sites),dtype=bool)
    for frame in range(scene.frame_count):
        independent=rand.random(len(sites))
        previous=(previous&(independent<.42)) | (~previous&(independent<scene.probability))
        states[frame]=previous
    if scene.dense:
        states[:5,:2]=[[True,True],[True,False],[False,True],[False,False],[True,True]]
    if not scene.ruler:
        states[0,2:6]=True
    return states


def measure_camera(rand,scene,response,offset):
    sites=site_positions(scene)
    states=exposure_state(rand,scene,sites)
    frames=[]
    background=12.+1.7*np.sin(X/12)+1.1*np.sin(Y/7)
    for index,lit in enumerate(states):
        rendered=background.copy()
        points=move(scene,sites,index)
        for count,(x,y,z) in enumerate(points):
            if not lit[count]:
                continue
            energy=1700.+260*rand.random() if scene.dense and count<2 else 900.+1150*rand.random()
            rendered+=target_point(x,y,z,energy,scene.field_curvature_nm)
        frames.append(read_detector(rand,rendered,response,offset))
    def obstruction(mask):
        mask[19:23,36:42,48:62]=False
        if scene.dense:
            mask[6:10,19:21,29:35]=False
        if scene.axial:
            mask[21:26,7:14,40:45]=False
        if scene.focal_plane_bow:
            mask[22:28,22:31,27:33]=False
            mask[36:39,30:38,44:51]=False
    seconds=np.arange(scene.frame_count)*scene.cadence+.03
    counters=np.arange(scene.frame_count)+scene.native_start
    return {"camera":np.stack(frames),"camera_support":make_support(len(frames),obstruction),
            "camera_clock":np.column_stack([counters,seconds])}


def measure_psf(rand,response,offset,scene):
    locations=((23.12,20.36),(32.6,25.13),(46.55,33.23),(17.8,36.35))
    training=np.arange(-430,431,86)
    held_out=(-375.,-145.,55.,285.)
    records=[]
    frames=[]
    for index,(z,verify) in enumerate([(z,0) for z in training]+[(z,1) for z in held_out]):
        x,y=locations[index%len(locations)]
        body=8.7+target_point(x,y,z,6000.-40*index,scene.field_curvature_nm)
        frames.append(read_detector(rand,body,response,offset))
        records.append((x,y,z,verify))
    return {"calibration":np.stack(frames),"calibration_support":make_support(len(frames)),
            "calibration_sites":np.asarray(records)}


def measure_fiducials(rand,scene,response,offset,camera_clock):
    cadence=sorted(set(range(0,scene.frame_count,3))|{scene.frame_count-1})
    frames=[]
    marks=BOW_ANCHORS if scene.focal_plane_bow else ANCHORS
    for frame in cadence:
        field=np.full(X.shape,10.)
        pts=move(scene,marks,frame)
        for i,(x,y) in enumerate(pts):
            field+=target_point(x,y,0.,3800+320*i,scene.field_curvature_nm)
        frames.append(read_detector(rand,field,response,offset))
    def obstruction(mask):
        if scene.key=="local-drift":
            mask[4:11,4:13,4:14]=False
            mask[7:14,40:49,53:65]=False
        if scene.focal_plane_bow:
            mask[7:13,4:13,4:14]=False
            mask[15:19,42:52,4:14]=False
    return {"fiducials":np.stack(frames),"fiducial_support":make_support(len(frames),obstruction),
            "fiducial_clock":camera_clock[cadence],"fiducial_sites":marks.copy()}


@lru_cache(maxsize=4)
def capture_bytes(key):
    if key not in SCENES:
        raise InputError("Choose a supported synthetic optical observation.")
    scene=SCENES[key]
    rand=np.random.default_rng(scene.seed)
    response,offset=detector_fixture(scene.seed+4000)
    camera=measure_camera(rand,scene,response,offset)
    fields=camera | detector_references(rand,response,offset)
    fields.update(measure_psf(rand,response,offset,scene))
    fields.update(measure_fiducials(rand,scene,response,offset,camera["camera_clock"]))
    group="reference-film" if scene.key in ("reference","return") else "optical-ruler" if scene.ruler else "depth-array" if scene.axial else scene.key
    meta={"title":scene.title,"provenance":"Procedural teaching observation","field_id":group,
          "instrument":"Numerical camera observing fixed inert optical points",
          "sensor":{"object_pitch_nm":PITCH,"detector_pitch_um":6.5,"gain_e_per_adu":GAIN,
                    "ceiling_adu":65535,"read_noise_e":READ_NOISE,"offset_adu":94.,
                    "exposure_ms":1000*scene.cadence*.82},
          "source_note":"Program-generated 16-bit detector frames with independent random draws for scene, dark, flats, PSF and stationary marks. Finite shutter duration, measured-style counters, independent masks and scale are part of the teaching observation."}
    if scene.field_curvature_nm:
        meta["source_note"]+=" This independent optical return simulates a curved focal surface across the field."
    if scene.focal_plane_bow:
        meta["source_note"]+=" A local lateral bow varies in time. The field is measured by separate fixed-mark exposures with an independent position witness."
    if scene.ruler:
        meta["ruler"]={"pitch_nm":4.25*PITCH,"axis_degrees":0.}
    return build_capture(meta,fields)
