"""Connect strong measured texture edges while retaining direction evidence."""

import numpy as np
from scipy.ndimage import binary_dilation, label, maximum_filter, sobel

from .colour import local_average, luminance_from_frame
from .cover import summaries
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


def directional_nonmax(data, angle):
    rounded_sector=np.round((angle%180)/45).astype(int)%4
    neighbors=((0,1),(1,1),(1,0),(1,-1))
    take=np.zeros_like(data,dtype=bool)
    for code,(dy,dx) in enumerate(neighbors):
        prior=np.roll(np.roll(data,dy,axis=0),dx,axis=1)
        after=np.roll(np.roll(data,-dy,axis=0),-dx,axis=1)
        pick=(rounded_sector==code)&(data>=prior)&(data>=after)
        take |= pick
    take[[0,-1],:]=False
    take[:,[0,-1]]=False
    return take


def source_edges(frame,params):
    sigma=value_range(params.get("smoothing",1.2),"Measured edge smoothing",.55,11)
    source,support=luminance_from_frame(frame)
    low,fit=local_average(source,support,sigma,.85)
    dy=sobel(low,axis=0,mode="nearest")/8
    dx=sobel(low,axis=1,mode="nearest")/8
    valid=fit & support
    strength=np.hypot(dx,dy)
    angle=np.degrees(np.arctan2(dy,dx))%180
    peak=directional_nonmax(strength,angle)&valid
    return strength,angle,peak,valid


def measured_edge_network(frame,params):
    polygon,selected=read_polygon(params.get("points"),frame.shape)
    field,direction,peak,supported=source_edges(frame,params)
    strength_min=value_range(params.get("strong_edge",.082),"Strong edge floor",.002,.98)
    following=value_range(params.get("near_edge",.026),"Neighbour edge floor",.001,.98)
    if following>=strength_min:
        raise InputError("The neighbour floor should be below the strong-edge floor.")
    checked=selected&supported
    group=checked&peak&(field>=following)
    high=checked&peak&(field>=strength_min)
    connected,total=label(group,np.ones((3,3),dtype=bool))
    accepted=np.unique(connected[high])
    allowed=group&np.isin(connected,accepted)
    channels=connected*allowed
    minimum=integer(params.get("min_pixels",3),"Minimum measured segment pixels",1,2000)
    rows=summaries(channels,field,frame.metadata.mm_per_pixel,minimum)
    for row in rows:
        component=channels==row["patch"]
        vec=np.mean(np.exp(2j*np.radians(direction[component])))
        row["edge_normal_degrees"]=rounded(np.degrees(np.angle(vec))/2%180,3) if abs(vec)>.03 else None
        row["direction_agreement"]=rounded(abs(vec),5)
    return {
        "title":"Connected image edges","annotation":polygon.tolist(),
        "statistics":{"usable_pixels":int(checked.sum()),"strong_edges":int(high.sum()),"joined_pixels":int(allowed.sum()),
            "lower_gate_components":int(total),"components_reaching_strong":len(accepted)},
        "segments":rows,
        "legend":"Thin edge evidence follows an actual measured strong edge. Areas without qualified optical support remain unclassified.",
    }, {"main":np.where(checked,field,np.nan),"support":checked,"edge":allowed,"edge_direction":direction}


def survey_distinctness(frame,params):
    polygon,selected=read_polygon(params.get("points"),frame.shape)
    strong=value_range(params.get("strong",.05),"Minimum landmark texture",.001,.9)
    footprint=integer(params.get("footprint_px",9),"Landmark spacing in pixels",3,45)
    field,direction,peak,supported=source_edges(frame,params)
    active=selected&supported
    py=field*np.abs(np.sin(np.radians(direction)))
    px=field*np.abs(np.cos(np.radians(direction)))
    qx,vx=local_average(px,active,footprint/4,.63)
    qy,vy=local_average(py,active,footprint/4,.63)
    spread=np.sqrt(qx*qy)
    peaks=(spread==maximum_filter(spread,size=footprint)) & vx & vy & active & (spread>=strong)
    positions=np.argwhere(peaks)
    strengths=sorted(((float(spread[y,x]),int(x),int(y)) for y,x in positions),reverse=True)[:48]
    return {
        "title":"Section landmark density","annotation":polygon.tolist(),
        "statistics":{"readable_area_px":int(active.sum()),"indicated_landmarks":int(peaks.sum()),
                      "footprint_px":footprint},
        "candidates":[{"position":[x,y],"intersection_strength":rounded(power,5)} for power,x,y in strengths],
        "legend":"Sites with measured contrast in both image directions provide the strongest landmarks.",
    }, {"main":np.where(active,spread,np.nan),"support":active,"selection":peaks}
