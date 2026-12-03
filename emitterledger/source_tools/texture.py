"""Original relief surface, directional wavelets and local texture evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, sobel

from .colour import centre_spread, local_average, luminance_from_frame
from .cover import summaries
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


def _samples(plane, valid, radius):
    signed, integrity = local_average(plane, valid, radius)
    sum2, squared_support = local_average(plane * plane, valid, radius)
    return np.sqrt(np.maximum(sum2 - signed ** 2, 0)), integrity & squared_support


def surface_roughness(frame, params):
    polygon, area = read_polygon(params.get("points"), frame.shape)
    plane, valid = luminance_from_frame(frame)
    size = value_range(params.get("radius", 2.4), "Texture footprint radius (px)", 0.7, 35)
    midpoint = value_range(params.get("rough_limit", .04), "Roughness limit", .001, .6)
    minimum = integer(params.get("minimum_pixels", 8), "Minimum patch size", 1, 50000)
    locally, supported = _samples(plane, valid, size)
    measured = area & valid & supported
    floor = np.count_nonzero(measured)
    rough = (locally >= midpoint) & measured
    from scipy.ndimage import label
    pieces, count = label(rough, structure=np.ones((3, 3), dtype=bool))
    rows = summaries(pieces, locally, frame.metadata.mm_per_pixel, minimum)
    return {
        "title":"Surface microtexture",
        "annotation":polygon.tolist(),
        "statistics":{
            "supported_pixels":int(floor),"coarse_pixels":int(rough.sum()),"coarse_patches":int(count),
            "texture_median":rounded(np.median(locally[measured]),5) if floor else None,
        },
        "patches":rows,
        "legend":"Texture is weighted local luminance variation among physically measured pixels.",
    }, {"main":np.where(measured,locally,np.nan),"support":measured,"ripple":rough}


def tensor(gx, gy, support, radius):
    a, av = local_average(gx**2, support, radius, .68)
    b, bv = local_average(gy**2, support, radius, .68)
    cross, cv = local_average(gx*gy, support, radius, .68)
    fit = av & bv & cv
    mag = a + b
    ratio = np.divide(np.hypot(a-b,2*cross),mag,out=np.zeros_like(mag),where=mag>1e-12)
    direction = (np.degrees(np.arctan2(2*cross,a-b))/2+90)%180
    return direction, ratio, fit, mag


def surface_direction(frame, params):
    polygon, outline = read_polygon(params.get("points"), frame.shape)
    field, valid = luminance_from_frame(frame)
    signal_size = value_range(params.get("pre_smooth",1.1),"Edge pre-smoothing",0.55,11.0)
    span = value_range(params.get("radius",4.5),"Direction support radius",1.0,25)
    threshold = value_range(params.get("confidence",.61),"Minimum orientation coherence",0,1)
    smooth, support = local_average(field, valid, signal_size,.84)
    gx = sobel(smooth,axis=1,mode="nearest")/8
    gy = sobel(smooth,axis=0,mode="nearest")/8
    direction, ratio, fitted, mag = tensor(gx,gy,valid & support,span)
    keep = outline & valid & fitted
    solid = keep & (ratio >= threshold) & (mag > .00005)
    raw = direction[solid]
    wrapped = np.mean(np.exp(2j*np.radians(raw))) if len(raw) else complex(np.nan)
    kind = rounded(np.degrees(np.angle(wrapped))/2 % 180) if abs(wrapped) > .025 else None
    bins, edges = np.histogram(raw,np.arange(0,181,15))
    rows = [
        {"start_degrees":int(a), "end_degrees":int(b),"pixels":int(n)}
        for a,b,n in zip(edges[:-1],edges[1:],bins,strict=True)
    ]
    return {
        "title":"Surface line texture direction",
        "annotation":polygon.tolist(),
        "statistics":{
            "orientation_degrees":kind,"agreement":rounded(abs(wrapped),4),
            "supported_pixels":int(keep.sum()),"directional_pixels":int(solid.sum()),
        },
        "angular_bands":rows,
        "legend":"Direction follows the visible ripple, in image coordinates modulo 180°.",
    }, {"main":np.where(keep,direction,np.nan),"support":keep,"ripple":solid,"coherence":ratio,"gradient_energy":mag}


@dataclass(frozen=True)
class Window:
    values: np.ndarray
    support: np.ndarray
    requested: int
    selected_pixels: int
    box: list


def trim_selected(field, selection, mask):
    ys, xs = np.where(selection)
    if not len(xs):
        raise InputError("Draw a nonempty analysis window with usable pixels.")
    left,right,top,bottom = int(xs.min()),int(xs.max())+1,int(ys.min()),int(ys.max())+1
    inner = (slice(top,bottom),slice(left,right))
    values, selected, usable = field[inner], selection[inner], mask[inner]
    good = selected & usable
    return Window(values,good,int(good.size),int(good.sum()),[left,top,right,bottom])


def spectral_input(window):
    values = window.values
    keep = window.support
    height,width = values.shape
    if min(height,width) < 12 or max(height,width) > 600:
        raise InputError("Choose a spectral region between 12 and 600 pixels along each dimension.")
    if window.selected_pixels < window.requested * .57:
        raise InputError("Wave spacing needs at least 57% measured support in its bounding region.")
    y,x = np.indices((height,width),dtype=float)
    xx = x/(width-1)-.5
    yy = y/(height-1)-.5
    design = np.column_stack([np.ones(int(keep.sum())),xx[keep],yy[keep]])
    coefficients, _, _, _ = np.linalg.lstsq(design,values[keep],rcond=None)
    plane = coefficients[0]+coefficients[1]*xx+coefficients[2]*yy
    return np.where(keep,values-plane,0)*np.hanning(height)[:,None]*np.hanning(width)[None,:]


def range_peaks(power, dx, dy, choices, low_f, high_f):
    rows, columns = power.shape
    ny,nx = np.meshgrid(dy,dx,indexing="ij")
    distance = np.hypot(nx,ny)
    good = (distance >= low_f) & (distance <= high_f) & ((ny > 1e-12) | ((np.abs(ny)<1e-12) & (nx>0)))
    is_max = power == maximum_filter(power,size=5,mode="wrap")
    peaks = np.argwhere(good & is_max)
    ranked = sorted([tuple(loc) for loc in peaks], key=lambda p: (-float(power[p]), p))
    hits=[]
    total = power[good].sum()
    for y,x in ranked[:choices]:
        d = distance[y,x]
        angle = (np.degrees(np.arctan2(ny[y,x],nx[y,x])) + 90) % 180
        hits.append({
            "cycles_per_pixel":rounded(d,6),"period_pixels":rounded(1/d,3),"direction_degrees":rounded(angle,2),
            "fraction":rounded(power[y,x]/total,6) if total else None,
        })
    return hits, float(total)


def ripple_spectrum(frame, params):
    polygon, area = read_polygon(params.get("points"),frame.shape)
    field, valid = luminance_from_frame(frame)
    crop = trim_selected(field,area,valid)
    min_scale = value_range(params.get("minimum_cycle_pixels",4),"Minimum spacing (px)",2,100)
    max_scale = value_range(params.get("maximum_cycle_pixels",50),"Maximum spacing (px)",3,350)
    if max_scale <= min_scale:
        raise InputError("The maximum wave spacing must exceed the minimum.")
    samples = spectral_input(crop)
    spectrum = np.fft.fft2(samples)
    magnitude = np.abs(spectrum)**2
    sy,sx = samples.shape
    picks, energy = range_peaks(magnitude,np.fft.fftfreq(sx),np.fft.fftfreq(sy),6,1/max_scale,1/min_scale)
    for row in picks:
        row["period_mm"] = rounded(row["period_pixels"] * frame.metadata.mm_per_pixel,5)
    valid_crop = area & valid
    return {
        "title":"Surface line texture spacing spectrum", "annotation":polygon.tolist(),
        "statistics":{
            "supported_pixels":crop.selected_pixels,"transform_energy":rounded(energy,5),
            "dominant_period_mm":picks[0]["period_mm"] if picks and energy > 1e-8 else None,
            "dominant_direction_degrees":picks[0]["direction_degrees"] if picks and energy > 1e-8 else None,
        },
        "peaks":picks, "window":crop.box,
        "legend":"A detrended window gives candidate image spacings. Reported values use the imported pixel scale.",
    }, {"main":np.where(valid_crop,field,np.nan),"support":valid_crop,"selection":area}


def edge_density(frame, params):
    polygon, selected = read_polygon(params.get("points"),frame.shape)
    radius = value_range(params.get("radius",2.5),"Contrast footprint",.6,20)
    floor = value_range(params.get("threshold",.07),"Minimum edge strength",.001,.85)
    field, valid = luminance_from_frame(frame)
    base, stay = local_average(field,valid,radius,.8)
    strength = np.hypot(sobel(base,axis=0,mode="nearest")/8,sobel(base,axis=1,mode="nearest")/8)
    keep = selected & valid & stay
    features = keep & (strength>floor)
    subset = strength[keep]
    return {
        "title":"Image edge density","annotation":polygon.tolist(),
        "statistics":{
            "supported_pixels":int(keep.sum()), "strong_edge_pixels":int(features.sum()),
            "edge_fraction":rounded(features.sum()/max(1,keep.sum()),5),
            "typical_edge":rounded(np.median(subset),5) if len(subset) else None,
        },
        "legend":"Gradient magnitude with smoothing over detector support.",
    }, {"main":np.where(keep,strength,np.nan),"support":keep,"edge":features}
