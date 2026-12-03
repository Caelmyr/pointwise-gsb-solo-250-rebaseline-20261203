"""Scientific image displays retain missingness and distinguish signed directions."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from .layers import Layer, Reason, mark
from .native import InputError, float_value

GRADIENTS = {
    "gray": ((13,19,31),(69,80,101),(152,166,190),(239,244,250)),
    "magnitude": ((16,16,38),(62,40,116),(168,69,127),(241,142,94),(255,226,162)),
    "diverging": ((13,105,144),(65,185,207),(224,237,242),(237,143,108),(163,46,80)),
    "sequential": ((16,22,38),(41,60,107),(73,112,155),(116,186,191),(216,244,218)),
    "phase": ((238,124,99),(225,196,104),(112,198,164),(90,166,222),
              (147,120,223),(201,97,158),(238,124,99)),
}
ZONE_COLORS = ((40,49,66),(104,156,208),(225,179,95),(106,205,177),
               (237,119,127),(179,149,234),(241,229,194))


def _interpolated(scaled, stops):
    stops = np.asarray(stops, dtype=float)
    flat = scaled.ravel()
    locations = np.linspace(0,1,len(stops))
    channels = [np.interp(flat,locations,stops[:,channel]) for channel in range(3)]
    pixels = np.column_stack(channels)
    return np.rint(pixels).astype(np.uint8).reshape(scaled.shape + (3,))


def _underlay(shape):
    row,column = np.indices(shape)
    alternate = ((row//3 + column//3) % 2).astype(np.uint8)
    return alternate[...,None]*np.array([10,10,14],dtype=np.uint8) + np.array([24,28,42],dtype=np.uint8)


def paint(layer, low=None, high=None, palette=None):
    lo = layer.display_min if low is None else float_value(low,"Display minimum",-100000,100000)
    hi = layer.display_max if high is None else float_value(high,"Display maximum",-100000,100000)
    if hi <= lo:
        raise InputError("The display maximum must exceed its minimum.")
    chosen = palette or layer.palette
    valid = layer.valid
    pixels = _underlay(layer.values.shape)
    if chosen == "zones":
        values = np.nan_to_num(layer.values,nan=0.0)
        indices = np.clip(np.rint(values),0,len(ZONE_COLORS)-1).astype(np.int8)
        pixels[valid] = np.asarray(ZONE_COLORS,dtype=np.uint8)[indices[valid]]
    elif chosen in GRADIENTS:
        values = np.nan_to_num(layer.values,nan=lo)
        scaled = np.clip((values-lo)/(hi-lo),0,1)
        displayed = _interpolated(scaled,GRADIENTS[chosen])
        pixels[valid] = displayed[valid]
    else:
        raise InputError("The selected image palette is unknown.")
    return pixels


def png_image(pixels):
    output = BytesIO()
    Image.fromarray(pixels).save(output,format="PNG",compress_level=6)
    return output.getvalue()


def preview_original(capture, frame, family="camera", mark_hidden=True):
    plane, measured = capture.frame(frame,family)
    flags = np.zeros(plane.shape,dtype=np.uint16)
    if mark_hidden:
        mark(flags,~measured,Reason.MISSING_FRAME)
    supported = flags==0
    low = float(np.min(plane[supported])) if supported.any() else 0.0
    high = float(np.quantile(plane[supported],.998)) if supported.any() else low+1
    native = Layer.build("raw","Native detector original","ADU","gray",plane,flags,(low,max(low+1,high)))
    return png_image(paint(native))


def show_mask(measured):
    pixels = np.zeros(measured.shape+(3,),dtype=np.uint8)
    pixels[measured] = (155,212,205)
    pixels[~measured] = _underlay(measured.shape)[~measured]
    return png_image(pixels)
