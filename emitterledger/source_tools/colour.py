"""Shared linear response utilities for capture preparation."""

import numpy as np
from scipy.ndimage import gaussian_filter


def centre_spread(values):
    median = np.median(values, axis=0)
    dispersion = 1.4826 * np.median(np.abs(values - median), axis=0)
    return median, dispersion



def local_average(data, valid, sigma, limit=0.65):
    smooth = gaussian_filter(np.where(valid, data, 0), sigma=sigma, mode="constant")
    divisor = gaussian_filter(valid.astype(float), sigma=sigma, mode="constant")
    mean = np.divide(smooth, divisor, out=np.zeros_like(smooth), where=divisor > 0)
    return mean, divisor >= limit



def robust_location(values):
    return centre_spread(values)



def luminance_from_frame(frame):
    """Native calibration imagery already contains linear detector fractions."""
    return np.where(frame.valid, frame.plane, np.nan), frame.valid
