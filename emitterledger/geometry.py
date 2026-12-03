"""Common native-grid coordinates of retained detector images."""

from dataclasses import dataclass
from math import hypot

import numpy as np

from .native import InputError, int_value, points

@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def parse(cls, data, shape):
        height, width = shape
        if data is None:
            return cls(0, 0, width, height)
        if not isinstance(data, list) or len(data) != 4:
            raise InputError("A region is [left, top, right, bottom] in native pixels.")
        x0 = int_value(data[0], "Left column", 0, width-1)
        y0 = int_value(data[1], "Top row", 0, height-1)
        x1 = int_value(data[2], "Right exclusive column", x0+1, width)
        y1 = int_value(data[3], "Bottom exclusive row", y0+1, height)
        return cls(x0, y0, x1, y1)

    def as_list(self):
        return [self.left, self.top, self.right, self.bottom]

    def slices(self):
        return slice(self.top, self.bottom), slice(self.left, self.right)

    @property
    def pixel_count(self):
        return (self.right - self.left) * (self.bottom - self.top)

    def mask(self, shape):
        image = np.zeros(shape, dtype=bool)
        image[self.slices()] = True
        return image

    def touches(self, col, row):
        return col in (self.left,self.right-1) or row in (self.top,self.bottom-1)


@dataclass(frozen=True)
class PixelLine:
    start: tuple[int, int]
    end: tuple[int, int]

    @classmethod
    def from_options(cls, start, end, shape):
        height, width = shape
        start = points(start if start is not None else [width//5, height//2], shape, "Line start")
        end = points(end if end is not None else [4*width//5, height//2], shape, "Line end")
        if start == end:
            raise InputError("Choose two different original pixels for the profile.")
        return cls(start, end)

    def length_mm(self, spacing):
        return spacing * hypot(self.end[0]-self.start[0], self.end[1]-self.start[1])

    def cells(self):
        x0, y0 = self.start
        x1, y1 = self.end
        dx, dy = abs(x1-x0), -abs(y1-y0)
        step_x = 1 if x0 < x1 else -1
        step_y = 1 if y0 < y1 else -1
        error = dx + dy
        yield x0, y0
        while (x0,y0) != (x1,y1):
            doubled = 2 * error
            if doubled >= dy:
                error += dy
                x0 += step_x
            if doubled <= dx:
                error += dx
                y0 += step_y
            yield x0, y0

    def distances(self, spacing):
        origin_x,origin_y = self.start
        end_x,end_y = self.end
        ux,uy = end_x-origin_x,end_y-origin_y
        scale = spacing / hypot(ux,uy)
        for col,row in self.cells():
            yield ((col-origin_x)*ux + (row-origin_y)*uy) * scale


def physical_point(capture, column, row):
    detector_pitch = capture.sensor.get("detector_pitch_um")
    return {"column":column,"row":row,
            "detector_x_um":float(detector_pitch)*column if detector_pitch is not None else None,
            "detector_y_um":float(detector_pitch)*row if detector_pitch is not None else None}
