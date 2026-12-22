"""Shared grid for all gridded inputs (ERA5, population, forecasts).
0.25 deg cell centers, north to south, west to east.
Box covers all of Saudi Arabia (16.3-32.2N, 34.5-55.7E), Iraq (29.1-37.4N, 38.8-48.6E),
Kuwait, Bahrain, Qatar and the UAE."""
import numpy as np

NORTH, SOUTH, WEST, EAST, RES = 38.0, 15.0, 34.0, 57.0, 0.25
NY = int(round((NORTH - SOUTH) / RES)) + 1
NX = int(round((EAST - WEST) / RES)) + 1
LAT = NORTH - RES * np.arange(NY)
LON = WEST + RES * np.arange(NX)

# Earth Engine computePixels grid: pixel edges half a cell outside the centers
GEE_GRID = {
    "crsCode": "EPSG:4326",
    "affineTransform": {"scaleX": RES, "shearX": 0, "translateX": WEST - RES / 2,
                        "shearY": 0, "scaleY": -RES, "translateY": NORTH + RES / 2},
    "dimensions": {"width": NX, "height": NY},
}
