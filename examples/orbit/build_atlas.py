"""Rebuild the offline lookup tables from the two Natural Earth archives."""

import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import shapefile
from PIL import Image


def surface(archive):
    # Average each 5 x 5 block of the equirectangular raster. Store one
    # palette index per sample, keeping underwater relief and land cover.
    with ZipFile(archive) as source, source.open("NE1_50M_SR_W/NE1_50M_SR_W.tif") as tif:
        data = np.asarray(Image.open(tif))
    r, g, b = data.reshape(1080, 5, 2160, 5, 3).mean((1, 3), dtype=np.float32).T
    ocean = np.clip((g - 142) / 3, 0, 15)
    vegetation = np.clip((g - r + 12) / 3, 0, 15)
    relief = np.clip((g - 158) / 7, 0, 12)
    ice = np.clip((g - 170) / 6, 0, 15)
    land = 32 + 16 * relief.astype(int) + vegetation
    return np.where(b - r > 46, ocean, np.where(b >= g - 2, 16 + ice, land)).T.astype("u1")


def places(archive):
    with shapefile.Reader(str(archive)) as reader:
        rows = sorted(reader.iterRecords(), key=lambda row: row.pop_max, reverse=True)
    names = [row.nameascii.encode("ascii", "ignore") for row in rows]
    coords = [(row.longitude, row.latitude) for row in rows]
    return np.array(names), np.array(coords, dtype="f4")


if __name__ == "__main__":
    names, coords = places(sys.argv[2])
    np.savez_compressed(
        Path(__file__).with_name("earth.npz"), surface=surface(sys.argv[1]), names=names, coords=coords
    )
