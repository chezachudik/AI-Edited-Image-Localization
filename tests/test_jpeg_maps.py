import io

import numpy as np
from PIL import Image

from src.jpeg_maps import compute, pixel_maps


def test_pasted_block_loses_jpeg_consistency():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:256, :256]
    photo = (128 + 60 * np.sin(xx / 7.0) * np.cos(yy / 11.0))[..., None] + rng.normal(0, 25, (256, 256, 3))
    buf = io.BytesIO()
    Image.fromarray(photo.clip(0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=85)
    decoded = np.asarray(Image.open(buf).convert("RGB")).copy()
    decoded[64:160, 64:160] = photo[64:160, 64:160].clip(0, 255).astype(np.uint8)  # pasted, never JPEG-compressed
    maps, info = compute(decoded)
    assert (info["oy"], info["ox"]) == (0, 0) and info["reliability"] > 0.5
    inside, outside = maps[9:19, 9:19, 0].astype(float), maps[22:, 22:, 0].astype(float)
    assert outside.mean() > 220 and inside.mean() < 160
    px = pixel_maps(maps, info["oy"], info["ox"], 60, 70, 0, 5)
    assert px.shape == (3, 10, 5) and (px[:, :4] == maps[7, 0][:, None, None]).all()
