import numpy as np
import torch

from src.edge_refiner import EdgeNet, combine, edge_distance


def test_edge_distance_and_band_combine():
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True
    dist = edge_distance(mask)
    assert dist[5, 10] == 0 and dist[4, 10] == 0 and dist[10, 10] == 4 and dist[0, 0] > 4
    base = mask.astype(np.float32)
    refined = np.zeros_like(base)                      # refiner says: nothing is edited
    out = combine(base, refined, dist, band=1, mix=1.0, threshold=0.5)
    assert not out[5, 10] and not out[6, 10] and out[10, 10]   # outline ring removed, core kept
    refined[:] = np.nan                                # not computed -> base decides
    assert (combine(base, refined, dist, 6, 1.0, 0.5) == mask).all()
    assert np.isinf(edge_distance(np.zeros((4, 4), bool))).all()


def test_edgenet_keeps_full_resolution():
    x = torch.randint(0, 256, (2, 6, 64, 72), dtype=torch.uint8)
    assert EdgeNet(width=8)(x).shape == (2, 1, 64, 72)
