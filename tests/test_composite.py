import numpy as np

from sement.composite import composite, feather_mask, outside_diff


def test_outside_affected_byte_identical():
    base = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    candidate = np.full_like(base, 250)
    affected = np.zeros((64, 64), dtype=bool)
    affected[10:20, 10:20] = True
    alpha = affected.astype(np.float32)
    out = composite(base, candidate, affected, alpha)
    assert np.array_equal(out[~affected], base[~affected])
    assert np.all(out[affected] == 250)
    d = outside_diff(base, out, affected)
    assert d["max_absdiff"] == 0 and d["mean_absdiff"] == 0.0
    assert d["pixels"] == int((~affected).sum())


def test_feather_band_blends():
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:44, 20:44] = 255
    affected, alpha = feather_mask(mask, feather_px=4)
    assert affected[32, 32]  # deep interior affected
    assert float(alpha[32, 32]) > 0.99
    band = (alpha > 0.01) & (alpha < 0.99)
    assert band.any(), "expected a soft alpha ramp band"
    assert affected.sum() > (mask > 0).sum()  # feather expands support

    base = np.zeros((64, 64, 3), dtype=np.uint8)
    cand = np.full_like(base, 100)
    out = composite(base, cand, affected, alpha)
    assert np.array_equal(out[~affected], base[~affected])
    vals = out[:, :, 0][band]
    assert vals.min() > 0 and vals.max() < 100  # blended, not hard-edged


def test_outside_diff_metrics():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = a.copy()
    b[0, 0] = (10, 20, 30)
    affected = np.zeros((4, 4), dtype=bool)
    affected[3, 3] = True
    d = outside_diff(a, b, affected)
    assert d["pixels"] == 15
    assert d["max_absdiff"] == 30
    assert abs(d["mean_absdiff"] - (60 / (15 * 3))) < 1e-9


def test_no_feather_alpha_is_mask():
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:4, 2:4] = True
    affected, alpha = feather_mask(mask, feather_px=0)
    assert np.array_equal(affected, mask)
    assert np.array_equal(alpha, mask.astype(np.float32))
