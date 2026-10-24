"""The music visualiser the fly watches, and how its photoreceptors see it.

One frame per 16th note, drawn from what the ears hear: a core that pumps with
the low end, a ring of spectrum bars, a flash on every beat, and stripes that
drift faster when the highs are busy (flies are very sensitive to motion).
"""
import numpy as np

SIZE = 48
_y, _x = (np.mgrid[0:SIZE, 0:SIZE] + 0.5) / SIZE - 0.5
_r = np.hypot(_x, _y)
_theta = np.abs(np.arctan2(_x, -_y))  # 0 at top, pi at bottom, mirrored left/right
EYE_DRIVE = 2.0


def _hue(t):
    """0 -> red (lows), 1 -> blue/violet (highs)."""
    return np.clip(np.stack([1.5 - 2 * t, 1 - 2 * np.abs(t - 0.45), 2 * t - 0.4], -1), 0, 1)


def render(hearing01, beat, k):
    """hearing01: (32,) in [0,1]. Returns an RGB image (SIZE, SIZE, 3) in [0,1]."""
    h = np.asarray(hearing01, float)
    nb = len(h)
    low, high = h[: nb // 6].mean(), h[2 * nb // 3:].mean()
    img = np.zeros((SIZE, SIZE, 3))

    core = 0.08 + 0.14 * low ** 2
    img += np.clip((core - _r) / 0.03, 0, 1)[..., None] * np.array([1.0, 0.35, 0.5])

    band = np.minimum((_theta / np.pi * nb).astype(int), nb - 1)
    length = 0.2 + 0.28 * h[band]
    ring = (_r > 0.2) & (_r < length)
    img += ring[..., None] * _hue(band / (nb - 1)) * (0.4 + 0.6 * h[band])[..., None]

    phase = k * (0.05 + 0.25 * high)
    stripes = 0.5 + 0.5 * np.sin(2 * np.pi * (_x * 6 + phase))
    img += (0.12 + 0.2 * high) * stripes[..., None] * (_r > 0.42)[..., None] * np.array([0.5, 0.6, 1.0])

    img += 0.35 * beat * low
    return np.clip(img, 0, 1)


def sample(img, eye):
    """What each photoreceptor gets from the frame, 0..1."""
    px = np.minimum((eye["u"] * SIZE).astype(int), SIZE - 1)
    py = np.minimum((eye["v"] * SIZE).astype(int), SIZE - 1)
    rgb = img[py, px]
    return np.where(eye["ch"] == 0, rgb.mean(1), np.where(eye["ch"] == 1, rgb[:, 1], rgb[:, 2]))
