"""A firing-rate simulation running on the real FlyWire wiring.

Every neuron's rate follows   r <- (1-leak) r + leak * tanh(relu(gain * W r + input))
where W is the signed synapse-count matrix. Sound enters through the
Johnston's-organ neurons (the antenna's ear); the beat is tapped in through JO-E;
light from the visualiser enters through the photoreceptors.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import ear, eyes

GAIN = 0.02     # per synapse
LEAK = 0.5
SUBSTEPS = 3    # brain updates per 16th note
EAR_DRIVE = 3.0
PULSE_DRIVE = 2.0


class Brain:
    def __init__(self, conn, readout, threads=6):
        self.n = conn.n
        self.bands, self.pulse = conn.ear(ear.N_BANDS)
        self.eye = conn.eyes() if conn.has_eyes else None
        self.readout = readout
        self.r = np.zeros(self.n, np.float32)
        # split the wiring by rows so several cores can update the brain at once
        cuts = np.linspace(0, self.n, threads + 1).astype(int)
        self.parts = [conn.W[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None

    def reset(self):
        self.r[:] = 0

    def _input(self, r):
        if self.pool is None:
            return self.parts[0] @ r
        return np.concatenate(list(self.pool.map(lambda P: P @ r, self.parts)))

    def step(self, hearing01, beat, loudness=0.0, sight=None):
        """hearing01: (N_BANDS,) in [0,1]; sight: visualiser frame (or None).
        Returns the readout neurons' rates."""
        drive = np.zeros(self.n, np.float32)
        for b, idx in enumerate(self.bands):
            drive[idx] = EAR_DRIVE * hearing01[b]
        drive[self.pulse] = PULSE_DRIVE * (0.5 * beat + 0.5 * loudness)
        if sight is not None and self.eye is not None:
            drive[self.eye["idx"]] = eyes.EYE_DRIVE * eyes.sample(sight, self.eye)
        for _ in range(SUBSTEPS):
            h = GAIN * self._input(self.r) + drive
            self.r = (1 - LEAK) * self.r + LEAK * np.tanh(np.maximum(h, 0))
        return self.r[self.readout]


def pick_readout(conn, seed=0):
    """Neurons we record from: every descending + ascending neuron (the brain's
    outputs to the body) plus a sample of central-brain neurons."""
    rng = np.random.default_rng(seed)
    sc = conn.super_class
    out = np.flatnonzero(np.isin(sc, ["descending", "ascending", "motor"]))
    central = np.flatnonzero(sc == "central")
    return np.sort(np.concatenate([out, rng.choice(central, 4000, replace=False)]))
