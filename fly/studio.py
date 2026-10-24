"""The fly's studio: a hard-dance drum machine, rolling bass and supersaw lead."""
import numpy as np
from scipy.signal import lfilter

SR = 44100
rng = np.random.default_rng()


def _env(n, attack, decay):
    t = np.arange(n) / SR
    return np.minimum(t / max(attack, 1e-4), 1) * np.exp(-t / decay)


def kick(n=int(0.32 * SR)):
    t = np.arange(n) / SR
    freq = 48 + 260 * np.exp(-t / 0.018) + 40 * np.exp(-t / 0.08)
    body = np.sin(2 * np.pi * np.cumsum(freq) / SR) * _env(n, 0.001, 0.16)
    click = rng.standard_normal(n) * _env(n, 0.0002, 0.003)
    return np.tanh(4.5 * body + 0.6 * click) * 0.95  # hardstyle-ish distortion


def clap(n=int(0.22 * SR)):
    noise = rng.standard_normal(n)
    bp = np.convolve(noise, np.sin(2 * np.pi * 1400 * np.arange(32) / SR) * np.hanning(32), "same")
    env = sum(_env(n, 0.0005, 0.008) * (np.arange(n) >= int(d * SR)) for d in (0, 0.009, 0.018))
    env = np.roll(env, 0) + 0.6 * np.concatenate([np.zeros(int(0.027 * SR)), _env(n - int(0.027 * SR), 0.0005, 0.06)])
    return 0.5 * bp / (np.abs(bp).max() + 1e-9) * env


def hat(open_=False):
    n = int((0.18 if open_ else 0.045) * SR)
    noise = rng.standard_normal(n)
    hp = noise - np.convolve(noise, np.ones(4) / 4, "same")
    return 0.22 * hp * _env(n, 0.0003, 0.06 if open_ else 0.012)


def saw(freq, n, detune=0.0, phase=0.0):
    ph = (phase + np.cumsum(np.full(n, freq * (1 + detune))) / SR) % 1
    return 2 * ph - 1


def lowpass(x, cutoff):
    a = np.exp(-2 * np.pi * cutoff / SR)
    return lfilter([1 - a], [1, -a], x)


def bass(midi, n):
    f = 440 * 2 ** ((midi - 69) / 12)
    x = 0.6 * saw(f, n) + 0.4 * saw(f, n, 0.006)
    x = lowpass(lowpass(x, 900), 900) * _env(n, 0.002, 0.09)
    return np.tanh(2.5 * x) * 0.5


def supersaw(midis, n):
    """Detuned stack, stereo. Returns (n, 2)."""
    out = np.zeros((n, 2))
    for m in midis:
        f = 440 * 2 ** ((m - 69) / 12)
        for k, d in enumerate(np.linspace(-0.018, 0.018, 7)):
            out[:, k % 2] += saw(f, n, d, rng.random())
    env = _env(n, 0.004, 0.12)
    out = out * env[:, None] / (7 * len(midis)) * 0.9
    return out


class Mixer:
    def __init__(self, seconds):
        self.buf = np.zeros((int(seconds * SR) + SR, 2))
        self.duck = np.ones(len(self.buf))

    def add(self, x, at, pan=0.0, gain=1.0, ducked=False):
        x = x if x.ndim == 2 else np.stack([x * (1 - pan) ** 0.5, x * (1 + pan) ** 0.5], 1)
        end = min(at + len(x), len(self.buf))
        if ducked:
            x = x[: end - at] * self.duck[at:end, None]
        self.buf[at:end] += gain * x[: end - at]

    def sidechain(self, at, length):
        n = min(length, len(self.duck) - at)
        self.duck[at:at + n] = np.minimum(self.duck[at:at + n], 1 - 0.85 * np.exp(-np.arange(n) / (0.07 * SR)))

    def master(self):
        y = np.tanh(1.4 * self.buf)
        return y / (np.abs(y).max() + 1e-9) * 0.97
