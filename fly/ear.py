"""Turn audio into what the fly hears (band energies per 16th note) and what
the music *is* (drum hits, bass note, chord) on the same 16th-note grid."""
import subprocess

import numpy as np

SR = 22050
N_FFT = 4096
HOP = 256
N_BANDS = 32
_freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
_edges = np.geomspace(40, 11000, N_BANDS + 1)
_band_of_bin = np.clip(np.searchsorted(_edges, _freqs) - 1, -1, N_BANDS - 1)
_band_of_bin[_freqs >= _edges[-1]] = -1
_window = np.hanning(N_FFT).astype(np.float32)

# pitch class of each FFT bin (A = 9), for bass and lead chroma
with np.errstate(divide="ignore"):
    _pc = np.where(_freqs > 0, np.round(12 * np.log2(np.maximum(_freqs, 1) / 440) + 9) % 12, -1).astype(int)
BASS_BINS = (_freqs >= 35) & (_freqs < 200)
LEAD_BINS = (_freqs >= 200) & (_freqs < 2000)
KICK_BINS = (_freqs >= 35) & (_freqs < 130)
CLAP_BINS = (_freqs >= 1000) & (_freqs < 5000)
HAT_BINS = _freqs >= 7000

DRUMS = ["kick", "clap", "hat"]
N_TARGET = 3 + 12 + 12 + 1  # drums, bass chroma, lead chroma, energy


def load(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def spectrogram(y):
    n = 1 + max(0, len(y) - N_FFT) // HOP
    frames = np.lib.stride_tricks.as_strided(y, (n, N_FFT), (y.strides[0] * HOP, y.strides[0]))
    return np.abs(np.fft.rfft(frames * _window, axis=1)).astype(np.float32) ** 2


def bands(power):
    """Log band energies of a block of power-spectrum frames -> (frames, N_BANDS)."""
    out = np.zeros((power.shape[0], N_BANDS), np.float32)
    ok = _band_of_bin >= 0
    np.add.at(out.T, _band_of_bin[ok], power[:, ok].T)
    return np.log1p(out)


def band_flux(power, mask):
    """Rise in a band's log energy, frame by frame (an onset detector)."""
    e = np.log1p(power[:, mask].sum(1))
    return np.concatenate([[0], np.maximum(np.diff(e), 0)])


def find_grid(power):
    """Tempo, then a beat tracker that re-locks onto the kicks every beat
    (so long songs don't drift). Returns bpm and the frame of every 16th note."""
    fps = SR / HOP
    onset = band_flux(power, KICK_BINS) + 0.5 * band_flux(power, np.ones_like(KICK_BINS))
    o = onset - onset.mean()
    ac = lambda lag: np.dot(o[:-int(lag)], o[int(lag):])

    def comb(bpm):  # score several beat multiples so fractional periods resolve
        p = 60 * fps / bpm
        return sum(ac(round(k * p)) / k for k in (1, 2, 4, 8))

    cands = np.arange(130, 230.01, 0.25)
    bpm = cands[int(np.argmax([comb(b) for b in cands]))]
    period = 60 * fps / bpm

    phases = np.arange(0, period, 0.5)
    score = [onset[np.round(np.arange(p, len(onset) - 1, period)).astype(int)].sum() for p in phases]
    beats = [phases[int(np.argmax(score))]]
    win = np.arange(-int(period * 0.12), int(period * 0.12) + 1)
    prior = np.exp(-0.5 * (win / (period * 0.05)) ** 2)
    while beats[-1] + 2 * period < len(onset):
        guess = beats[-1] + period
        cand = np.clip(np.round(guess + win).astype(int), 0, len(onset) - 1)
        s = onset[cand] * prior
        beats.append(cand[int(np.argmax(s))] if s.max() > 0.5 * onset.std() else guess)
    beats = np.array(beats, float)
    grid = (beats[:-1, None] + np.diff(beats)[:, None] * np.arange(4) / 4).ravel()
    return bpm, grid


def listen(path):
    """Analyse one song. Returns bpm, hearing (steps, N_BANDS), music (steps, N_TARGET), beat (steps,),
    and the time in seconds where each step starts."""
    y = load(path)
    power = spectrogram(y)
    bpm, grid = find_grid(power)
    starts = np.round(grid).astype(int)
    ends = np.append(starts[1:], power.shape[0])

    hearing = np.stack([bands(power[s:e]).mean(0) for s, e in zip(starts, ends)])

    def onset(mask):
        f = band_flux(power, mask)
        v = np.array([f[max(s - 1, 0):s + 3].max() for s in starts])
        return (v > 0.35 * np.percentile(v, 97)).astype(np.float32)

    def chroma(mask):
        c = np.zeros((len(starts), 12), np.float32)
        for k, (s, e) in enumerate(zip(starts, ends)):
            p = power[s:e][:, mask].mean(0)
            np.add.at(c[k], _pc[mask], p)
        c = c ** 0.5
        return c / (c.sum(1, keepdims=True) + 1e-9)

    energy = hearing.mean(1)
    energy = (energy - energy.min()) / (np.ptp(energy) + 1e-9)
    music = np.hstack([onset(KICK_BINS)[:, None], onset(CLAP_BINS)[:, None], onset(HAT_BINS)[:, None],
                       chroma(BASS_BINS), chroma(LEAD_BINS), energy[:, None]])
    beat = (np.arange(len(starts)) % 4 == 0).astype(np.float32)
    return bpm, hearing, music, beat, starts * HOP / SR


def hear_block(y):
    """What the fly hears from a short rendered chunk (used while it produces)."""
    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))
    return bands(spectrogram(y.astype(np.float32))).mean(0)
