"""Fly Producer: a real fruit-fly connectome listens to your tracks, learns to
predict the next 16th note from its own neural activity, then produces an
uptempo track by listening to itself.

    python producer.py listen  [songs or folders...]   (default: the songs/ folder)
    python producer.py produce [--bpm 200] [--bars 96] [--seed N]
    python producer.py live    [songs or folders...]   (watch it listen + learn in your browser)
"""
import argparse
import json
import os
import subprocess
import sys
import time
import warnings
import wave
from multiprocessing import Pool

import numpy as np

# numpy 2.0 + macOS Accelerate raises bogus "divide by zero ... in matmul" on finite inputs
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

from fly import brain, connectome, ear, eyes, studio
from fly.view import pick_view

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "brain", "model.npz")
OUT = os.path.join(HERE, "out")
AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a", ".aiff", ".ogg")


def zscore(h, mean, std):
    return 1 / (1 + np.exp(-(h - mean) / std))  # squashed to 0..1 for the ear neurons


# ---------------------------------------------------------------- listening

def _listen_one(path):
    t0 = time.time()
    bpm, hearing, music, beat, _ = ear.listen(path)
    conn = connectome.Connectome(eyes=True)
    readout = brain.pick_readout(conn)
    fly = brain.Brain(conn, readout, threads=1)  # one song per core already
    h01 = zscore(hearing, hearing.mean(0), hearing.std(0) + 1e-6)
    states = np.stack([fly.step(h01[k], beat[k], music[k, -1], eyes.render(h01[k], beat[k], k))
                       for k in range(len(music))]).astype(np.float16)
    print(f"  heard {os.path.basename(path)}  ({bpm:.0f} BPM, {len(music)} steps, {time.time() - t0:.0f}s)", flush=True)
    return os.path.basename(path), bpm, states, music, h01


def find_songs(args):
    songs, seen = [], set()
    for a in args:
        files = [os.path.join(r, f) for r, _, fs in os.walk(a) for f in sorted(fs)] if os.path.isdir(a) else [a]
        for f in files:
            name = os.path.basename(f).lower()
            if name.endswith(AUDIO_EXT) and name not in seen:
                seen.add(name)
                songs.append(f)
    return songs


def listen(paths):
    songs = find_songs(paths)
    if not songs:
        sys.exit("no audio files found")
    print(f"The fly is listening to {len(songs)} songs (each through a 52,533-neuron brain)...")
    with Pool(min(len(songs), max(1, os.cpu_count() - 2))) as pool:
        heard = pool.map(_listen_one, songs)
    fit(heard)


def fit(heard):
    """heard: list of (name, bpm, states, music, hearing01). Saves the model, returns test scores."""
    # learn: what is the brain's activity *now* saying about the next 16th note?
    X, Y, Xt, Yt = [], [], [], []
    for _, _, s, m, _ in heard:
        cut = int(len(m) * 0.85)
        X.append(s[:cut - 1]); Y.append(m[1:cut])
        Xt.append(s[cut:-1]); Yt.append(m[cut + 1:])
    X, Y, Xt, Yt = (np.concatenate(a).astype(np.float64) for a in (X, Y, Xt, Yt))
    mu, sd = X.mean(0), X.std(0) + 1e-3
    Xs = (X - mu) / sd
    lam = 0.5 * len(Xs)
    B = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ (Y - Y.mean(0)))
    pred = ((Xt - mu) / sd) @ B + Y.mean(0)
    scores = {name: float(np.corrcoef(pred[:, k if k < 3 else -1], Yt[:, k if k < 3 else -1])[0, 1])
              for k, name in enumerate(ear.DRUMS + ["energy"])}
    scores["bass"] = float(np.mean(np.argmax(pred[:, 3:15], 1) == np.argmax(Yt[:, 3:15], 1)))
    print("\nHow well the fly predicts the next 16th note on parts it never heard (corr):")
    for name in ear.DRUMS + ["energy"]:
        print(f"  {name:7s} {scores[name]:+.2f}")
    print(f"  bass note {scores['bass']:.0%} right (chance 8%)")

    key_profile = np.concatenate([m[:, 15:27] for *_, m, _ in heard]).mean(0)
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    np.savez_compressed(MODEL, B=B.astype(np.float32), mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                        ymean=Y.mean(0).astype(np.float32), key_profile=key_profile,
                        prime=[h for *_, h in heard][int(np.argmax([len(h) for *_, h in heard]))].astype(np.float32),
                        songs=np.array([n for n, *_ in heard]), bpms=np.array([b for _, b, *_ in heard]), eyes=True)
    print(f"\nSaved what it learned -> {os.path.relpath(MODEL, HERE)}")
    return scores


# ---------------------------------------------------------------- producing

MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]
KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def find_key(profile):
    scores = [(np.corrcoef(np.roll(p, k), profile)[0, 1], k, mode)
              for k in range(12) for p, mode in ((KS_MAJ, "major"), (KS_MIN, "minor"))]
    _, root, mode = max(scores)
    return root, mode, [(root + d) % 12 for d in (MAJOR if mode == "major" else MINOR)]


def arrangement(bars):
    """Which parts play in each bar: the fly writes the notes, this is the song form."""
    plan = [("intro", 8), ("build", 8), ("drop", 16), ("break", 8), ("build", 8), ("drop", 16), ("outro", 8)]
    scale = bars / sum(n for _, n in plan)
    out = []
    for name, n in plan:
        out += [name] * max(2, int(round(n * scale)))
    return (out + ["outro"] * bars)[:bars]


def produce(bpm, bars, seed, name):
    m = np.load(MODEL)
    rng = np.random.default_rng(seed)
    studio.rng = np.random.default_rng(seed)
    root, mode, scale = find_key(m["key_profile"])
    print(f"Key: {NOTE[root]} {mode}   Tempo: {bpm} BPM   {bars} bars   (fly learned from: {', '.join(m['songs'])})")

    has_eyes = bool(m["eyes"]) if "eyes" in m else False  # older models were trained eyes-closed
    conn = connectome.Connectome(eyes=has_eyes)
    readout = brain.pick_readout(conn)
    fly = brain.Brain(conn, readout)
    view = pick_view(conn, rng)

    step_len = 60 / bpm / 4
    steps = bars * 16
    mix = studio.Mixer(steps * step_len + 2)
    sections = arrangement(bars)

    # wake the fly up on a song it heard
    prime = m["prime"]
    p0 = int(rng.integers(0, max(1, len(prime) - 64)))
    for k in range(64):
        state = fly.step(prime[p0 + k], float(k % 4 == 0), 0.6, eyes.render(prime[p0 + k], float(k % 4 == 0), k))

    hist = []  # what the fly heard from its own speakers
    frames, events, chord = [], [], [60, 64, 67]
    lead_mem = np.zeros(12)
    for t in range(steps):
        bar, pos = divmod(t, 16)
        sec = sections[bar]
        y = ((state - m["mu"]) / m["sd"]) @ m["B"] + m["ymean"]
        at = int(t * step_len * studio.SR)
        n = int(step_len * studio.SR)
        temp = 0.08
        prob = lambda v: 1 / (1 + np.exp(-(v - 0.5) / temp))
        kick_p, clap_p, hat_p = (prob(v * 2.2) for v in y[:3])
        energy = float(np.clip(y[-1], 0, 1))

        hits = {"kick": False, "clap": False, "hat": False, "bass": None, "lead": None}
        drums_on = sec in ("drop", "build") or (sec == "outro" and bar % 2 == 0)
        if sec == "drop" and rng.random() < max(kick_p, 0.9 if pos % 4 == 0 else 0):
            hits["kick"] = True
        if sec == "build" and pos % (4 if bar % 8 < 4 else 2) == 0 and (bar % 8 < 6 or rng.random() < kick_p + 0.5):
            hits["clap"] = True  # snare roll up into the drop
        elif drums_on and rng.random() < clap_p:
            hits["clap"] = True
        if sec != "break" and rng.random() < max(hat_p, 0.25 if pos % 2 == 1 else 0):
            hits["hat"] = "open" if pos % 4 == 2 else "closed"

        lead_mem = 0.85 * lead_mem + y[15:27]
        if pos % 8 == 0:  # the fly picks the chord every half bar
            degrees = [lead_mem[p] for p in scale]
            d = int(np.argmax(np.array(degrees) + rng.normal(0, 0.02, 7)))
            chord = [60 + scale[(d + i) % 7] + 12 * ((d + i) // 7) for i in (0, 2, 4)]
        if sec in ("drop", "outro") and pos % 4 != 0:
            bass_pc = max(scale, key=lambda p: y[3 + p] + rng.normal(0, 0.01))
            hits["bass"] = 36 + bass_pc
        stab = energy > 0.35 and pos % 4 != 0 and rng.random() < 0.55 + energy * 0.4
        if sec in ("drop", "break", "intro") and (stab or pos % 8 == 0):
            hits["lead"] = chord

        if hits["kick"]:
            mix.add(studio.kick(), at, gain=1.0)
            mix.sidechain(at, int(0.25 * studio.SR))
        if hits["clap"]:
            mix.add(studio.clap(), at, gain=0.8 if sec != "build" else 0.4 + 0.5 * (bar % 8) / 8)
        if hits["hat"]:
            mix.add(studio.hat(hits["hat"] == "open"), at, pan=0.3 * (1 if pos % 2 else -1), gain=0.9)
        if hits["bass"] is not None:
            mix.add(studio.bass(hits["bass"], n), at, gain=0.75, ducked=True)
        if hits["lead"]:
            mix.add(studio.supersaw(hits["lead"], int(n * (3 if pos % 8 == 0 else 1.6))), at, gain=0.75, ducked=True)

        # the fly hears what it just played (feedback loop)
        chunk = mix.buf[at:at + n].mean(1)[::2]
        hist.append(ear.hear_block(chunk))
        H = np.array(hist[-256:])
        h01 = zscore(hist[-1], H.mean(0), H.std(0) + 0.5) if len(hist) > 16 else prime[p0 + 64 + t % 64]
        state = fly.step(h01, float(pos % 4 == 0), energy, eyes.render(h01, float(pos % 4 == 0), t))
        frames.append(np.clip(fly.r[view["idx"]] * 255, 0, 255).astype(np.uint8))
        events.append([int(hits["kick"]), int(bool(hits["clap"])), int(bool(hits["hat"])),
                       -1 if hits["bass"] is None else hits["bass"], sec, " ".join(NOTE[c % 12] for c in chord)])
        if pos == 0 and bar % 8 == 0:
            print(f"  bar {bar + 1:3d}/{bars}  {sec:6s}  chord {events[-1][-1]}", flush=True)

    audio = mix.master()[: int(steps * step_len * studio.SR) + studio.SR // 2]
    os.makedirs(OUT, exist_ok=True)
    wav_path = os.path.join(OUT, name + ".wav")
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(studio.SR)
        w.writeframes((audio * 32767).astype("<i2").tobytes())
    mp3_path = os.path.join(OUT, name + ".mp3")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav_path, "-b:a", "320k", mp3_path], check=True)
    html = write_visual(name, view, np.array(frames), events, bpm, f"{NOTE[root]} {mode}", list(m["songs"]))
    print(f"\nDone:\n  {wav_path}\n  {mp3_path}\n  {html}")


# ---------------------------------------------------------------- the visual

def write_visual(name, view, frames, events, bpm, key, songs):
    import base64
    data = {
        "name": name, "bpm": bpm, "key": key, "songs": songs,
        "xy": view["xy"].ravel().tolist(), "kind": view["kind"].tolist(), "bg": view["bg"].ravel().tolist(),
        "n": int(frames.shape[1]), "frames": base64.b64encode(frames.tobytes()).decode(), "events": events,
    }
    tpl = open(os.path.join(HERE, "fly", "visual.html")).read()
    path = os.path.join(OUT, name + ".html")
    with open(path, "w") as f:
        f.write(tpl.replace("__DATA__", json.dumps(data)).replace("__AUDIO__", name + ".mp3"))
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("listen"); l.add_argument("paths", nargs="*", default=[os.path.join(HERE, "songs")])
    v = sub.add_parser("live"); v.add_argument("paths", nargs="*", default=[os.path.join(HERE, "songs")])
    v.add_argument("--port", type=int, default=8770)
    v.add_argument("--no-discord", action="store_true", help="don't show it on your Discord profile")
    v.add_argument("--api-port", type=int, default=26538, help="Amethyst/Pear-compatible song API port (0 = off)")
    p = sub.add_parser("produce")
    p.add_argument("--bpm", type=float, default=200)
    p.add_argument("--bars", type=int, default=96)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--name", default=None)
    a = ap.parse_args()
    if a.cmd == "listen":
        listen(a.paths)
    elif a.cmd == "live":
        from fly import live
        songs = find_songs(a.paths)
        if not songs:
            sys.exit("no audio files found (drop some in songs/)")
        live.run(songs, a.port, fit, discord=not a.no_discord, api_port=a.api_port)
    else:
        seed = a.seed if a.seed is not None else int(time.time()) % 100000
        produce(a.bpm, a.bars, seed, a.name or f"fly_track_{seed}")
