"""Live mode: watch the fly listen and learn in your browser.

The brain runs in real time next to the song. While it listens, a small
online learner tries to guess each next 16th note from the brain's activity
and corrects itself after every note, so you can watch the guesses get better.
At the end the full model is fitted and saved, same as `listen`.
"""
import base64
import json
import mimetypes
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from . import api, brain, connectome, ear, eyes
from .view import pick_view

HERE = os.path.dirname(__file__)
LOOKAHEAD = 1.5  # seconds the brain may run ahead of the music


def zscore(h, mean, std):
    return 1 / (1 + np.exp(-(h - mean) / std))


class OnlineLearner:
    """Normalised-LMS readout: guess, hear the truth, nudge the weights."""

    def __init__(self, n_in, n_out, rate=0.05):
        self.W = np.zeros((n_out, n_in))
        self.b = np.zeros(n_out)
        self.mean = np.zeros(n_in)
        self.var = np.ones(n_in)
        self.n = 0
        self.rate = rate

    def _norm(self, x):
        return (x - self.mean) / np.sqrt(self.var + 1e-4)

    def guess(self, x):
        return self.W @ self._norm(x) + self.b

    def learn(self, x, y):
        self.n += 1
        a = max(1 / self.n, 0.002)
        d = x - self.mean
        self.mean += a * d
        self.var = (1 - a) * self.var + a * d * d
        xs = self._norm(x)
        err = y - (self.W @ xs + self.b)
        self.W += self.rate * np.outer(err, xs) / (xs @ xs + 1.0)
        self.b += 0.02 * err


class Rolling:
    """Rolling scores over the last `n` notes."""

    def __init__(self, n=256):
        self.n, self.g, self.t, self.bass = n, [], [], []

    def add(self, guess, truth):
        self.g.append(guess[:3]); self.t.append(truth[:3])
        self.bass.append(int(np.argmax(guess[3:15]) == np.argmax(truth[3:15])))
        self.g, self.t, self.bass = self.g[-self.n:], self.t[-self.n:], self.bass[-self.n:]

    def scores(self):
        g, t = np.array(self.g), np.array(self.t)
        drums = []
        for k in range(3):
            if len(g) > 16 and g[:, k].std() > 1e-6 and t[:, k].std() > 1e-6:
                drums.append(float(np.corrcoef(g[:, k], t[:, k])[0, 1]))
            else:
                drums.append(0.0)
        return {"drums": drums, "bass": float(np.mean(self.bass)) if self.bass else 0.0}


class Hub:
    def __init__(self):
        self.clients = []
        self.history = []  # replayed to anyone who connects late
        self.lock = threading.Lock()
        self.started = threading.Event()
        self.covers = {}
        self.base = ""

    def send(self, kind, data, keep=False):
        msg = f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()
        with self.lock:
            if keep:
                self.history.append(msg)
            for q in self.clients:
                q.put(msg)

    def subscribe(self):
        q = queue.Queue()
        with self.lock:
            for m in self.history:
                q.put(m)
            self.clients.append(q)
        self.started.set()
        return q


def brain_thread(songs, hub, fit, rpc, player):
    hub.send("status", {"text": "waking the fly up (loading 138,639 neurons)..."}, keep=True)
    conn = connectome.Connectome(eyes=True)
    readout = brain.pick_readout(conn)
    fly = brain.Brain(conn, readout)
    view = pick_view(conn, np.random.default_rng(0))
    hub.send("brain", {"xy": view["xy"].ravel().tolist(), "kind": view["kind"].tolist(),
                       "bg": view["bg"].ravel().tolist(), "n": len(view["idx"]),
                       "songs": [os.path.basename(s) for s in songs]}, keep=True)
    hub.started.wait()

    learner = OnlineLearner(len(readout), ear.N_TARGET)
    roll = Rolling()
    heard, total, i = [], 0, 0
    while i < len(songs):
        path = songs[i]
        name = os.path.basename(path)
        hub.send("status", {"text": f"analysing {name}..."})
        bpm, hearing, music, beat, times = ear.listen(path)
        h01 = zscore(hearing, hearing.mean(0), hearing.std(0) + 1e-6)
        duration = len(ear.load(path)) / ear.SR
        info = api.read_tags(path)
        hub.covers[i] = info["cover"]
        t0 = time.time() + 1.0
        # the song event is kept, so a reloaded page jumps back into the current song
        with hub.lock:
            hub.history = hub.history[:2]
        hub.send("song", {"i": i, "name": name, "title": info["title"], "artist": info["artist"],
                          "bpm": round(bpm, 1), "steps": len(music), "times": np.round(times, 4).tolist(),
                          "start": t0, "duration": duration, "paused": False}, keep=True)
        player.bpm = bpm
        player.load(i, info, duration, t0, f"{hub.base}/cover/{i}" if info["cover"] else None)

        heard_k, states, prev_x, prev_guess = [], [], None, None
        next_i, k = i + 1, 0
        while True:
            j = player.take_jump()
            if j == "next":
                break
            if j == "previous":
                next_i = i - 1
                break
            if j is not None:  # seek: the fly picks up from there
                k, prev_x = int(np.searchsorted(times, j)), None
            if k >= len(music):
                if player.position() >= duration:
                    break
                time.sleep(0.05)
                continue
            if player.paused or times[k] - LOOKAHEAD > player.position():
                time.sleep(0.01)
                continue
            sight = eyes.render(h01[k], beat[k], k)
            x = fly.step(h01[k], beat[k], music[k, -1], sight).astype(np.float64)
            states.append(x.astype(np.float16))
            heard_k.append(k)
            if prev_x is not None:  # the note it guessed last time just happened: learn from it
                roll.add(prev_guess, music[k])
                learner.learn(prev_x, music[k])
            guess = learner.guess(x)
            prev_x, prev_guess = x, guess
            total += 1
            sc = roll.scores()
            player.bass = sc["bass"]
            nxt = music[min(k + 1, len(music) - 1)]
            hub.send("step", {
                "song": i, "k": k, "t": float(times[k]),
                "f": base64.b64encode(np.clip(fly.r[view["idx"]] * 255, 0, 255).astype(np.uint8).tobytes()).decode(),
                "ear": np.round(h01[k] * 99).astype(int).tolist(),
                "sight": base64.b64encode((sight * 255).astype(np.uint8).tobytes()).decode(),
                "guess": np.round(np.clip(guess[:3], 0, 1), 2).tolist(),
                "truth": nxt[:3].astype(int).tolist(),
                "bassGuess": int(np.argmax(guess[3:15])), "bassTruth": int(np.argmax(nxt[3:15])),
                "scores": sc, "total": total,
                "active": round(float((fly.r > 0.05).mean()), 3),
            })
            if rpc and len(states) > 64:
                rpc.listening(player, f"🪰 fly brain · guessing {sc['bass']:.0%} of bass notes", force=False)
            k += 1
        if len(states) > 16:
            heard.append((name, bpm, np.stack(states), music[heard_k], h01))
        i = next_i

    player.finish()
    hub.send("status", {"text": "done listening, fitting the full model..."}, keep=True)
    scores = fit(heard)
    hub.send("done", scores, keep=True)
    if rpc:
        rpc.idle(f"🪰 learned {len(heard)} songs · bass {scores['bass']:.0%} right")


def make_handler(songs, hub, player):
    page = open(os.path.join(HERE, "live.html"), "rb").read()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", page)
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                q = hub.subscribe()
                try:
                    while True:
                        try:
                            self.wfile.write(q.get(timeout=15))
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    with hub.lock:
                        hub.clients.remove(q)
            elif self.path.startswith("/cover/"):
                img = hub.covers.get(int(self.path.split("/")[2]))
                if img:
                    self._send(200, "image/png" if img[:4] == b"\x89PNG" else "image/jpeg", img)
                else:
                    self._send(404, "text/plain", b"no cover")
            elif api.handle(self, player):
                pass
            elif self.path.startswith("/audio/"):
                self._audio(int(self.path.split("/")[2]))
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self):
            if not api.handle(self, player):
                self._send(404, "text/plain", b"not found")

        def do_OPTIONS(self):
            api.handle(self, player)

        def _audio(self, i):
            path = songs[i]
            size = os.path.getsize(path)
            ctype = mimetypes.guess_type(path)[0] or "audio/mpeg"
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                start = int(a) if a else 0
                end = int(b) if b else size - 1
            with open(path, "rb") as f:
                f.seek(start)
                body = f.read(end - start + 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body)))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def run(songs, port, fit, discord=True, api_port=api.DEFAULT_PORT):
    from .discord import Presence
    rpc = Presence() if discord else None
    rpc = rpc if rpc and rpc.sock else None
    hub = Hub()
    hub.base = f"http://127.0.0.1:{port}"

    def on_change(p, seek):  # pause / play / seek / new song: tell the page and Discord
        hub.send("clock", dict(p.clock(), seek=seek, song=p.i))
        if rpc:
            rpc.listening(p, "⏸ paused" if p.paused else f"🪰 fruit-fly brain · {p.bpm:.0f} BPM")

    player = api.Player(on_change)
    player.bpm, player.bass = 0.0, 0.0
    api_server = api.serve(player, api_port) if api_port else None
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(songs, hub, player))
    server.daemon_threads = True
    threading.Thread(target=brain_thread, args=(songs, hub, fit, rpc, player), daemon=True).start()
    print(f"Fly is ready: open http://localhost:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if rpc:
            rpc.clear()
        if api_server:
            api_server.shutdown()
