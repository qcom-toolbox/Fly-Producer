"""Song-info & control API, same as Amethyst Music Desktop's (and so Pear Music
Desktop's): what the fly is listening to, plus play/pause/next/previous/seek.

    GET  /api/v1/song          title, artist, album, imageSrc, elapsedSeconds, isPaused (+ songDuration)
    POST /api/v1/play | pause | toggle-play | next | previous
    POST /api/v1/seek-to       {"seconds": number}

Default port 26538 on 127.0.0.1 only, no auth, so anything already built for
Amethyst / Pear (like Lyrics-Player-GUI) can follow the fly unchanged.
"""
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_PORT = 26538
CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
}


def read_tags(path):
    """Title / artist / album from the file's tags (falls back to 'Artist - Title' filenames) + cover bytes."""
    tags = {}
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=title,artist,album",
                              "-of", "json", path], capture_output=True, text=True, timeout=10).stdout
        tags = {k.lower(): v for k, v in json.loads(out).get("format", {}).get("tags", {}).items()}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    stem = os.path.splitext(os.path.basename(path))[0]
    artist, _, title = stem.partition(" - ")
    if not title:
        artist, title = "", stem
    cover = None
    try:
        cover = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-an", "-c:v", "copy", "-frames:v", "1",
                                "-f", "image2pipe", "-"], capture_output=True, timeout=10).stdout or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"title": tags.get("title") or title, "artist": tags.get("artist") or artist,
            "album": tags.get("album") or "", "cover": cover}


class Player:
    """What's playing and where, shared by the brain, the page, Discord and the API.

    The song clock is wall time: position = now - t0 while playing. The brain
    paces itself to it, the page's audio follows it, and controls move it.
    """

    def __init__(self, on_change=None):
        self.lock = threading.Lock()
        self.on_change = on_change or (lambda p, seek: None)
        self.i = -1
        self.info = {"title": "", "artist": "", "album": "", "cover": None}
        self.cover_url = None
        self.duration = 0.0
        self.t0 = time.time()
        self.paused = True
        self.paused_pos = 0.0
        self.jump = None  # "next", "previous" or seconds to seek to

    def position(self):
        with self.lock:
            return self._pos()

    def _pos(self):
        pos = self.paused_pos if self.paused else time.time() - self.t0
        return min(max(0.0, pos), self.duration)

    def load(self, i, info, duration, t0, cover_url):
        with self.lock:
            self.i, self.info, self.duration, self.cover_url = i, info, duration, cover_url
            self.t0, self.paused, self.paused_pos, self.jump = t0, False, 0.0, None
        self.on_change(self, False)

    def finish(self):
        """Playlist over: report nothing playing, like Amethyst with no track."""
        with self.lock:
            self.i, self.info, self.cover_url = -1, {"title": "", "artist": "", "album": "", "cover": None}, None
            self.duration, self.paused, self.paused_pos, self.jump = 0.0, True, 0.0, None

    def take_jump(self):
        with self.lock:
            j, self.jump = self.jump, None
            return j

    def play(self):
        with self.lock:
            if not self.paused:
                return
            self.t0, self.paused = time.time() - self.paused_pos, False
        self.on_change(self, False)

    def pause(self):
        with self.lock:
            if self.paused:
                return
            self.paused_pos, self.paused = self._pos(), True
        self.on_change(self, False)

    def toggle(self):
        (self.play if self.paused else self.pause)()

    def seek(self, seconds):
        with self.lock:
            s = min(max(0.0, float(seconds)), max(0.0, self.duration - 0.5))
            if self.paused:
                self.paused_pos = s
            else:
                self.t0 = time.time() - s
            self.jump = s
        self.on_change(self, True)

    def next(self):
        with self.lock:
            self.jump = "next"

    def previous(self):
        if self.position() > 3 or self.i <= 0:  # like every player: restart first, go back on a second press
            self.seek(0)
        else:
            with self.lock:
                self.jump = "previous"

    def clock(self):
        with self.lock:
            return {"start": self.t0, "paused": self.paused, "pos": self._pos()}

    def song(self):
        with self.lock:
            return {
                "title": self.info["title"],
                "artist": self.info["artist"],
                "album": self.info["album"] or None,
                "imageSrc": self.cover_url,
                "elapsedSeconds": round(self._pos(), 2) if self.i >= 0 else 0,
                "isPaused": self.paused if self.i >= 0 else True,
                "songDuration": round(self.duration, 2),
            }


def handle(h, player):
    """Serve an API request on any BaseHTTPRequestHandler. Returns False if it isn't an API route."""
    path = h.path.split("?")[0]
    if h.command == "OPTIONS":
        _reply(h, 204)
        return True
    if not path.startswith("/api/v1/"):
        return False
    if h.command == "GET" and path == "/api/v1/song":
        _reply(h, 200, player.song())
        return True
    actions = {"/api/v1/play": player.play, "/api/v1/pause": player.pause, "/api/v1/toggle-play": player.toggle,
               "/api/v1/next": player.next, "/api/v1/previous": player.previous}
    if h.command == "POST" and path in actions:
        actions[path]()
        _reply(h, 204)
        return True
    if h.command == "POST" and path == "/api/v1/seek-to":
        try:
            n = int(h.headers.get("Content-Length") or 0)
            if n > 1024:
                raise ValueError
            seconds = json.loads(h.rfile.read(n) or b"{}").get("seconds")
        except (ValueError, AttributeError):
            _reply(h, 400, {"error": "invalid JSON body"})
            return True
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
            _reply(h, 400, {"error": "expected a numeric 'seconds' field"})
            return True
        player.seek(seconds)
        _reply(h, 204)
        return True
    _reply(h, 404, {"error": "not found"})
    return True


def _reply(h, status, body=None):
    data = json.dumps(body).encode() if body is not None else b""
    h.send_response(status)
    for k, v in CORS.items():
        h.send_header(k, v)
    if body is not None:
        h.send_header("Content-Type", "application/json; charset=utf-8")
    h.send_header("Content-Length", str(len(data)))
    h.end_headers()
    if data:
        h.wfile.write(data)


def serve(player, port=DEFAULT_PORT):
    """Start the API server in the background. Returns the server, or None if the port is taken."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _any(self):
            if not handle(self, player):
                _reply(self, 404, {"error": "not found"})

        do_GET = do_POST = do_OPTIONS = _any

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as e:
        print(f"API: port {port} is busy ({e.strerror}), is Amethyst or Pear running? Skipping the API.")
        return None
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"API: http://127.0.0.1:{port}/api/v1/song  (Amethyst/Pear compatible)")
    return server
