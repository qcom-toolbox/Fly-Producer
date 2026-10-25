"""Discord Rich Presence over the desktop app's local IPC socket (no extra packages).

Shows "Listening to <song>" with a progress bar while the fly listens.
Uses the Amethyst Music app id unless FLY_DISCORD_ID is set.
"""
import json
import os
import socket
import struct
import threading
import time
import uuid

CLIENT_ID = os.environ.get("FLY_DISCORD_ID", "1548055218577604678")
LISTENING = 2


def _socket_paths():
    dirs = [os.environ.get(v) for v in ("XDG_RUNTIME_DIR", "TMPDIR", "TMP", "TEMP")] + ["/tmp"]
    for d in filter(None, dirs):
        for sub in ("", "snap.discord", "app/com.discordapp.Discord"):
            for i in range(10):
                yield os.path.join(d, sub, f"discord-ipc-{i}")


class Presence:
    def __init__(self):
        self.sock = None
        self.last = 0.0
        self.lock = threading.Lock()  # the brain and the API both update it
        self.connect()

    def connect(self):
        for path in _socket_paths():
            if not os.path.exists(path):
                continue
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(3)
                s.connect(path)
                self.sock = s
                self._send(0, {"v": 1, "client_id": CLIENT_ID})
                reply = self._recv()
                if reply.get("evt") == "READY":
                    user = reply.get("data", {}).get("user", {}).get("username", "?")
                    print(f"Discord: connected as {user}")
                    return True
            except OSError:
                pass
            self.sock = None
        print("Discord: app not running, skipping Rich Presence")
        return False

    def _send(self, op, payload):
        data = json.dumps(payload).encode()
        self.sock.sendall(struct.pack("<II", op, len(data)) + data)

    def _recv(self):
        op, n = struct.unpack("<II", self._read(8))
        return json.loads(self._read(n))

    def _read(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise OSError("discord closed the socket")
            buf += chunk
        return buf

    def _activity(self, activity):
        with self.lock:
            self._set(activity)

    def _set(self, activity):
        if self.sock is None:
            return
        try:
            self._send(1, {"cmd": "SET_ACTIVITY", "args": {"pid": os.getpid(), "activity": activity},
                           "nonce": str(uuid.uuid4())})
            reply = self._recv()
            if reply.get("evt") == "ERROR":
                print("Discord:", reply.get("data", {}).get("message"))
        except OSError:
            self.sock = None

    def listening(self, player, state, force=True):
        """What the fly is listening to, from the shared Player (title, artist, album, clock).
        Discord allows ~5 updates per 20 s, so non-forced updates are throttled."""
        if not force and time.time() - self.last < 15:
            return
        self.last = time.time()
        song, clock = player.song(), player.clock()
        activity = {
            "type": LISTENING,
            "status_display_type": 2,  # "Listening to <track>" in the member list
            "details": (song["title"] or "Unknown track")[:128],
            "state": (f"by {song['artist']} · " if song["artist"] else "")[:60] + state,
            "assets": {"large_image": "logo", "large_text": (song["album"] or "Fly Producer")[:128]},
        }
        if not clock["paused"]:
            activity["timestamps"] = {"start": int(clock["start"] * 1000),
                                      "end": int((clock["start"] + player.duration) * 1000)}
        activity["state"] = activity["state"][:128]
        self._activity(activity)

    def idle(self, text):
        self._activity({"type": LISTENING, "details": "Fly Producer", "state": text[:128],
                        "assets": {"large_image": "logo", "large_text": "real FlyWire fruit-fly brain"}})

    def clear(self):
        self._activity(None)
