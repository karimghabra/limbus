"""Watching the live tracker in a browser page on this computer. The page and its pictures are given only to requests
that carry the run's token, which is part of the address run_live prints.

    run_live("burst_...")               a recording, played at its own speed
    run_live(camera)                    anything with height, width and fps that gives frames when it is iterated
"""
import collections
import contextlib
import html
import http.server
import json
import os
import pathlib
import secrets
import tempfile
import threading
import time
import urllib.parse

import numpy as np

from .live import LiveTracker
from .recording import open_recording

STREAM = "multipart/x-mixed-replace; boundary=frame"
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>limbustrack live</title><style>
body{margin:0;background:#0c1016;color:#e6eaf0;font:15px/1.5 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:16px}
h1{font-size:18px;margin:0 0 8px}h2{font-size:14px;font-weight:500;color:#9aa5b4;margin:14px 0 4px}img{width:100%;display:block;background:#181e27}
#s{font-variant-numeric:tabular-nums}b{font-weight:600}.k{display:inline-block;width:18px;height:3px;vertical-align:middle;margin:0 5px 0 14px}</style>
<main><h1>limbustrack live</h1><div id="s">starting</div>
<div><span class="k" style="background:#4ab4f2;margin-left:0"></span>traced<span class="k" style="background:#ffe066"></span>new or moved in the last 2 s
<span class="k" style="background:#ff5c5c"></span>taken back<span class="k" style="background:#fff"></span>being traced now</div>
<h2>The frames as they arrive</h2><img src="/video?token={token}" alt="Live frames with the traced vessels drawn on them">
<h2>The average of all frames so far</h2><img src="/map?token={token}" alt="Averaged picture with the traced vessels"></main>
<script>setInterval(async()=>{try{document.getElementById('s').textContent=(await (await fetch('/status?token={token}')).json()).text}catch(e){}},500)</script></html>"""


class _Viewer:
    """keeps the newest frame, network and average, and draws them when the page asks"""

    def __init__(self, width):
        self.tracker, self.waiting, self.small, self.top = None, collections.deque(maxlen=200), max(1, round(width / 960)), None
        self.frame = self.update = self.map = None
        self.behind, self.text, self.seq, self.map_seq = None, "warming up", 0, 0
        self.lock, self.closed = threading.Condition(), False

    def close(self):
        """no more pictures come: the pages' streams end"""
        with self.lock:
            self.closed = True
            self.lock.notify_all()

    def show(self, k, frame):
        """a small copy of frame k, drawn when its place is known"""
        import cv2
        H, W = frame.shape
        picture = cv2.resize(np.asarray(frame, np.float32), (W // self.small, H // self.small), interpolation=cv2.INTER_AREA)
        self.top = float(np.quantile(picture[::4, ::4], 0.998)) if self.top is None else self.top
        self.waiting.append((k, np.clip(picture / self.top * 235, 0, 255).astype(np.uint8)))

    def take(self, item):
        with self.lock:
            if item[0] == "placed":                     # frames are shown once it is known where they lie
                k, placement = item[1:3]
                while self.waiting and self.waiting[0][0] < k:
                    self.waiting.popleft()
                if self.waiting and self.waiting[0][0] == k:
                    self.frame, self.seq = (k, placement, self.waiting.popleft()[1]), self.seq + 1
            elif item[0] == "update":
                self.update, self.behind = item[1], self.tracker.behind_s
            elif item[0] == "average":
                self.map, self.map_seq = item[1:], self.map_seq + 1
            u = self.update
            parts = [f"frame {self.frame[0] + 1}"] if self.frame else []
            if self.frame and not self.frame[1]["kept"]:
                parts.append(f"frame left out: {self.frame[1]['why']}")
            if u is not None:
                parts.append(f"{len(u.lines)} lines, {u.length_px() / 1000:.1f} thousand px")
                parts.append("building the first network" if self.behind is None else f"network {self.behind:.1f} s behind the video")
            self.text = "  |  ".join(parts) or self.text
            self.lock.notify_all()

    def video(self):
        import cv2
        from .drawing import draw_update
        k, p, picture = self.frame
        if self.update is None or not p["placed"]:
            return cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(draw_update(self.update, picture, lambda P: self.tracker.to_frame(P, k) / self.small), cv2.COLOR_RGB2BGR)

    def average(self):
        import cv2
        from .drawing import draw_update, grey
        picture = grey(*self.map)
        if self.update is None:
            return cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(draw_update(self.update, picture, lambda P: P / 2), cv2.COLOR_RGB2BGR)

    def serve(self, port):
        """(the server, the address of the page with this run's token)"""
        viewer, token = self, secrets.token_urlsafe(32)

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def handle(self):
                with contextlib.suppress(ConnectionError):          # the page was closed or loaded again
                    super().handle()

            def end_headers(self):
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cache-Control", "no-store")
                super().end_headers()

            def do_GET(self):
                import cv2
                asked = urllib.parse.urlsplit(self.path)
                given = urllib.parse.parse_qs(asked.query).get("token", [""])[0]
                here = self.server.server_address[1]
                if self.headers.get("Host", "").lower() not in (f"127.0.0.1:{here}", f"localhost:{here}") or not secrets.compare_digest(given.encode(), token.encode()):
                    return self.send_error(403)
                if asked.path == "/status":
                    return self.reply("application/json", json.dumps(dict(text=viewer.text)).encode())
                if asked.path == "/":
                    return self.reply("text/html; charset=utf-8", PAGE.replace("{token}", token).encode())
                if asked.path not in ("/video", "/map"):
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", STREAM)
                self.end_headers()
                shown, name, make = -1, "seq" if asked.path == "/video" else "map_seq", viewer.video if asked.path == "/video" else viewer.average
                while not viewer.closed:
                    with viewer.lock:
                        viewer.lock.wait_for(lambda: viewer.closed or getattr(viewer, name) > max(shown, 0), timeout=5)
                    if viewer.closed or getattr(viewer, name) <= max(shown, 0):
                        continue
                    shown = getattr(viewer, name)
                    jpeg = cv2.imencode(".jpg", make(), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(0.03)

            def reply(self, kind, body):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)      # this computer only
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, f"http://127.0.0.1:{server.server_address[1]}/?token={token}"


# -------------------------------------------------------------------- putting it together
def _due(recording):
    """(frame, when it is due or arrived). A recording is read ahead and played at its own speed; a camera sets its own pace"""
    if not hasattr(recording, "__len__"):
        for frame in recording:
            yield np.asarray(frame), time.time()
        return
    import queue
    ahead, stop, start = queue.Queue(maxsize=32), threading.Event(), None

    def put(item):
        while not stop.is_set():
            try:
                return ahead.put(item, timeout=0.2)
            except queue.Full:
                pass

    def read():
        try:
            for frame in recording:
                if stop.is_set():
                    return
                put(np.asarray(frame))
            put(None)
        except Exception as e:
            put(e)

    threading.Thread(target=read, daemon=True).start()
    try:
        k = 0
        while (frame := ahead.get()) is not None:
            if isinstance(frame, Exception):
                raise frame
            start = time.time() + 0.05 if start is None else start
            due = start + k / recording.fps
            time.sleep(max(due - time.time(), 0))
            yield frame, due
            k += 1
    finally:
        stop.set()


def run_live(source, settings=None, device="auto", port=8765, open_browser=False, memory_shares=(None, None), models=None, say=print):
    """trace `source` while its frames arrive. Returns (VesselGraph, MemoryImage, report); the report holds how far the
    network was behind the video, how often it was updated and how many frames were refused or left out"""
    recording = open_recording(source) if isinstance(source, (str, pathlib.Path)) else source
    viewer = _Viewer(recording.width) if port else None
    tracker = LiveTracker(recording.height, recording.width, recording.fps, getattr(recording, "um_per_px", None), settings, device, models, memory_shares,
                          average_every=1.0 if port else None, listen=viewer and viewer.take, name=getattr(recording, "name", "camera"))
    server, forwards = None, []
    try:
        if viewer is not None:
            viewer.tracker = tracker
            server, address = viewer.serve(port)
        tracker.start()
        if port:
            say(f"live view: {address}")
            if open_browser:
                import webbrowser
                # The browser is given a file for this account only, so that the address stays off its command line. A browser
                # that is shut into its own folders still reads plain files of the home folder, but not the temporary folder.
                for folder in (pathlib.Path.home, tempfile.gettempdir):
                    try:
                        file, forward = tempfile.mkstemp(prefix="limbustrack-live-", suffix=".html", dir=folder())
                        forwards.append(forward)
                        with os.fdopen(file, "w", encoding="utf8") as f:
                            f.write(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={html.escape(address)}"><title>limbustrack live</title>')
                    except (OSError, RuntimeError):
                        continue
                    webbrowser.open(pathlib.Path(forward).as_uri())
                    break
        k = 0
        for frame, due in _due(recording):
            if tracker.error:
                break
            if tracker.feed(frame, due):
                if viewer is not None:
                    viewer.show(k, frame)
                k += 1
        graph = tracker.finish()
        return graph, tracker.image, tracker.report
    finally:
        tracker.close()
        for forward in forwards:
            with contextlib.suppress(OSError):
                os.remove(forward)
        if server is not None:
            viewer.close()
            server.shutdown()
            server.server_close()
