"""The live page over HTTP, as a browser and as a stranger on this computer would ask for it. No trained networks."""
import html.parser
import http.client
import io
import json
import os
import pathlib
import re
import socket
import threading
import urllib.parse
import urllib.request

import cv2
import numpy as np
import pytest
import tifffile

from limbustrack import page as live_page
from limbustrack.page import _Viewer, run_live

PATHS = ("/", "/video", "/map", "/status")


@pytest.fixture()
def viewer():
    viewer = _Viewer(96)
    viewer.show(0, np.random.default_rng(0).integers(900, 1100, (64, 96)).astype(np.uint16))
    viewer.take(("placed", 0, dict(kept=True, placed=False, why="")))
    return viewer


@pytest.fixture()
def served(viewer):
    server, address = viewer.serve(0)
    yield server.server_address[1], address
    viewer.close()
    server.shutdown()
    server.server_close()


def ask(port, path, host=None, timeout=20):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.putrequest("GET", path, skip_host=True)
    if host is not None:
        c.putheader("Host", host)
    c.endheaders()
    return c, c.getresponse()


def status(port, path, host="here"):
    c, r = ask(port, path, f"127.0.0.1:{port}" if host == "here" else host)
    r.read() if r.status != 200 else None
    c.close()
    return r.status


def test_the_address_is_on_this_computer_and_carries_a_token_of_its_own(served):
    port, address = served
    assert address.startswith(f"http://127.0.0.1:{port}/?token=") and len(address.split("token=")[1]) >= 32
    viewer = _Viewer(96)
    server, other = viewer.serve(0)
    server.shutdown()
    server.server_close()
    assert other.split("token=")[1] != address.split("token=")[1]


@pytest.mark.parametrize("path", PATHS)
def test_nothing_is_given_without_the_token(served, path):
    port, address = served
    token = address.split("token=")[1]
    assert status(port, path) == 403
    for wrong in ("", "x", token[:-1], token + "x", "%C3%A9", token.swapcase()):
        assert status(port, f"{path}?token={wrong}") == 403, wrong
    assert status(port, f"{path}?other={token}") == 403


@pytest.mark.parametrize("path", PATHS)
def test_nothing_is_given_under_another_name(served, path):
    port, address = served
    token = address.split("token=")[1]
    for host in (None, "example.com", f"example.com:{port}", "127.0.0.1", f"127.0.0.1:{port + 1}", f"127.0.0.1.example.com:{port}"):
        assert status(port, f"{path}?token={token}", host) == 403, host
    assert status(port, f"/status?token={token}", f"localhost:{port}") == 200


def test_with_the_token_the_page_its_status_and_its_pictures_arrive(served):
    port, address = served
    query = address.split("/", 3)[3]
    c, r = ask(port, "/" + query, f"127.0.0.1:{port}")
    page = r.read().decode()
    c.close()
    assert r.status == 200 and r.getheader("Referrer-Policy") == "no-referrer" and r.getheader("Cache-Control") == "no-store"
    asked = re.findall(r"""(?:src="|fetch\(')([^"']+)""", page)        # what the page goes on to ask for
    assert sorted(a.split("?")[0] for a in asked) == ["/map", "/status", "/video"]
    video = next(a for a in asked if a.startswith("/video"))
    for a in asked:
        if a != video and not a.startswith("/map"):
            c, r = ask(port, a, f"127.0.0.1:{port}")
            assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and "text" in json.loads(r.read())
            c.close()
    assert status(port, next(a for a in asked if a.startswith("/map")).replace("/map", "/nothing")) == 404
    c, r = ask(port, video, f"127.0.0.1:{port}")
    assert r.status == 200 and r.getheader("Content-Type").startswith("multipart/x-mixed-replace") and r.getheader("Cache-Control") == "no-store"
    head = b""
    while not head.endswith(b"\r\n\r\n"):
        head += r.read(1)
    picture = cv2.imdecode(np.frombuffer(r.read(int(re.search(rb"Content-Length: (\d+)", head)[1])), np.uint8), cv2.IMREAD_GRAYSCALE)
    c.close()
    assert picture is not None and picture.shape == (64, 96)


def test_the_streams_end_when_the_run_is_over(served, viewer):
    port, address = served
    token = address.split("token=")[1]
    streams = [ask(port, f"{path}?token={token}", f"127.0.0.1:{port}", 3) for path in ("/video", "/map")]   # 3 s: an open stream is not waited for
    assert streams[0][1].read(9) == b"--frame\r\n"                   # the video is being sent; the map has no picture yet
    viewer.close()
    for c, r in streams:
        r.read()
        assert r.isclosed()
        c.close()


class _GoneAway:
    """a connection whose other end has gone: the request was read, and after `sent` pieces nothing more can be written.
    ConnectionAbortedError is what Windows gives for it, ConnectionResetError and BrokenPipeError what others give"""

    def __init__(self, request, sent, error):
        self.request, self.left, self.error = io.BytesIO(request), sent, error

    def makefile(self, *a, **more):
        return self.request

    def sendall(self, data):
        if self.left == 0:
            raise self.error(10053, "the connection was aborted")
        self.left -= 1

    shutdown = close = lambda self, *a: None


@pytest.mark.parametrize("error", [ConnectionAbortedError, ConnectionResetError, BrokenPipeError])
@pytest.mark.parametrize("path, token, sent", [("/", True, 0), ("/", True, 1), ("/status", True, 0), ("/status", True, 1), ("/video", True, 0), ("/video", True, 1),
                                               ("/map", True, 0), ("/", False, 0), ("/video", False, 0), ("/nothing", True, 0)])
def test_a_page_that_went_away_is_no_error(viewer, capsys, error, path, token, sent):
    server, address = viewer.serve(0)
    try:
        port = server.server_address[1]
        ask_for = f"GET {path}?token={address.split('token=')[1] if token else ''} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode()
        gone = _GoneAway(ask_for, sent, error)
        server.process_request_thread(gone, ("127.0.0.1", 50000))      # what the server does with every connection it accepts
        assert gone.left == 0 and capsys.readouterr().err == ""
        assert status(port, f"/status?token={address.split('token=')[1]}") == 200      # and it goes on answering
    finally:
        viewer.close()
        server.shutdown()
        server.server_close()


class _Tracker:
    """stands where the two processes of LiveTracker would: takes every frame, traces nothing"""
    error = behind_s = None
    image, report = "the picture", dict(frames=3)

    def __init__(self, *a, **more):
        pass

    start = close = lambda self: None
    feed = lambda self, frame, due: True

    def finish(self):
        return "the network"


class _Camera:
    height, width, fps = 64, 96, 59.0

    def __iter__(self):
        return iter(np.full((3, 64, 96), 1000, np.uint16))


@pytest.mark.parametrize("last", ["cut short", "another size"])
def test_a_frame_that_cannot_be_read_ends_the_run_with_its_error(monkeypatch, tmp_path, last):
    for k in range(3):
        tifffile.imwrite(tmp_path / f"frame_{k:06d}.tif", np.full((64, 96 if k < 2 or last == "cut short" else 80), 1000, np.uint16))
    if last == "cut short":
        file = tmp_path / "frame_000002.tif"
        file.write_bytes(file.read_bytes()[:-4000])
    fed, closed, ended = [], [], []

    class Tracker(_Tracker):
        def feed(self, frame, due):
            fed.append(frame.shape)
            return True

        def close(self):
            closed.append(True)

    def run():
        try:
            ended.append(run_live(tmp_path, port=0))
        except Exception as e:
            ended.append(e)

    monkeypatch.setattr(live_page, "LiveTracker", Tracker)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(20)
    assert ended and isinstance(ended[0], Exception) and closed and fed == [(64, 96)] * 2


class _Refresh(html.parser.HTMLParser):
    to = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and attrs.get("http-equiv") == "refresh":
            self.to = attrs["content"].split("url=", 1)[1]


@pytest.fixture()
def desk(monkeypatch, tmp_path):
    """a home folder and a temporary folder of the test's own, a tracker that needs no networks, and a browser that only
    notes what it is given: (run, what was said, what was opened, home, temporary folder)"""
    home, temporary, said, opened = tmp_path / "home", tmp_path / "temporary", [], []
    home.mkdir()
    temporary.mkdir()

    def open_(url):
        path = urllib.request.url2pathname(urllib.parse.urlsplit(url).path)
        reader = _Refresh()
        reader.feed(open(path, encoding="utf8").read())
        opened.append((url, pathlib.Path(path), os.stat(path).st_mode & 0o777, reader.to))

    def run():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        try:
            return port, run_live(_Camera(), port=port, open_browser=True, say=said.append)
        finally:
            with socket.socket() as s:                              # the port is free again, however the run ended
                s.bind(("127.0.0.1", port))

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr("tempfile.tempdir", str(temporary))
    monkeypatch.setattr(live_page, "LiveTracker", _Tracker)
    monkeypatch.setattr("webbrowser.open", open_)
    return run, said, opened, home, temporary


@pytest.mark.parametrize("fails", [False, True])
def test_the_browser_is_given_a_private_file_in_the_home_folder_that_leads_to_the_page(monkeypatch, desk, fails):
    run, said, opened, home, temporary = desk

    def finish(self):
        raise RuntimeError("the run failed")

    if fails:
        monkeypatch.setattr(_Tracker, "finish", finish)
        with pytest.raises(RuntimeError, match="the run failed"):
            run()
    else:
        port, result = run()
        assert result == ("the network", "the picture", dict(frames=3)) and said[0].startswith(f"live view: http://127.0.0.1:{port}/?token=")
    address = said[0].split(": ", 1)[1]
    (url, path, mode, to), token = opened[0], address.split("token=")[1]
    assert to == address and url.startswith("file:") and token not in url
    assert path.parent == home and not path.name.startswith(".") and path.suffix == ".html"
    assert os.name != "posix" or mode == 0o600
    assert len(opened) == 1 and not list(home.iterdir()) and not list(temporary.iterdir())


def test_without_a_home_folder_to_write_in_the_file_lies_in_the_temporary_folder(desk):
    run, said, opened, home, temporary = desk
    home.rmdir()
    run()
    url, path, mode, to = opened[0]
    assert path.parent == temporary and to == said[0].split(": ", 1)[1] and (os.name != "posix" or mode == 0o600)
    assert len(opened) == 1 and not list(temporary.iterdir())


def test_without_any_folder_to_write_in_nothing_is_opened_and_the_address_is_said(desk):
    run, said, opened, home, temporary = desk
    home.rmdir()
    temporary.rmdir()
    port, result = run()
    assert result[0] == "the network" and not opened and said[0].startswith(f"live view: http://127.0.0.1:{port}/?token=")


def test_a_file_that_is_gone_before_the_end_does_not_keep_the_run_from_ending(monkeypatch, desk):
    run, said, opened, home, temporary = desk
    gone = []

    def open_(url):
        path = urllib.request.url2pathname(urllib.parse.urlsplit(url).path)
        os.remove(path)
        gone.append(path)

    monkeypatch.setattr("webbrowser.open", open_)
    assert run()[1][0] == "the network" and len(gone) == 1
