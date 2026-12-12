"""The live page over HTTP, as a browser and as a stranger on this computer would ask for it. No trained networks."""
import html.parser
import http.client
import json
import os
import re
import socket
import urllib.parse
import urllib.request

import cv2
import numpy as np
import pytest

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


class _Refresh(html.parser.HTMLParser):
    to = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and attrs.get("http-equiv") == "refresh":
            self.to = attrs["content"].split("url=", 1)[1]


@pytest.mark.parametrize("fails", [False, True])
def test_the_browser_is_given_a_private_file_that_leads_to_the_page(monkeypatch, fails):
    said, opened = [], []

    def open_(url):
        path = urllib.request.url2pathname(urllib.parse.urlsplit(url).path)
        reader = _Refresh()
        reader.feed(open(path, encoding="utf8").read())
        opened.append((url, path, os.stat(path).st_mode & 0o777, reader.to))

    def finish(self):
        raise RuntimeError("the run failed")

    monkeypatch.setattr(live_page, "LiveTracker", _Tracker)
    monkeypatch.setattr("webbrowser.open", open_)
    if fails:
        monkeypatch.setattr(_Tracker, "finish", finish)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    try:
        assert run_live(_Camera(), port=port, open_browser=True, say=said.append) == ("the network", "the picture", dict(frames=3))
        assert not fails
    except RuntimeError:
        assert fails
    address = said[0].split(": ", 1)[1]
    (url, path, mode, to), token = opened[0], address.split("token=")[1]
    assert address.startswith(f"http://127.0.0.1:{port}/?token=") and to == address
    assert url.startswith("file:") and token not in url
    assert os.name != "posix" or mode == 0o600
    assert not os.path.exists(path)
