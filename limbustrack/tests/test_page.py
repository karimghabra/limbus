"""The live page over HTTP, as a browser and as a stranger on this computer would ask for it. No trained networks."""
import http.client
import json
import re

import cv2
import numpy as np
import pytest

from limbustrack.page import _Viewer

PATHS = ("/", "/video", "/map", "/status")


@pytest.fixture()
def served():
    viewer = _Viewer(96)
    viewer.show(0, np.random.default_rng(0).integers(900, 1100, (64, 96)).astype(np.uint16))
    viewer.take(("placed", 0, dict(kept=True, placed=False, why="")))
    server, address = viewer.serve(0)
    yield server.server_address[1], address
    server.shutdown()
    server.server_close()


def ask(port, path, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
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
