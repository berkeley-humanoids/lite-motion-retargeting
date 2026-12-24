import gzip
import socket
import subprocess
import sys
from http.client import HTTPConnection
from urllib.parse import unquote

import pytest
import rerun as rr
from hypothesis import given
from hypothesis import strategies as st
from rerun.catalog import CatalogClient

from lite_motion_retargeting.proxy import OPEN_SEGMENT, segment_id
from lite_motion_retargeting.recording import open_recording

SEGMENTS = ["short", "long" * 40]


@pytest.fixture(scope="module")
def port(tmp_path_factory):
  folder = tmp_path_factory.mktemp("pilot")
  for segment in SEGMENTS:
    for layer in ("base", "viz"):
      with open_recording(folder, layer, segment, {}) as stream:
        stream.log(layer, rr.Points3D([[0, 0, 0]]), static=True)
  with socket.socket() as free:
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
  command = "from lite_motion_retargeting.scripts.serve import main; main()"
  arguments = ["--port", str(port), "--datasets", f"pilot={folder}"]
  with subprocess.Popen([sys.executable, "-c", command, *arguments], stdout=subprocess.PIPE, text=True) as server:
    try:
      assert any(line.startswith("ready") for line in server.stdout)
      yield port
    finally:
      server.kill()


def pilot(port):
  return CatalogClient(f"rerun+http://127.0.0.1:{port}").get_dataset("pilot")


def field(payload):
  n, prefix = len(payload), bytearray([10])
  while n >= 128:
    prefix.append(128 | (n & 127))
    n >>= 7
  return bytes(prefix) + bytes([n]) + payload


def browse(port, method, path, body=None, **headers):
  connection = HTTPConnection("127.0.0.1", port, timeout=20)
  connection.request(method, path, body, {key.replace("_", "-"): value for key, value in headers.items()})
  response = connection.getresponse()
  return response, response.read()


def open_in_browser(port, segment, origin):
  message = field(field(segment.encode()))
  body = b"\0" + len(message).to_bytes(4, "big") + message
  headers = {"content_type": "application/grpc-web+proto", "x_rerun_entry_id": str(pilot(port).id), "origin": origin}
  return browse(port, "POST", OPEN_SEGMENT, body, **headers)


def test_native_open_registers_layers(port):
  dataset, segment = pilot(port), SEGMENTS[0]
  assert sorted(dataset.segment_ids()) == sorted(SEGMENTS)
  entities = {chunk.entity_path for chunk in dataset.segment_store(segment).stream().to_chunks()}
  assert {"/base", "/viz"} <= entities


def test_browser_open_registers_layers(port):
  response, _ = open_in_browser(port, SEGMENTS[1], "http://elsewhere.example")
  assert response.status == 403
  response, body = open_in_browser(port, SEGMENTS[1], f"http://127.0.0.1:{port}")
  assert response.status == 200 and response.headers["content-type"].startswith("application/grpc-web")
  assert b"grpc-status:0" in body.replace(b" ", b"") and b"/viz" in body


def test_browser_gets_the_viewer_and_stable_links(port):
  response, _ = browse(port, "GET", "/")
  assert response.status == 302 and response.headers["location"] == f"/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A{port}"
  response, body = browse(port, "GET", response.headers["location"])
  assert (
    b"re_viewer.js" in gzip.decompress(body) and "connect-src 'self'" in response.headers["content-security-policy"]
  )
  response, _ = browse(port, "GET", f"/pilot/{SEGMENTS[0]}")
  assert unquote(response.headers["location"]).endswith(f"/dataset/{pilot(port).id}?segment_id={SEGMENTS[0]}")
  assert browse(port, "GET", "/missing/take")[0].status == 404


@given(st.integers(1, 2048))
def test_manifest_lengths_cross_varint_boundaries(size):
  name = "a" * size
  assert segment_id(field(field(name.encode()))) == name
