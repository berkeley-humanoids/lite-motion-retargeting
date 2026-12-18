"""The server registers the layers of a segment when a client opens it."""

import socket
import subprocess
import sys

import rerun as rr
from hypothesis import given
from hypothesis import strategies as st
from rerun.catalog import CatalogClient

from lite_motion_retargeting.proxy import segment_id
from lite_motion_retargeting.recording import open_recording


def test_open_registers_layers(tmp_path):
  # An id of more than 127 bytes needs two bytes for its length in the request.
  segments = ["short", "long" * 40]
  for segment in segments:
    for layer in ("base", "viz"):
      with open_recording(tmp_path, layer, segment, {}) as stream:
        stream.log(layer, rr.Points3D([[0, 0, 0]]), static=True)
  with socket.socket() as free:
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
  command = "from lite_motion_retargeting.scripts.serve import main; main()"
  arguments = ["--port", str(port), "--datasets", f"pilot={tmp_path}"]
  with subprocess.Popen([sys.executable, "-c", command, *arguments], stdout=subprocess.PIPE, text=True) as server:
    try:
      assert any(line.startswith("ready") for line in server.stdout)
      dataset = CatalogClient(f"rerun+http://127.0.0.1:{port}").get_dataset("pilot")
      assert sorted(dataset.segment_ids()) == sorted(segments)
      for segment in segments:
        entities = {chunk.entity_path for chunk in dataset.segment_store(segment).stream().to_chunks()}
        assert {"/base", "/viz"} <= entities
    finally:
      server.kill()


@given(st.integers(1, 2048))
def test_manifest_lengths_cross_varint_boundaries(size):
  def field(payload):
    n = len(payload)
    prefix = bytearray([10])
    while n >= 128:
      prefix.append(128 | (n & 127))
      n >>= 7
    return prefix + bytes([n]) + payload

  name = "a" * size
  assert segment_id(bytes(field(field(name.encode())))) == name
