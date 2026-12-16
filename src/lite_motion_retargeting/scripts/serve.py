"""Serve datasets on a Rerun catalog server: `uv run serve --datasets <name>=<dataset folder> ...`.

The server registers the base layer of each dataset, its assets, its blueprint, and its span tables on the `time`
timeline. It registers the other layers of a segment when a viewer opens that segment. It listens on 127.0.0.1 only:
reach it through an SSH tunnel, then open it in a Rerun 0.44 viewer with `rerun rerun+http://localhost:<port>`.

A Rerun server reads motion data from disk on demand, but it keeps the index of every registered file in memory: 0.1 MB
for the base layer of a segment, and 1.5 MB for all five layers. It also keeps the file open: raise `ulimit -n` above
the number of segments first. A dataframe query finds only the base layers and the segments that were opened.
"""

import asyncio
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rerun as rr
import tyro
from rerun.catalog import OnDuplicateSegmentLayer
from rerun.experimental.spans import SpanTable

from .. import proxy
from ..recording import LAYERS, recording_path

# Files per registration call.
BATCH = 5000


@dataclass
class Serve:
  """Server options.

  Attributes:
    datasets: `<name>=<dataset folder>` pairs.
    port: The port to listen on.
    segments: A file that lists the segments to serve, one per line. Default: every segment.
  """

  datasets: tuple[str, ...]
  port: int = 51234
  segments: Path | None = None


def main() -> None:
  options = tyro.cli(Serve)
  chosen = set(options.segments.read_text().split()) if options.segments else None
  server = rr.server.Server(host="127.0.0.1")
  client = server.client()
  served = {}
  for pair in options.datasets:
    name, _, folder = pair.partition("=")
    root = Path(folder).resolve()
    dataset = client.create_dataset(name)
    files = sorted(path for path in (root / "base").glob("*.rrd") if chosen is None or path.stem in chosen)
    for first in range(0, len(files), BATCH):
      dataset.register([path.as_uri() for path in files[first : first + BATCH]]).wait()
    print(f"{name}: {len(files)} segments", flush=True)
    served[str(dataset.id)] = dataset, root, {path.stem for path in files}
    for asset in sorted((root / "assets").glob("*.rrd")):
      dataset.register_asset(asset.as_uri())
    if (root / "blueprint.rbl").exists():
      dataset.register_blueprint((root / "blueprint.rbl").as_uri(), name="lite_pro")
    for table in sorted((root / "spans").glob("*.parquet")):
      rows = pq.read_table(table)
      if chosen is not None:
        rows = rows.filter(pc.is_in(rows["rerun_segment_id"], pa.array(sorted(chosen))))
      columns = [
        column
        for column in rows.schema.names
        if not column.startswith("rerun_") and column not in ("time:start", "time:end")
      ]
      spans = SpanTable.create(dataset, "time", name=f"{name}_{table.stem}", schema=rows.select(columns).schema)
      for first in range(0, rows.num_rows, 100_000):
        spans.write(rows.slice(first, 100_000), mode="upsert")
      print(f"{name}: {rows.num_rows} {table.stem} spans", flush=True)

  def register(entry: str, segment: str) -> None:
    dataset, root, segments = served.get(entry, (None, None, ()))
    if segment not in segments:
      return
    layers = [layer for layer in LAYERS[1:] if recording_path(root, layer, segment).exists()]
    if layers:
      uris = [recording_path(root, layer, segment).as_uri() for layer in layers]
      dataset.register(uris, layer_name=layers, on_duplicate=OnDuplicateSegmentLayer.SKIP).wait()

  print(f"ready on 127.0.0.1:{options.port}", flush=True)
  address = server.url().partition("://")[2]
  asyncio.run(proxy.run(options.port, address, lambda *opened: asyncio.to_thread(register, *opened)))
