import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rerun as rr
import tyro
from rerun.catalog import OnDuplicateSegmentLayer
from rerun.experimental.spans import SpanTable

from .. import front
from ..recording import LAYERS, recording_path
from ..web import viewer_pages

BATCH = 5000


@dataclass
class Serve:
  datasets: Annotated[tuple[str, ...], tyro.conf.arg(help="`<name>=<dataset folder>` pairs.")]
  port: Annotated[int, tyro.conf.arg(help="The port to listen on.")] = 51234
  segments: Annotated[
    Path | None, tyro.conf.arg(help="A file that lists the segments to serve, one per line. Default: every segment.")
  ] = None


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
    if (root / "camera.rbl").exists():
      dataset.register_blueprint((root / "camera.rbl").as_uri(), name="camera", set_default=False)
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

  address = server.url().partition("://")[2]
  names = {dataset.name: entry for entry, (dataset, _, _) in served.items()}
  pages = viewer_pages()
  asyncio.run(front.run(options.port, address, lambda *opened: asyncio.to_thread(register, *opened), names, pages))
