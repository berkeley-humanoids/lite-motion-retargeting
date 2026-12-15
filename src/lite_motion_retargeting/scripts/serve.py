"""Serve datasets on a Rerun catalog server: `uv run serve --datasets <name>=<dataset folder> ...`.

The server registers each layer folder of a dataset, its assets, its blueprint, and its span tables on the `time`
timeline. It listens on 127.0.0.1 only: reach it through an SSH tunnel, then open it in a Rerun 0.44 viewer with
`rerun rerun+http://localhost:<port>`.

The server keeps every registered file open: raise `ulimit -n` above the number of files first. It also keeps about
0.3 MB of memory per file, so serve a sample of a large dataset (`--segments`), not all of it.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rerun as rr
import tyro
from rerun.experimental.spans import SpanTable

from ..recording import LAYERS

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
  server = rr.server.Server(host="127.0.0.1", port=options.port)
  server.__enter__()
  client = server.client()
  for pair in options.datasets:
    name, _, folder = pair.partition("=")
    root = Path(folder).resolve()
    dataset = client.create_dataset(name)
    registered = set()
    for layer in LAYERS:
      files = sorted(path for path in (root / layer).glob("*.rrd") if chosen is None or path.stem in chosen)
      registered |= {path.stem for path in files}
      for first in range(0, len(files), BATCH):
        dataset.register([path.as_uri() for path in files[first : first + BATCH]], layer_name=layer).wait()
      if files:
        print(f"{name}: {len(files)} {layer} recordings", flush=True)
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
      if unknown := set(rows["rerun_segment_id"].to_pylist()) - registered:
        raise ValueError(f"{table}: {len(unknown)} segments have no recording, such as {min(unknown)}")
      spans = SpanTable.create(dataset, "time", name=f"{name}_{table.stem}", schema=rows.select(columns).schema)
      # SpanTable checks the segments of each write with a scan of the segment table, which times out when the
      # dataset has about 700,000 recordings (SEED). The check above against the registered files replaces it.
      spans._check_segments = lambda segment_ids: None  # noqa: SLF001
      for first in range(0, rows.num_rows, 100_000):
        spans.write(rows.slice(first, 100_000), mode="upsert")
      print(f"{name}: {rows.num_rows} {table.stem} spans", flush=True)
  print(f"ready on {server.url()}", flush=True)
  while True:
    time.sleep(3600)
