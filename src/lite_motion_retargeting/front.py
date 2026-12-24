import asyncio
from collections.abc import Awaitable, Callable

from . import proxy, web

HTTP2 = b"PRI "
BUFFER = 1024 * 1024


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
  while data := await reader.read(BUFFER):
    writer.write(data)
    await writer.drain()
  writer.write_eof()


async def run(
  port: int,
  address: str,
  register: Callable[[str, str], Awaitable[None]],
  datasets: dict[str, str],
  pages: dict[str, tuple[str, bytes]],
) -> None:
  """Serve native viewers, which speak HTTP/2, and browsers, which speak HTTP/1.1, on the same port."""
  native, native_port = await proxy.start(address, register)
  browser, browser_port = await web.start(web.Web(address, register, datasets, pages))

  async def connected(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    upstream = None
    try:
      first = await reader.readexactly(len(HTTP2))
      target = native_port if first == HTTP2 else browser_port
      answers, upstream = await asyncio.open_connection("127.0.0.1", target, limit=BUFFER)
      upstream.write(first)
      async with asyncio.TaskGroup() as group:
        group.create_task(_copy(reader, upstream))
        group.create_task(_copy(answers, writer))
    except* OSError, asyncio.IncompleteReadError:
      pass
    finally:
      writer.close()
      if upstream is not None:
        upstream.close()

  try:
    async with await asyncio.start_server(connected, "127.0.0.1", port, limit=BUFFER) as server:
      print(f"ready on 127.0.0.1:{port}", flush=True)
      await server.serve_forever()
  finally:
    await browser.cleanup()
    await native.stop(None)
