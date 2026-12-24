import gzip
import hashlib
import socket
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from urllib.error import URLError
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

import aiohttp
from aiohttp import web

from .proxy import OPEN_SEGMENT, segment_id

PAGES = ("/", "/re_viewer.js", "/re_viewer_bg.wasm")
FRAME_HEADER = 5
MAX_REQUEST = 64 * 1024 * 1024
START_TIMEOUT = 30.0
CONNECTION_HEADERS = {"connection", "content-length", "host", "keep-alive", "origin", "transfer-encoding", "upgrade"}
# The page may load and call only this server, so that no motion data or usage report leaves it.
POLICY = (
  "default-src 'self' 'unsafe-inline' 'unsafe-eval' data: blob:; connect-src 'self' data: blob:; "
  "frame-ancestors 'none'; form-action 'none'"
)


def viewer_pages() -> dict[str, tuple[str, bytes]]:
  """Copy the web viewer out of the Rerun package. Its own server listens on every interface, so stop it at once."""
  with socket.socket() as free:
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
  command = f"import sys, rerun; rerun.start_web_viewer_server({port}); sys.stdin.read()"
  with subprocess.Popen([sys.executable, "-c", command], stdin=subprocess.PIPE) as server:
    try:
      deadline, pages = time.monotonic() + START_TIMEOUT, {}
      while len(pages) < len(PAGES):
        path = PAGES[len(pages)]
        try:
          with urlopen(f"http://127.0.0.1:{port}{path}", timeout=START_TIMEOUT) as response:
            pages[path] = response.headers["Content-Type"], gzip.compress(response.read(), 6)
        except URLError:
          if server.poll() is not None or time.monotonic() > deadline:
            raise
          time.sleep(0.05)
      return pages
    finally:
      server.kill()


class Web:
  def __init__(
    self,
    address: str,
    register: Callable[[str, str], Awaitable[None]],
    datasets: dict[str, str],
    pages: dict[str, tuple[str, bytes]],
  ) -> None:
    self.address, self.register, self.datasets, self.pages = address, register, datasets, pages

  def app(self) -> web.Application:
    app = web.Application(client_max_size=MAX_REQUEST)
    app.cleanup_ctx.append(self.connect)
    for path in PAGES[1:]:
      app.router.add_get(path, self.page)
    app.router.add_get("/", self.home)
    app.router.add_get("/{dataset}", self.link)
    app.router.add_get("/{dataset}/{segment}", self.link)
    app.router.add_post("/{service}/{method}", self.call)
    return app

  async def connect(self, app: web.Application):
    timeout = aiohttp.ClientTimeout(total=None)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector, auto_decompress=False) as self.session:
      yield

  async def page(self, request: web.Request) -> web.Response:
    content_type, body = self.pages[request.path]
    headers = {
      "Content-Type": content_type,
      "Content-Encoding": "gzip",
      "Content-Security-Policy": POLICY,
      "Cache-Control": "no-cache",
      "ETag": f'"{hashlib.sha256(body).hexdigest()[:16]}"',
    }
    if request.headers.get("If-None-Match") == headers["ETag"]:
      return web.Response(status=304, headers=headers)
    return web.Response(body=body, headers=headers)

  async def home(self, request: web.Request) -> web.Response:
    if "url" not in request.query:
      return self.viewer(request, "")
    return await self.page(request)

  async def link(self, request: web.Request) -> web.Response:
    entry = self.datasets.get(request.match_info["dataset"])
    if entry is None:
      raise web.HTTPNotFound(text=f"datasets: {', '.join(sorted(self.datasets))}")
    segment = request.match_info.get("segment")
    return self.viewer(request, f"/dataset/{entry}" + (f"?segment_id={quote(segment, safe='')}" if segment else ""))

  @staticmethod
  def viewer(request: web.Request, path: str) -> web.Response:
    target = quote(f"rerun+http://{request.host}{path}", safe="")
    return web.Response(status=302, headers={"Location": f"/?url={target}"})

  async def call(self, request: web.Request) -> web.StreamResponse:
    if urlsplit(request.headers.get("Origin", "")).netloc != request.host:
      raise web.HTTPForbidden(text="only the viewer page of this server may call it")
    body = await request.read()
    if request.path == OPEN_SEGMENT:
      await self.register(request.headers.get("x-rerun-entry-id", ""), segment_id(body[FRAME_HEADER:]))
    headers = [(key, value) for key, value in request.headers.items() if key.lower() not in CONNECTION_HEADERS]
    async with self.session.post(f"http://{self.address}{request.path}", data=body, headers=headers) as answer:
      response = web.StreamResponse(status=answer.status)
      for key, value in answer.headers.items():
        if key.lower() not in CONNECTION_HEADERS:
          response.headers.add(key, value)
      await response.prepare(request)
      async for chunk in answer.content.iter_any():
        await response.write(chunk)
      await response.write_eof()
      return response


async def start(handler: Web) -> tuple[web.AppRunner, int]:
  runner = web.AppRunner(handler.app(), handler_cancellation=True, access_log=None)
  await runner.setup()
  await web.TCPSite(runner, "127.0.0.1", 0).start()
  return runner, runner.addresses[0][1]
