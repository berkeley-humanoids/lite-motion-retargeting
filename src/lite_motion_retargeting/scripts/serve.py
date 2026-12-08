import io
import os
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import tyro

from .. import SITE_ROOT


class RangeRequestHandler(SimpleHTTPRequestHandler):
    def send_head(self) -> io.BufferedIOBase | None:
        match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        path = self.translate_path(self.path)
        if match is None or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        start = int(match[1])
        stop = min(int(match[2]) + 1, size) if match[2] else size
        if start >= stop:
            self.send_error(416, "Range Not Satisfiable")
            return None
        # A range is one motion of a few hundred kB, so read it whole.
        with open(path, "rb") as file:
            file.seek(start)
            body = file.read(stop - start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return io.BytesIO(body)


def serve(port: int = 8000) -> None:
    """Serve ``site/`` until you stop the server with Ctrl+C.

    Args:
        port: The port to listen on, on all interfaces.
    """
    server = ThreadingHTTPServer(("", port), partial(RangeRequestHandler, directory=str(SITE_ROOT)))
    print(f"Serving {SITE_ROOT} at http://localhost:{port}")
    server.serve_forever()


def main() -> None:
    tyro.cli(serve)
