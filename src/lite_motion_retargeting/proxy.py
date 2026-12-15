"""A gRPC proxy in front of a Rerun catalog server. It registers the layers of a segment when a viewer opens it."""

from collections.abc import AsyncIterator, Awaitable, Callable

import grpc

# The viewer sends this request, with the segment id, when it opens a segment.
OPEN_SEGMENT = "/rerun.cloud.v1alpha1.RerunCloudService/GetRrdManifest"
UNLIMITED = [("grpc.max_receive_message_length", -1), ("grpc.max_send_message_length", -1)]
# gRPC sets these headers itself.
OWN_HEADERS = ("user-agent", "te", "content-type", "grpc-")


def segment_id(request: bytes) -> str:
  """Return the segment id of a GetRrdManifest request: field 1 of field 1, each a tag, a length, and the content."""
  for _ in range(2):
    if request[:1] != b"\n":
      raise ValueError("the request has no segment id")
    length, start = request[1] & 0x7F, 2
    while request[start - 1] & 0x80:
      length |= (request[start] & 0x7F) << 7 * (start - 1)
      start += 1
    request = request[start : start + length]
  return request.decode()


class Proxy(grpc.GenericRpcHandler):
  """Forward every call to the server at `address`. Await `register(entry id, segment id)` before a segment opens."""

  def __init__(self, address: str, register: Callable[[str, str], Awaitable[None]]) -> None:
    self.channel = grpc.aio.insecure_channel(address, options=UNLIMITED)
    self.register = register

  def service(self, details: grpc.HandlerCallDetails) -> grpc.RpcMethodHandler:
    async def forward(requests: AsyncIterator[bytes], context: grpc.aio.ServicerContext) -> AsyncIterator[bytes]:
      headers = [(key, value) for key, value in context.invocation_metadata() if not key.startswith(OWN_HEADERS)]

      async def inspected() -> AsyncIterator[bytes]:
        async for request in requests:
          if details.method == OPEN_SEGMENT:
            await self.register(dict(headers).get("x-rerun-entry-id", ""), segment_id(request))
          yield request

      call = self.channel.stream_stream(details.method)(inspected(), metadata=headers)
      try:
        await context.send_initial_metadata(await call.initial_metadata())
        async for response in call:
          yield response
        context.set_trailing_metadata(await call.trailing_metadata())
      except grpc.aio.AioRpcError as error:
        await context.abort(error.code(), error.details(), error.trailing_metadata())
      finally:
        call.cancel()

    return grpc.stream_stream_rpc_method_handler(forward)


async def run(port: int, address: str, register: Callable[[str, str], Awaitable[None]]) -> None:
  """Serve the proxy on 127.0.0.1:`port` until the process ends."""
  server = grpc.aio.server(options=[*UNLIMITED, ("grpc.so_reuseport", 0)])
  server.add_generic_rpc_handlers((Proxy(address, register),))
  server.add_insecure_port(f"127.0.0.1:{port}")
  await server.start()
  await server.wait_for_termination()
