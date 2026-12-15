"""Let ffprobe read a video that arrives inline, as a base64 data URI.

A data URI passed to ffprobe as an argument hits the operating system's limit on one argument (about 128 KB on
Linux), so the probe fails and the node skips its local checks, which makes the same clip pass or fail
depending on whether it arrived as a file or inline. `probe_source` decodes an inline video into a temporary
file for the length of the probe instead.
"""

from __future__ import annotations

import base64
import contextlib
import pathlib
import tempfile
from collections.abc import Iterator

__all__ = ["MAX_INLINE_PROBE_BYTES", "probe_source"]

# The largest inline (base64) video probed locally, in encoded bytes. A bigger one is left to the proxy.
MAX_INLINE_PROBE_BYTES = 64 * 1024 * 1024


@contextlib.contextmanager
def probe_source(location: str) -> Iterator[str]:
    """Yield what ffprobe should be given for `location`: the location itself, or a temporary file for a data URI.

    Raises a ValueError for a data URI that isn't base64, has bad base64, or is over `MAX_INLINE_PROBE_BYTES`.
    The payload is decoded before anything is created, and the file lives in a temporary directory that is
    removed however the block ends, so a failed decode or write leaves nothing behind.
    """
    if not location.startswith("data:"):
        yield location
        return

    header, _, payload = location.partition(",")
    if ";base64" not in header or not payload:
        msg = "Not a base64 data URI."
        raise ValueError(msg)
    if len(payload) > MAX_INLINE_PROBE_BYTES:
        msg = "The inline video is too large to probe here."
        raise ValueError(msg)
    data = base64.b64decode(payload)
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "inline_video"
        path.write_bytes(data)
        yield str(path)
