"""Helpers for media that lives on this machine: checking a node input and showing it in a widget."""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlparse

from griptape_nodes.common.macro_parser import MacroSyntaxError, ParsedMacro
from griptape_nodes.files.file import File
from griptape_nodes.retained_mode.events.static_file_events import (
    CreateStaticFileDownloadUrlFromPathRequest,
    CreateStaticFileDownloadUrlFromPathResultSuccess,
)
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

__all__ = ["BROWSER_URL_PREFIXES", "browser_url", "validate_url"]

logger = logging.getLogger("griptape_nodes")

BROWSER_URL_PREFIXES = ("http://", "https://", "data:")


def validate_url(url: str) -> bool:
    """Validate that the URL is safe for ffmpeg processing.

    Accepts http, https, and file URLs with a host, and absolute file paths (e.g., resolved from
    project macro paths).
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme in ("http", "https", "file") and parsed.netloc:
            return True
        return Path(url).is_absolute()
    except Exception:
        return False


def browser_url(
    location: object,
    *,
    fallback: str | None = None,
    node_name: str | None = None,
    warn: bool = True,
    refresh: bool = False,
) -> str:
    """Return a URL a widget in the browser can load for a file path, macro path, or URL.

    http, https, and data URLs pass through unchanged, unless `refresh` is set. Then an http(s) URL
    goes to the static server like a path, so a saved URL gets the current port and a Cloud asset
    gets signed. A `file://` URI and a macro path go to the static server as they
    are, so the engine resolves them for the request's workflow; any other path is resolved first.
    When the static server gives no URL, returns `fallback`, or `location` itself when no fallback
    is given, and logs rather than raising. `node_name` names the node in the log message; pass
    `warn=False` to log at debug level, for callers that look up many files at once.

    A location that is not a string has no URL, so it returns `fallback`, or "" when none is given.
    """
    if not isinstance(location, str):
        return "" if fallback is None else fallback
    if not location or location.startswith("data:"):
        return location
    if location.startswith(BROWSER_URL_PREFIXES) and not refresh:
        return location
    default = location if fallback is None else fallback
    log = logger.warning if warn else logger.debug
    prefix = f"{node_name}: " if node_name else ""
    try:
        result = GriptapeNodes.handle_request(
            CreateStaticFileDownloadUrlFromPathRequest(file_path=_static_server_path(location))
        )
    except Exception as e:
        log("%sCould not build a browser URL for %r: %s", prefix, location, e)
        return default
    if isinstance(result, CreateStaticFileDownloadUrlFromPathResultSuccess):
        return result.url
    log("%sThe static server would not serve %r: %s", prefix, location, result.result_details)
    return default


def _static_server_path(location: str) -> str:
    """Return the path to hand the static server: a macro path or file URI as it is, anything else resolved."""
    # File.resolve() decodes a file URI, so an encoded "{" would then parse as a macro.
    if location.startswith("file://"):
        return location
    try:
        if ParsedMacro(location).get_variables():
            return location
    except MacroSyntaxError:
        # A legal filename can carry an unbalanced brace ("photo{1.png"); treat it as a plain path.
        pass
    return File(location).resolve()
