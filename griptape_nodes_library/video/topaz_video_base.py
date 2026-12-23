from __future__ import annotations

import asyncio
import logging
import math
from abc import ABC
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from griptape_nodes.files.file import FileLoadError

from griptape_nodes_library.media import coerce_media_url_or_data_uri, resolve_media_location
from griptape_nodes_library.proxy import GriptapeProxyNode
from griptape_nodes_library.utils.ffmpeg_utils import VideoMetadata, extract_video_metadata_structured

if TYPE_CHECKING:
    from griptape_nodes.exe_types.param_components.artifact_url.public_artifact_url_parameter import (
        PublicArtifactUrlParameter,
    )

logger = logging.getLogger("griptape_nodes")

__all__ = ["TopazVideoBase", "TopazVideoSource"]

# Topaz's source.container enum is exactly mp4/mov/mkv:
# https://developer.topazlabs.com/reference/api-endpoints/video/create-request.md
#
# ffprobe's format_name can't tell these apart -- mp4 and mov both report
# "mov,mp4,m4a,3gp,3g2,mj2", and mkv and webm both report "matroska,webm" (which
# isn't even a valid Topaz value) -- so container is derived from the file
# extension (or, for a data URI, the MIME subtype) instead. See _derive_container.
CONTAINER_BY_TOKEN: dict[str, str] = {
    "mp4": "mp4",
    "m4v": "mp4",
    "mov": "mov",
    "qt": "mov",
    "quicktime": "mov",
    "mkv": "mkv",
    "matroska": "mkv",
    "x-matroska": "mkv",
}

# Assumed when the input carries no extension or MIME subtype at all -- see
# _derive_container for why that case is not an error.
DEFAULT_CONTAINER = "mp4"


@dataclass(frozen=True)
class TopazVideoSource:
    """What Topaz has to be told about the input video, read before it is uploaded."""

    container: str
    frame_count: int
    metadata: VideoMetadata


class TopazVideoBase(GriptapeProxyNode, ABC):
    """Source handling shared by the nodes that send a video to Topaz.

    A subclass creates ``_public_video_url_parameter`` over its own `video` input.
    """

    # A ProRes or 4K result can be several gigabytes.
    STREAMS_HOSTED_OUTPUT = True

    _public_video_url_parameter: PublicArtifactUrlParameter

    # -- lifecycle ---------------------------------------------------------

    async def aprocess(self) -> None:
        try:
            await super().aprocess()
        finally:
            # Only once polling has finished: Topaz fetches the source from this
            # URL when the job starts, so deleting it any earlier would pull the
            # video out from under a queued job.
            await self._public_video_url_parameter.adelete_uploaded_artifact()

    # -- source probing ----------------------------------------------------

    def _probe_source(self, video_input: Any) -> VideoMetadata:
        """Resolve the input to a local path and probe it with ffprobe.

        Resolving through ``File`` first is what makes ``{inputs}/clip.mp4`` macro
        paths work; handing the raw value to ffprobe silently fails for those.
        """
        video_url = coerce_media_url_or_data_uri(video_input, kind="video")
        if not video_url:
            msg = "Could not read the video connected to 'input video'."
            raise ValueError(msg)

        try:
            resolved_path = resolve_media_location(video_url)
        except FileLoadError as e:
            msg = f"Could not resolve the video path {video_url!r}: {e}"
            raise ValueError(msg) from e

        return extract_video_metadata_structured(str(resolved_path))

    def _derive_container(self, video_input: Any) -> str:
        """Map the input video to Topaz's exact ``source.container`` enum (mp4/mov/mkv).

        Deliberately independent of ``_probe_source``/``VideoMetadata``: it only needs
        the raw parameter value, and calling the same cheap, pure
        ``coerce_media_url_or_data_uri`` helper here keeps this check from being
        silently bypassed by tests that stub ``_probe_source`` wholesale.

        Strict about a wrong answer, lenient about no answer. A recognizable but
        unsupported token (``.webm``, ``.avi``) raises, because that input really is
        wrong and failing here costs nothing. A *missing* token -- a raw storage key, a
        signed URL that strips the filename -- carries no signal either way, so it falls
        back to ``DEFAULT_CONTAINER`` rather than reject a URL that Topaz would
        likely have accepted.
        """
        video_url = coerce_media_url_or_data_uri(video_input, kind="video") or ""
        if video_url.startswith("data:"):
            header = video_url.removeprefix("data:").split(",", 1)[0]
            token = header.split(";", 1)[0].split("/", 1)[-1].lower()
        else:
            token = Path(urlsplit(video_url).path).suffix.lstrip(".").lower()

        container = CONTAINER_BY_TOKEN.get(token)
        if container is not None:
            return container

        if token:
            msg = (
                f"Topaz only accepts mp4, mov, or mkv source video, but got {token!r}. Convert the video and try again."
            )
            raise ValueError(msg)

        logger.warning(
            "%s could not determine a container for %s (no extension or MIME subtype); assuming %s.",
            self.name,
            video_url,
            DEFAULT_CONTAINER,
        )
        return DEFAULT_CONTAINER

    @staticmethod
    def _frame_count(metadata: VideoMetadata) -> int:
        """Derive the source frame count, which the proxy requires and never defaults.

        ffprobe omits ``nb_frames`` for plenty of ordinary MP4s, so fall back to
        duration x frame rate rather than letting the request 400 downstream.
        """
        nb_frames = metadata.frame_details.optional_nb_frames
        if nb_frames and nb_frames > 0:
            return nb_frames

        duration = metadata.file_details.optional_duration
        frame_rate = metadata.frame_details.frame_rate
        if duration and duration > 0 and frame_rate > 0:
            return math.ceil(duration * frame_rate)

        return 0

    async def _inspect_source(self, video: Any) -> TopazVideoSource:
        """Check and measure the input video, without uploading it.

        Separate from ``_source_payload`` so a node can reject an unusable clip before
        paying for the upload.
        """
        container = self._derive_container(video)

        # ffprobe is synchronous and can take a moment on a long clip; keep it off
        # the event loop.
        metadata = await asyncio.to_thread(self._probe_source, video)

        frame_count = self._frame_count(metadata)
        if frame_count <= 0:
            msg = (
                "The node could not determine the frame count of the input video. "
                "Topaz requires it, and neither nb_frames nor duration x frame rate was "
                "available from the file."
            )
            raise ValueError(msg)

        return TopazVideoSource(container=container, frame_count=frame_count, metadata=metadata)

    async def _source_payload(self, source: TopazVideoSource) -> dict[str, Any]:
        """Upload the input video and describe it as the payload's ``source``."""
        video_url = await self._public_video_url_parameter.aget_public_url_for_parameter()
        if not video_url:
            msg = "The node could not produce a public URL for the input video."
            raise ValueError(msg)

        metadata = source.metadata
        payload: dict[str, Any] = {
            "container": source.container,
            "frameCount": source.frame_count,
            "frameRate": metadata.frame_details.frame_rate,
            "resolution": {"width": metadata.dimensions.width, "height": metadata.dimensions.height},
            # Topaz fetches the video from this URL itself. `provider` is required and
            # must be one of r2/s3/web-url -- it labels the transport, not the host, so
            # `web-url` is correct for the Azure Blob SAS URL the upload hands back.
            "external": {"provider": "web-url", "presignedUrl": video_url},
        }
        if metadata.file_details.optional_duration:
            payload["duration"] = metadata.file_details.optional_duration
        if metadata.file_details.optional_file_size:
            payload["size"] = metadata.file_details.optional_file_size
        return payload

    # -- failure -----------------------------------------------------------

    def _handle_payload_build_error(self, e: Exception) -> None:
        if isinstance(e, ValueError):
            self._set_safe_defaults()
            self._set_status_results(was_successful=False, result_details=str(e))
            self._handle_failure_exception(e)
            return

        super()._handle_payload_build_error(e)

    def _set_safe_defaults(self) -> None:
        self.parameter_output_values["generation_id"] = ""
        self.parameter_output_values["provider_response"] = None
        self.parameter_output_values["video_output"] = None
