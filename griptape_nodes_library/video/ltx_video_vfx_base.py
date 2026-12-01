"""Shared base for the LTX VFX nodes (compositing and shot edit).

The endpoints take a source video and return a video, so they share the model dropdown, the
video input and its upload, the ffprobe step, the output and status parameters, and result saving.
Each node adds its own inputs, limits and payload.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import urllib.parse
import uuid
from typing import Any, ClassVar, NamedTuple

from griptape.artifacts import video_url_artifact
from griptape_nodes.exe_types import core_types
from griptape_nodes.exe_types.param_components import model_access_component, project_file_parameter
from griptape_nodes.exe_types.param_components.artifact_url import public_artifact_url_parameter
from griptape_nodes.exe_types.param_types import parameter_dict, parameter_string, parameter_video
from griptape_nodes.files import file as file_module
from PIL import Image

from griptape_nodes_library import media, proxy

# A name import, because tests/unit/proxy/test_migrated_node_wiring.py only recognises `kind=ArtifactKind.<MEMBER>`.
from griptape_nodes_library.proxy import ArtifactKind
from griptape_nodes_library.utils import ffmpeg_utils
from griptape_nodes_library.video import public_video_url_mixin

logger = logging.getLogger("griptape_nodes")

__all__ = ["DEFAULT_MODEL", "INPUT_VIDEO_LABEL", "LTXVideoVfxBase", "VideoProbe"]

# The VFX endpoints are served under the bare `ltx` model name, so the proxy id is
# `ltx:<operation>`, like the Alpha Gen, Upscale and Reframe nodes.
DEFAULT_MODEL = "ltx"
INPUT_VIDEO_LABEL = "input video"

# Container durations carry rounding (20 s at 24 fps can read 20.02), so duration limits allow a margin.
DURATION_TOLERANCE_SECONDS = 0.1
# Frame rates are averaged by ffprobe (29.97 can read 29.970030), so rate limits allow a margin too.
FRAME_RATE_TOLERANCE = 0.01
# Input limits per the LTX input-formats docs. Sizes use binary megabytes, the larger reading, so a file is
# only rejected when it is clearly over.
# A data URI image is capped at 7 MB on the encoded string, so 7 MB x 3/4 once decoded.
MAX_IMAGE_DATA_URI_SIZE_BYTES = 7 * 1024 * 1024 * 3 // 4
# An image sent by URL or upload is capped at 15 MB.
MAX_IMAGE_FILE_SIZE_BYTES = 15 * 1024 * 1024
IMAGE_MIME_TYPES = ("image/png", "image/jpeg", "image/webp")
# Extensions of other image formats that mean the file is not a PNG, JPEG or WEBP. Other extensions
# (including none) are let through, because a URL's path doesn't reliably say what it serves.
OTHER_IMAGE_EXTENSIONS = frozenset(
    {".gif", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif", ".svg", ".ico", ".jp2", ".psd", ".raw", ".jfif"}
)
ACCEPTED_VIDEO_CODECS = frozenset({"h264", "hevc"})
# ffprobe names a format by every container it could be: MP4 and MOV share "mov,mp4,m4a,3gp,3g2,mj2".
ACCEPTED_VIDEO_FORMATS = frozenset({"mov", "mp4", "matroska"})
# Two frame-rate readings that differ by more than this share mark a variable-frame-rate video. It is loose
# on purpose: a few dropped frames in a short constant-rate clip move the average by a percent or two.
VARIABLE_FRAME_RATE_TOLERANCE = 0.05
# Ratios of the real to the average frame rate that are not variable frame rate: field-coded interlaced video
# (PAFF) reads as 2 and soft-telecined film as 1.25. A reading within 1% of one of these is let through.
BENIGN_FRAME_RATE_RATIOS = (2.0, 1.25)
BENIGN_RATIO_TOLERANCE = 0.01
# A keyframe image's displayed aspect ratio must be within this share of the source video's.
KEYFRAME_ASPECT_RATIO_TOLERANCE = 0.01
# The EXIF orientation values that turn an image a quarter turn (transposed or rotated), swapping its sides.
EXIF_ORIENTATION_TAG = 0x0112
EXIF_QUARTER_TURN_ORIENTATIONS = frozenset({5, 6, 7, 8})
MB = 1024 * 1024
# Headers that tell the proxy the input's size, so it can hold credits for the run before the output exists.
INPUT_DURATION_HEADER = "X-GTC-Proxy-Input-Duration"
INPUT_WIDTH_HEADER = "X-GTC-Proxy-Input-Width"
INPUT_HEIGHT_HEADER = "X-GTC-Proxy-Input-Height"
# LTX rejects a request body over 32 MB with a 413. Binary megabytes are the larger reading, like the limits above.
MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024


class VideoProbe(NamedTuple):
    """Probed input properties.

    For a quarter-turned video, width and height are swapped to the dimensions the viewer sees, so
    they match the orientation the API judges. Limits that use the long and short sides are unaffected.
    """

    width: int
    height: int
    frames: int
    duration_seconds: float
    frame_rate: float
    # Left at their defaults when ffprobe doesn't report them, which keeps the matching checks permissive.
    codec_name: str = ""
    format_name: str = ""
    size_bytes: int = 0
    variable_frame_rate: bool = False
    # The frame size as a player shows it: the coded size scaled by a non-square pixel aspect ratio, then
    # turned upright. 0 means unknown, which reads as the coded size. Only the aspect check uses it.
    display_width: int = 0
    display_height: int = 0

    @property
    def displayed_size(self) -> tuple[int, int]:
        return (self.display_width or self.width, self.display_height or self.height)

    @property
    def long_side(self) -> int:
        return max(self.width, self.height)

    @property
    def short_side(self) -> int:
        return min(self.width, self.height)


def detect_image_mime_type(head: bytes) -> str | None:
    """Return the MIME type of a PNG, JPEG or WEBP file from its first bytes, or None for anything else."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return None


def _positive_rate(fraction: str) -> float:
    """Return an ffprobe frame-rate fraction ("30000/1001") as a number, or 0.0 when it is absent or unusable."""
    rate = ffmpeg_utils.parse_fraction_string(fraction or "")
    return rate if rate > 0 else 0.0


def _has_benign_rate_ratio(average: float, real: float) -> bool:
    """Whether the real rate is the average times 2 or 1.25 (within 1%), as field-coded interlaced and soft-telecined video are."""
    ratio = max(average, real) / min(average, real)
    return any(abs(ratio - benign) / benign <= BENIGN_RATIO_TOLERANCE for benign in BENIGN_FRAME_RATE_RATIOS)


def is_variable_frame_rate(average: float, real: float) -> bool:
    """Whether the average and real frame rates are both known and clearly disagree.

    They disagree when they differ by more than 5%, unless their ratio is within 1% of 2 or 1.25, which
    interlaced and soft-telecined video produce. A missing (zero) rate never counts as variable, so a video
    that can't be judged is let through.
    """
    if average <= 0 or real <= 0:
        return False
    if abs(average - real) / max(average, real) <= VARIABLE_FRAME_RATE_TOLERANCE:
        return False
    return not _has_benign_rate_ratio(average, real)


def nominal_frame_rate(average: float, real: float) -> float:
    """Return the video's nominal frame rate from its average and real rates, or 0.0 when neither is known.

    This is the real rate when it is known, else the average. The average moves with a single timestamp
    hiccup (7200/239 for a 30 fps clip), so it would wrongly fail a frame-rate range check.

    The exception is a real rate that is 2 or 1.25 times the average. That is the field rate of interlaced
    video (59.94 for 29.97 fps) or the pulldown rate of soft-telecined film (29.97 for 23.976 fps), and the
    average is the rate the frames are shown at.
    """
    if average > 0 and real > 0 and _has_benign_rate_ratio(average, real):
        return average
    return real or average


def video_probe_from_metadata(metadata: ffmpeg_utils.VideoMetadata) -> VideoProbe | None:
    """Turn the library's video metadata into a `VideoProbe`, or None when it has no usable frame size.

    This is where ffprobe's numbers are corrected for the LTX limits: a stream-copy trim's frame count, the
    duration of a file with several streams, the nominal frame rate, and the displayed size.
    """
    file_details = metadata.file_details
    dimensions = metadata.dimensions
    frame_details = metadata.frame_details

    # The metadata reader reports the size a player shows, with a quarter-turned video's sides already swapped.
    width, height = dimensions.width, dimensions.height
    if width <= 0 or height <= 0:
        return None
    # A non-square pixel (an anamorphic 1440x1080 with a 4:3 pixel shows as 1920x1080) widens the shown picture.
    # It applies to the stored frame, so undo the turn, scale the stored width, then turn the result upright.
    quarter_turned = bool(dimensions.optional_quarter_turned)
    stored_width, stored_height = (height, width) if quarter_turned else (width, height)
    sample_aspect_ratio = ffmpeg_utils.parse_sample_aspect_ratio(dimensions.optional_sample_aspect_ratio)
    display_width, display_height = round(stored_width * sample_aspect_ratio), stored_height
    if quarter_turned:
        display_width, display_height = display_height, display_width

    average = _positive_rate(frame_details.avg_frame_rate)
    real = _positive_rate(frame_details.r_frame_rate)
    frame_rate = nominal_frame_rate(average, real)
    # The average rate is frames over duration, so it is the one to turn a duration into a frame count.
    average_rate = average or frame_rate

    # The container's duration is the longest stream's, so it is the video's only when the video is the only
    # stream. A file whose stream count isn't reported is taken as having one.
    duration = file_details.optional_stream_duration or 0.0
    if duration <= 0 and (file_details.optional_stream_count or 1) == 1:
        duration = file_details.optional_format_duration or 0.0
        duration = max(duration, 0.0)

    frames = max(frame_details.optional_nb_frames or 0, 0)
    if duration > 0 and average_rate > 0:
        # A stream-copy trim keeps the samples an edit list hides, which nb_frames still counts.
        from_duration = round(duration * average_rate)
        frames = min(frames, from_duration) if frames > 0 else from_duration
    if duration <= 0 and frames > 0 and average_rate > 0:
        duration = frames / average_rate

    return VideoProbe(
        width,
        height,
        frames,
        duration,
        frame_rate,
        codec_name=str(file_details.codec_name or "").lower(),
        format_name=str(file_details.optional_format_name or "").lower(),
        size_bytes=max(file_details.optional_file_size or 0, 0),
        variable_frame_rate=is_variable_frame_rate(average, real),
        display_width=display_width,
        display_height=display_height,
    )


class LTXVideoVfxBase(public_video_url_mixin.PublicVideoUrlMixin, proxy.GriptapeProxyNode):
    """Base for LTX nodes that turn one source video into a new video through the Griptape Cloud proxy.

    Subclasses set the class attributes below, call the `_add_*` helpers from `__init__` in the order
    the parameters should appear, and implement `_build_payload`.
    """

    SERVICE_NAME = "Griptape"
    API_KEY_NAME = "GT_CLOUD_API_KEY"
    DEFAULT_MAX_ATTEMPTS = 240
    # Griptape Cloud downloads a URL input (up to 200 MB) to check and bill it while handling the
    # create call, allowing up to 150 s for that download, so wait longer than that for the response.
    SUBMIT_TIMEOUT_SECONDS = 200

    # The latest run's probe of the input video, or None when it couldn't be probed.
    _input_probe: VideoProbe | None = None

    # The most a video may weigh when sent by URL or upload. A data URI is held to its own 15 MB limit.
    MAX_VIDEO_BYTES: ClassVar[int]
    # The verb in the "Connect a video to 'input video' to ..." message, such as "composite".
    ACTION_VERB: ClassVar[str]
    # The operation half of the proxy model id, such as "video-compositing".
    API_OPERATION: ClassVar[str]
    # What the model dropdown and the video input say they are for.
    MODEL_TOOLTIP: ClassVar[str]
    VIDEO_TOOLTIP: ClassVar[str]
    # The output file's default name and the past-tense verb for save messages ("composited").
    OUTPUT_FILENAME: ClassVar[str]
    OUTPUT_ACTION: ClassVar[str]
    # Wording for the output tooltip and the status parameters.
    OUTPUT_TOOLTIP: ClassVar[str]
    STATUS_TOPIC: ClassVar[str]

    def _add_model_parameter(self) -> None:
        model_param = parameter_string.ParameterString(
            name="model",
            default_value=DEFAULT_MODEL,
            tooltip=self.MODEL_TOOLTIP,
            allowed_modes={core_types.ParameterMode.INPUT, core_types.ParameterMode.PROPERTY},
        )
        self.add_parameter(model_param)
        # License-policy dropdown: the component adds Options + refresh Button traits and
        # marks the models the license denies; the proxy base refuses a denied selection.
        self._model_access = model_access_component.ModelAccessComponent(
            node=self,
            parameter=model_param,
            model_choices=[DEFAULT_MODEL],
            default_model=DEFAULT_MODEL,
        )

    def _add_video_parameter(self) -> None:
        self.add_parameter(
            parameter_video.ParameterVideo(
                name="video",
                tooltip=self.VIDEO_TOOLTIP,
                allowed_modes={core_types.ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": INPUT_VIDEO_LABEL},
            )
        )

    def _add_output_parameters(self) -> None:
        self.add_parameter(
            parameter_dict.ParameterDict(
                name="provider_response",
                tooltip="Response from API (latest polling response)",
                allowed_modes={core_types.ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            parameter_video.ParameterVideo(
                name="video_url",
                tooltip=self.OUTPUT_TOOLTIP,
                allowed_modes={core_types.ParameterMode.OUTPUT, core_types.ParameterMode.PROPERTY},
                settable=False,
                ui_options={"pulse_on_run": True},
            )
        )

        self._output_file = project_file_parameter.ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename=self.OUTPUT_FILENAME,
        )
        self._output_file.add_parameter()

        self._create_status_parameters(
            result_details_tooltip=f"Details about the {self.STATUS_TOPIC} result or any errors",
            result_details_placeholder=f"{self.STATUS_TOPIC.capitalize()} status and details will appear here.",
            parameter_group_initially_collapsed=True,
        )

    def _get_api_model_id(self) -> str:
        return f"{self._get_selected_model_id()}:{self.API_OPERATION}"

    # Video input ------------------------------------------------------------------------------

    @staticmethod
    def _extract_input_video_url(video_input: Any) -> str | None:
        return media.coerce_media_url_or_data_uri(video_input, kind="video")

    def _probe_video(self, video_url: str) -> VideoProbe | None:
        """Probe a video URL or data URI. Returns None when it can't be probed, which leaves it for the API to judge."""
        try:
            # Project-saved inputs carry macro paths like {outputs}/clip.mp4 that ffprobe can't open
            location = media.resolve_media_location(video_url)
            metadata = ffmpeg_utils.extract_video_metadata_structured(location)
        except (
            file_module.FileLoadError,
            # ffprobe failed, timed out or printed nothing usable.
            ValueError,
            # The ffmpeg tools aren't installed.
            RuntimeError,
            # An argument list too long for ffprobe (a big data URI is passed as an argument), or the binary missing.
            OSError,
            # A stream the metadata reader can't make sense of (a required field missing, or a zero height).
            KeyError,
            ZeroDivisionError,
        ) as e:
            logger.debug("%s ffprobe failed to probe video: %s", self.name, ffmpeg_utils.describe_ffmpeg_failure(e))
            return None
        return video_probe_from_metadata(metadata)

    async def _probe_and_check_video(self, video: Any) -> VideoProbe | None:
        """Check a video is connected and, when it can be probed, that it fits the limits. Returns the probe, if any.

        A video that cannot be probed is left for the proxy to judge.
        """
        self._input_probe = None
        if not video:
            msg = f"Connect a video to '{INPUT_VIDEO_LABEL}' to {self.ACTION_VERB}."
            raise core_types.NodeError(msg)

        video_url = self._extract_input_video_url(video)
        if not video_url:
            return None

        # ffprobe is a blocking subprocess, so keep it off the event loop.
        probed = await asyncio.to_thread(self._probe_video, video_url)
        if probed is not None:
            self._check_video_input(probed)
        # Kept for the create request's headers, so the proxy gets the numbers the checks used.
        self._input_probe = probed
        return probed

    def _extra_submit_headers(self) -> dict[str, str]:
        """Tell the proxy the input video's duration and frame size, leaving out whatever is unknown.

        The size is the upright coded size the side-limit checks use, not the pixel-aspect-corrected one.
        """
        probed = self._input_probe
        if probed is None:
            return {}
        headers: dict[str, str] = {}
        if probed.duration_seconds > 0:
            headers[INPUT_DURATION_HEADER] = format(probed.duration_seconds, ".6f").rstrip("0").rstrip(".")
        if probed.width > 0 and probed.height > 0:
            headers[INPUT_WIDTH_HEADER] = str(probed.width)
            headers[INPUT_HEIGHT_HEADER] = str(probed.height)
        return headers

    def _check_video_input(self, probed: VideoProbe) -> None:
        """Raise a NodeError when the probed video breaks a limit shared by the LTX VFX endpoints, or the node's own.

        Anything the probe didn't report is let through for the API to judge.
        """
        self._check_video_format(probed)
        self._check_video_size(probed)
        self._check_limits(probed)

    @staticmethod
    def _check_limits(probed: VideoProbe) -> None:
        """Check the limits of one endpoint. Each node overrides this."""
        raise NotImplementedError

    @staticmethod
    def _check_video_format(probed: VideoProbe) -> None:
        label = INPUT_VIDEO_LABEL
        convert = "Convert it to H.264 MP4 and try again."
        accepted = "LTX accepts H.264 or H.265 video in an MP4, MOV or MKV file."
        if probed.codec_name and probed.codec_name not in ACCEPTED_VIDEO_CODECS:
            msg = f"The video in '{label}' uses the '{probed.codec_name}' codec. {accepted} {convert}"
            raise core_types.NodeError(msg)
        formats = {name.strip() for name in probed.format_name.split(",")}
        if probed.format_name and not formats & ACCEPTED_VIDEO_FORMATS:
            msg = f"The video in '{label}' is in a '{probed.format_name}' container. {accepted} {convert}"
            raise core_types.NodeError(msg)
        if probed.variable_frame_rate:
            msg = (
                f"The video in '{label}' has a variable frame rate, but LTX needs a constant one. "
                "Re-encode it at a constant frame rate (for example 24 or 30 fps) and try again."
            )
            raise core_types.NodeError(msg)

    def _check_video_size(self, probed: VideoProbe) -> None:
        if probed.size_bytes > self.MAX_VIDEO_BYTES:
            msg = (
                f"The video in '{INPUT_VIDEO_LABEL}' is {probed.size_bytes / MB:.1f} MB, over the "
                f"{self.MAX_VIDEO_BYTES // MB} MB limit. Trim it or lower its bitrate and try again."
            )
            raise core_types.NodeError(msg)

    async def _prepare_video_data_uri_async(self, video_input: Any) -> str | None:
        """Convert video input to a base64 data URI."""
        return await media.prepare_media_data_uri(video_input, kind="video", node_name=self.name)

    async def _process_generation(self) -> None:
        self._reset_video_uploads()
        self._input_probe = None
        try:
            await super()._process_generation()
        finally:
            await self._cleanup_video_uploads()

    async def _resolve_input_video_uri(self, video: Any) -> str:
        """Resolve the video input to a public URL or data URI, warning when the proxy must fetch a third-party link."""
        video_uri = await self._resolve_video_uri(video)
        self._warn_if_proxy_downloads_external_url(video, video_uri)
        return video_uri

    def _warn_if_proxy_downloads_external_url(self, video: Any, video_uri: str) -> None:
        """Tell the user submission may be slow when the proxy must fetch a third-party URL first.

        Griptape Cloud downloads a URL input to check and bill it before submitting. Local files are
        uploaded to Griptape storage, which serves quickly, but an already-public URL is passed through
        and fetched from its own host, which can take minutes for a large file on a slow server.
        """
        # The mixin passes an already-public https URL through unchanged and uploads anything else,
        # so the proxy fetches from a third-party host exactly when the URI sent is the user's own URL.
        connected = media.coerce_media_url_or_data_uri(video, kind="video")
        if not connected or video_uri != connected or not media.is_public_https_domain_url(video_uri):
            return
        message = (
            "The input video is a link to another website. Griptape Cloud downloads it to check its "
            "length and size before starting, which can take up to about 2.5 minutes for a large file "
            "on a slow server. Connect a local file instead for a faster start."
        )
        logger.warning("%s: %s", self.name, message)
        # An in-progress message: leaves the success flag that routes the node untouched.
        self.status_component.clear_execution_status(initial_message=message)

    @staticmethod
    def _check_request_size(payload: dict[str, Any]) -> None:
        """Raise a NodeError when the request body would be over LTX's 32 MB limit.

        Only inputs sent as base64 data URIs can push it there: public URLs are a few hundred bytes.
        """
        size = len(json.dumps(payload).encode())
        if size > MAX_REQUEST_BODY_BYTES:
            msg = (
                f"The request is {size / MB:.1f} MB, over LTX's {MAX_REQUEST_BODY_BYTES // MB} MB "
                "limit. The media could not be uploaded to Griptape Cloud, so it was sent inside the request. "
                "Check your Griptape Cloud API key, or use smaller images and a shorter video, and try again."
            )
            raise core_types.NodeError(msg)

    # Image input ------------------------------------------------------------------------------

    async def _resolve_image_uri(
        self, image_input: Any, *, label: str, reference_size: tuple[int, int] | None = None
    ) -> str:
        """Return the value for a proxy `image_uri` field: a public URL, else a base64 data URI.

        The image must be a PNG, JPEG or WEBP. An already-public https URL is passed through for LTX to
        fetch, and is only judged by its extension, because it can't be measured without downloading it.
        Any other image is read here and checked for format and size (15 MB by URL or upload, 7 MB encoded
        as a data URI). Tier 1 then uploads it to Griptape Cloud, so LTX fetches it and the request body
        stays small. Tier 2 sends it as a data URI, where the upload can't run, such as local development
        without Griptape Cloud credentials.

        When `reference_size` (the source video's displayed width and height) is given, an image that is read
        here must have an aspect ratio within 1% of it.
        """
        prepared = await self._prepare_image(image_input, label=label, reference_size=reference_size)
        return await self._publish_image(prepared, label=label)

    async def _prepare_image(
        self, image_input: Any, *, label: str, reference_size: tuple[int, int] | None = None
    ) -> str:
        """Check an image against LTX's limits, without uploading it. Returns a public URL or a data URI.

        An already-public https URL is returned as it is, after a check of its extension. Any other image is
        read here, judged by its bytes for format, aspect ratio (against `reference_size`, when given) and
        size, and returned as a data URI whose MIME type is the one its bytes show.
        """
        if not image_input:
            msg = f"Connect an image to '{label}'."
            raise core_types.NodeError(msg)

        image_value = media.coerce_media_url_or_data_uri(image_input, kind="image")
        if image_value and media.is_public_https_domain_url(image_value):
            self._check_image_url_extension(image_value, label=label)
            return image_value

        source = await media.prepare_media_data_uri(
            image_input, kind="image", node_name=self.name, fallback_mime="image/png"
        )
        if not source:
            msg = f"Could not read the image in '{label}'. Check that it exists and is a supported format."
            raise core_types.NodeError(msg)
        mime_type, encoded = self._inspect_image(source, label=label)
        data_uri = f"data:{mime_type};base64,{encoded}"
        if reference_size is not None:
            self._check_image_aspect_ratio(encoded, reference_size, label=label)

        decoded_size = public_video_url_mixin.decoded_data_uri_size(data_uri)
        if decoded_size > MAX_IMAGE_FILE_SIZE_BYTES:
            msg = (
                f"The image in '{label}' is {decoded_size / MB:.1f} MB, over LTX's "
                f"{MAX_IMAGE_FILE_SIZE_BYTES // MB} MB limit for images. Reduce its size or save it as JPEG and try again."
            )
            raise core_types.NodeError(msg)
        return data_uri

    async def _publish_image(self, prepared: str, *, label: str) -> str:
        """Turn a prepared image into the `image_uri` value: a public URL, else the data URI itself.

        A public URL passes through. A data URI is uploaded to Griptape Cloud, so LTX fetches it and the
        request body stays small, and it is the corrected data URI that is uploaded, so the uploaded file's
        type matches its bytes. Where the upload can't run, the data URI is sent, if it fits LTX's 7 MB
        encoded limit.
        """
        if not prepared.startswith("data:"):
            return prepared

        public_url = await self._upload_image_to_public_url(prepared)
        if public_url:
            return public_url

        decoded_size = public_video_url_mixin.decoded_data_uri_size(prepared)
        if decoded_size > MAX_IMAGE_DATA_URI_SIZE_BYTES:
            msg = (
                f"The image in '{label}' is {decoded_size / MB:.1f} MB. It could not be uploaded to Griptape "
                "Cloud, so it would be sent inside the request, where LTX accepts images up to 7 MB encoded "
                f"(about {MAX_IMAGE_DATA_URI_SIZE_BYTES / MB:.1f} MB). Check your Griptape Cloud API key, "
                "or reduce its size or save it as JPEG, and try again."
            )
            raise core_types.NodeError(msg)
        return prepared

    @staticmethod
    def _displayed_image_size(encoded: str) -> tuple[int, int] | None:
        """Return the (width, height) of a base64 image as it is displayed, or None when it can't be read.

        An EXIF orientation that turns the image a quarter swaps the two, because the API applies it.
        """
        try:
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                width, height = image.size
                orientation = image.getexif().get(EXIF_ORIENTATION_TAG)
        except Exception:  # noqa: BLE001 - an unreadable image is left for the API to judge
            return None
        if orientation in EXIF_QUARTER_TURN_ORIENTATIONS:
            width, height = height, width
        return width, height

    @classmethod
    def _check_image_aspect_ratio(cls, encoded: str, reference_size: tuple[int, int], *, label: str) -> None:
        """Raise a NodeError when the image's displayed aspect ratio is over 1% from the reference's.

        Skipped when either size is unknown.
        """
        size = cls._displayed_image_size(encoded)
        reference_width, reference_height = reference_size
        if size is None or reference_width <= 0 or reference_height <= 0:
            return
        width, height = size
        if width <= 0 or height <= 0:
            return
        ratio = width / height
        reference_ratio = reference_width / reference_height
        if abs(ratio - reference_ratio) / reference_ratio > KEYFRAME_ASPECT_RATIO_TOLERANCE:
            msg = (
                f"The image in '{label}' is {width}x{height} (aspect ratio {ratio:.3f}), but the source video is "
                f"{reference_width}x{reference_height} ({reference_ratio:.3f}). LTX needs an image within 1% of the "
                "video's aspect ratio. Crop or resize it to match and try again."
            )
            raise core_types.NodeError(msg)

    @staticmethod
    def _check_image_url_extension(url: str, *, label: str) -> None:
        """Raise a NodeError when a URL's extension names an image format LTX doesn't accept."""
        path = urllib.parse.urlparse(url).path.lower()
        extension = path[path.rfind(".") :] if "." in path.rsplit("/", 1)[-1] else ""
        if extension in OTHER_IMAGE_EXTENSIONS:
            msg = f"The image in '{label}' is a '{extension}' file. LTX accepts PNG, JPEG or WEBP images. Convert it and try again."
            raise core_types.NodeError(msg)

    @staticmethod
    def _inspect_image(data_uri: str, *, label: str) -> tuple[str, str]:
        """Return the (MIME type, base64 payload) of an image data URI, judged by its bytes.

        The declared MIME type is ignored: a PNG labelled `image/jpg` is still sent as `image/png`.
        Raises a NodeError for anything that isn't a PNG, JPEG or WEBP.
        """
        header, _, encoded = data_uri.partition(",")
        mime_type = None
        if ";base64" in header and encoded:
            try:
                mime_type = detect_image_mime_type(base64.b64decode(encoded[:64] + "=" * (-len(encoded[:64]) % 4)))
            except ValueError:
                mime_type = None
        if mime_type is None:
            msg = f"The image in '{label}' isn't a PNG, JPEG or WEBP file, the only formats LTX accepts. Convert it and try again."
            raise core_types.NodeError(msg)
        return mime_type, encoded

    async def _upload_image_to_public_url(self, image_input: Any) -> str | None:
        """Upload the image to Griptape Cloud and return a public URL, or None to fall back to base64.

        Already-public https URLs pass through unchanged. Anything else is uploaded through a transient
        `PublicArtifactUrlParameter`, as the video input is. The upload is tracked with the video uploads,
        so `_cleanup_video_uploads` deletes it when the run ends. Returns None (and logs a warning) if the
        upload can't be performed.
        """
        image_value = media.coerce_media_url_or_data_uri(image_input, kind="image")
        if not image_value:
            return None
        if media.is_public_https_domain_url(image_value):
            return image_value

        # The scratch parameter is worker-local and only feeds the upload. Its name is unique per call
        # and it is removed in _cleanup_video_uploads before the run ends.
        scratch_name = f"_image_upload_{uuid.uuid4().hex}"
        try:
            helper = public_artifact_url_parameter.PublicArtifactUrlParameter(
                node=self,
                artifact_url_parameter=core_types.Parameter(
                    name=scratch_name,
                    input_types=["ImageUrlArtifact"],
                    type="ImageUrlArtifact",
                    default_value="",
                    tooltip="",
                    allowed_modes={core_types.ParameterMode.PROPERTY},
                    hide=True,
                    hide_property=True,
                ),
            )
            helper.add_input_parameters()
            self._pending_video_uploads.append((helper, scratch_name))
            self.set_parameter_value(scratch_name, image_value)
            return await helper.aget_public_url_for_parameter()
        except Exception as e:  # noqa: BLE001 - any upload failure should degrade to base64
            logger.warning("%s: public-URL image upload failed, falling back to base64: %s", self.name, e)
            return None

    # Prompt -----------------------------------------------------------------------------------

    def _required_prompt(self) -> str:
        """Return the trimmed prompt, or raise a NodeError when it is blank."""
        prompt = str(self.get_parameter_value("prompt") or "").strip()
        if not prompt:
            msg = "Enter a 'prompt' describing the change."
            raise core_types.NodeError(msg)
        return prompt

    # Results ----------------------------------------------------------------------------------

    async def _parse_result(self, _result_json: dict[str, Any], generation_id: str) -> None:
        """Save the output video, which Griptape Cloud hosts."""
        await self._save_generated_media(
            generation_id,
            "video_url",
            lambda v, n: video_url_artifact.VideoUrlArtifact(value=v, name=n),
            kind=ArtifactKind.VIDEO,
            action=self.OUTPUT_ACTION,
        )

    def _handle_payload_build_error(self, e: Exception) -> None:
        # NodeError and ValueError messages are written for the user, so show them as they are.
        if isinstance(e, (core_types.NodeError, ValueError)):
            self._set_safe_defaults()
            self._set_status_results(was_successful=False, result_details=str(e))
            self._handle_failure_exception(e)
            return

        super()._handle_payload_build_error(e)

    def _set_safe_defaults(self) -> None:
        self.parameter_output_values["generation_id"] = ""
        self.parameter_output_values["provider_response"] = None
        self.parameter_output_values["video_url"] = None
