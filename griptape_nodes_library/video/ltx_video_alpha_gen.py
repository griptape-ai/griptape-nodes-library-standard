from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import logging
import os
import subprocess
import tempfile
from typing import Any, NamedTuple

import numpy as np
from griptape.artifacts import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import NodeError, Parameter, ParameterList, ParameterMode
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.files.file import FileLoadError
from PIL import Image, ImageOps

# static_ffmpeg is dynamically installed by the library loader at runtime
from static_ffmpeg import run  # type: ignore[import-untyped]

from griptape_nodes_library.media import (
    coerce_media_url_or_data_uri,
    is_public_https_domain_url,
    prepare_media_data_uri,
    public_urls,
    resolve_media_location,
)
from griptape_nodes_library.proxy import ArtifactKind, GriptapeProxyNode
from griptape_nodes_library.proxy.hosted_artifacts import HostedArtifactError
from griptape_nodes_library.proxy.output_size import estimate_prores_4444_bytes
from griptape_nodes_library.utils.ffmpeg_utils import (
    describe_ffmpeg_failure,
    is_quarter_turned,
    parse_sample_aspect_ratio,
)
from griptape_nodes_library.video import ltx_video_keyframes, ltx_video_vfx_base, public_video_url_mixin

logger = logging.getLogger("griptape_nodes")

__all__ = ["LTXVideoAlphaGen"]

MODEL = "ltx"
DEFAULT_MODEL = MODEL
MODEL_CHOICES = [MODEL]

PRORES_PARAMETER = "output_rgba_prores"
RGBA_OUTPUT_PARAMETER = "rgba_video"
RGBA_FILE_PARAMETER = "rgba_video_file"
INPUT_PARAMETER_LABEL = "input video"
MASK_IMAGES_PARAMETER = "subject_masks"
MASK_TIMES_PARAMETER = "mask_times"
MASK_IMAGES_LABEL = "subject masks"
MASK_TIMES_LABEL = "mask times"

# Input limits per the LTX alpha generation docs.
# The frame cap falls as resolution rises. Each entry is (largest short side it covers, frame cap),
# and anything above the last short side takes the final cap.
FRAME_CAPS_BY_SHORT_SIDE = ((1080, 3072), (1440, 2800))
MAX_FRAMES_ABOVE_1440 = 720
MIN_FPS = 1.0
MAX_LONG_SIDE = 3840
MAX_SHORT_SIDE = 2160
MIN_SHORT_SIDE = 480
# Longest allowed long:short aspect ratio, 32:9.
MAX_ASPECT_LONG = 32
MAX_ASPECT_SHORT = 9

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_16_BIT = 16
# The largest inline (base64) video probed locally, in encoded bytes. A bigger one is left to the proxy.
MAX_INLINE_PROBE_BYTES = 64 * 1024 * 1024

# AlphaGen V2 takes up to this many rough masks, each on a different frame, to choose the subject.
MAX_MASKS = 5
# No accepted input is longer than the largest frame cap at the lowest frame rate, so a later mask
# time is refused before it is multiplied by a frame rate (a huge one would overflow).
MAX_MASK_TIME_SECONDS = FRAME_CAPS_BY_SHORT_SIDE[0][1] / MIN_FPS

MASK_SPEC = ltx_video_keyframes.KeyframeSpec(
    endpoint="Alpha Gen",
    max_keyframes=MAX_MASKS,
    max_time_seconds=MAX_MASK_TIME_SECONDS,
    images_label=MASK_IMAGES_LABEL,
    times_label=MASK_TIMES_LABEL,
    image_noun="mask",
    stills_noun="masks",
    item_noun="mask",
    required=False,
)


def _max_frames_for_short_side(short_side: int) -> int:
    """Return the frame cap LTX applies to an input with this short side."""
    for largest_short_side, cap in FRAME_CAPS_BY_SHORT_SIDE:
        if short_side <= largest_short_side:
            return cap
    return MAX_FRAMES_ABOVE_1440


class _ProbeResult(NamedTuple):
    """Probed input properties.

    For a quarter-turned video, width and height are swapped to the dimensions the viewer sees.
    Every limit check uses the long side, the short side or their ratio, so the swap changes no
    decision. It only orders the two numbers shown in error messages.
    """

    width: int
    height: int
    frames: int
    duration_seconds: float
    # 0.0 when ffprobe reports no usable frame rate. The fps minimum is only enforced for a known rate.
    fps: float = 0.0
    # The size as displayed, with the sample aspect ratio applied (and the same quarter-turn swap), which
    # LTX judges a mask's aspect ratio against. 0 when unknown: the stored size is used instead.
    display_width: int = 0
    display_height: int = 0

    @property
    def displayed_size(self) -> tuple[int, int]:
        return (self.display_width or self.width, self.display_height or self.height)


def _result_url(result: dict[str, Any], key: str) -> str | None:
    """Return ``result[key]`` when it is a non-empty string URL."""
    url = result.get(key)
    if isinstance(url, str) and url:
        return url
    return None


class LTXVideoAlphaGen(ltx_video_vfx_base.LtxImageInputMixin, GriptapeProxyNode):
    """Generate an alpha matte for a video using LTX AI via Griptape Cloud model proxy.

    Inputs:
        - video (VideoUrlArtifact): Source video (required, sent as a public URL, or a base64 data URI as a fallback)
        - subject_masks (list): Up to 5 rough masks that choose the subject to matte, white to keep and black to
          exclude (optional). Without masks, LTX mattes the main subject
        - mask_times (list[float]): Each mask's source frame time in seconds, in the same order. With one mask and
          no time, the mask is at time 0
        - output_rgba_prores (bool): Also save the input as a ProRes 4444 video with the matte as its alpha channel

    Outputs:
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): Response from API (latest polling response)
        - mask_video (VideoUrlArtifact): Greyscale alpha matte MP4 (white is foreground, black is transparent)
        - rgba_video (VideoUrlArtifact): ProRes 4444 `.mov` with straight alpha, when requested. Its colour keeps
          the input's bit depth (up to 10 bits) and HDR tags, and its alpha is the matte at 10 bits
        - was_successful (bool): Whether the generation succeeded
        - result_details (str): Details about the generation result or error
    """

    SERVICE_NAME = "Griptape"
    API_KEY_NAME = "GT_CLOUD_API_KEY"
    SUPPORTS_DIRECT_DOWNLOAD = True
    # Griptape Cloud downloads a URL input (up to 200 MB) to check and bill it while handling the
    # create call, allowing up to 150 s for that download, so wait longer than that for the response.
    SUBMIT_TIMEOUT_SECONDS = 200

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # INPUTS / PROPERTIES

        model_param = ParameterString(
            name="model",
            default_value=DEFAULT_MODEL,
            tooltip="Model to use for alpha generation",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
        )
        self.add_parameter(model_param)
        # License-policy dropdown: the component adds Options + refresh Button traits and
        # marks the models the license denies; the proxy base refuses a denied selection.
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=model_param,
            model_choices=MODEL_CHOICES,
            default_model=DEFAULT_MODEL,
        )

        self.add_parameter(
            ParameterVideo(
                name="video",
                tooltip=(
                    "Video to generate an alpha matte for. At least 1 fps, 3840 pixels on the long side, "
                    "480 to 2160 on the short side, an aspect ratio of at most 32:9, and 200 MB. "
                    "Frames are capped by short side: up to 1080 pixels 3,072, up to 1440 pixels 2,800, "
                    "above that 720. "
                    "Billed per second of video by its short side: up to 1080 pixels $0.10/s, "
                    "up to 1440 pixels $0.25/s, up to 2160 pixels $1.00/s."
                ),
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": INPUT_PARAMETER_LABEL},
            )
        )

        # Masks and times are parallel lists, paired by position: row N of each describes mask N.
        self.add_parameter(
            ParameterList(
                name=MASK_IMAGES_PARAMETER,
                input_types=["ImageArtifact", "ImageUrlArtifact", "str"],
                default_value=[],
                tooltip=(
                    f"Optional: up to {MAX_MASKS} rough masks that choose which subject to matte. Paint what to keep "
                    "white and what to exclude black, on a still from the video, keeping its framing and aspect ratio "
                    "(within 1%). A rough shape is usually enough. Without masks, the main subject is matted. Start "
                    "with one mask where the subject is clearly visible, and add more after an occlusion, a cut, or "
                    "when the subject re-enters. Masks are sent as greyscale PNG; transparent areas count as black."
                ),
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": MASK_IMAGES_LABEL, "expander": True, "hide_property": True},
                child_prefix="Subject Mask",
            )
        )
        self.add_parameter(
            ParameterList(
                name=MASK_TIMES_PARAMETER,
                type="float",
                input_types=["float", "int", "str"],
                default_value=[],
                tooltip=(
                    "The time in seconds, from the start of the video, of the frame each mask in 'subject masks' was "
                    "drawn on, in the same order. Use the frame's actual start time, from your editor's timecode or "
                    "ffprobe's pts_time. Frame number divided by frame rate is only right for a constant frame rate. "
                    "Each mask needs its own frame. With a single mask and no time set, the mask is at time 0."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": MASK_TIMES_LABEL, "expander": True},
                child_prefix="Mask Time",
            )
        )

        self.add_parameter(
            ParameterBool(
                name=PRORES_PARAMETER,
                default_value=False,
                tooltip=(
                    "Also save the input video as a ProRes 4444 .mov with the matte as its alpha channel. "
                    "ProRes files are very large: about 42 MB per second at 1080p and 172 MB per second at 4K. "
                    "When off, the ProRes file is never downloaded, by this machine or by Griptape Cloud: the "
                    "matte is fetched straight from LTX."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "output RGBA ProRes"},
            )
        )

        # OUTPUTS
        self.add_parameter(
            ParameterDict(
                name="provider_response",
                tooltip="Response from API (latest polling response)",
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterVideo(
                name="mask_video",
                tooltip=(
                    "8-bit greyscale alpha matte MP4. White is foreground, black is transparent, greys are partly "
                    "transparent. It has the input's frames and frame timing."
                ),
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                ui_options={"pulse_on_run": True},
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename="ltx_alpha_gen_mask.mp4",
        )
        self._output_file.add_parameter()

        self.add_parameter(
            ParameterVideo(
                name=RGBA_OUTPUT_PARAMETER,
                tooltip=(
                    "ProRes 4444 .mov of the input with the matte as its straight alpha channel. Its colour keeps the "
                    "input's bit depth (up to 10 bits) and HDR tags, and its alpha is the matte at 10 bits, finer "
                    "than the 8-bit matte MP4. Empty unless requested."
                ),
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                ui_options={"pulse_on_run": True},
            )
        )

        self._rgba_file = ProjectFileParameter(
            node=self,
            name=RGBA_FILE_PARAMETER,
            default_filename="ltx_alpha_gen_rgba.mov",
        )
        self._rgba_file.add_parameter()

        self._create_status_parameters(
            result_details_tooltip="Details about the alpha generation result or any errors",
            result_details_placeholder="Alpha generation status and details will appear here.",
            parameter_group_initially_collapsed=True,
        )

        # Probe results cached for the duration of one run, so the size estimate and the input
        # validation share one ffprobe. None outside a run: the cache never outlives it.
        self._probe_cache: dict[str, _ProbeResult | None] | None = None
        # The non-fatal notices of the current run, shown together in the status.
        self._run_warnings: list[str] = []

        self._update_rgba_visibility()

        self.set_initial_node_size(height=400)

    def set_parameter_value(self, param_name: str, value: Any, **kwargs: Any) -> None:
        super().set_parameter_value(param_name, value, **kwargs)
        # The engine skips after_value_set when restoring a saved workflow (initial_setup), so the
        # ProRes outputs' visibility must be re-derived from the loaded toggle here.
        if kwargs.get("initial_setup", False) and param_name == PRORES_PARAMETER:
            self._update_rgba_visibility()

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        if parameter.name == PRORES_PARAMETER:
            self._update_rgba_visibility()

    def _update_rgba_visibility(self) -> None:
        names = [RGBA_OUTPUT_PARAMETER, RGBA_FILE_PARAMETER]
        if self._prores_requested():
            self.show_parameter_by_name(names)
        else:
            self.hide_parameter_by_name(names)

    def _prores_requested(self) -> bool:
        return bool(self.get_parameter_value(PRORES_PARAMETER))

    def _direct_download_enabled(self) -> bool:
        # LTX produces the ProRes cutout whether or not it is wanted, and hosting it would make
        # Griptape Cloud download and store gigabytes nobody reads. Without the ProRes the only
        # output is the small matte, so the run fetches it from LTX directly.
        return super()._direct_download_enabled() or not self._prores_requested()

    async def _process_generation(self) -> None:
        self._reset_video_uploads()
        self._probe_cache = {}
        self._run_warnings = []
        try:
            await super()._process_generation()
        finally:
            self._probe_cache = None
            await self._cleanup_video_uploads()

    def _get_api_model_id(self) -> str:
        return "ltx:video-alpha-gen"

    @staticmethod
    def _extract_input_video_url(video_input: Any) -> str | None:
        return coerce_media_url_or_data_uri(video_input, kind="video")

    @staticmethod
    def _parse_frame_rate(stream: dict[str, Any]) -> float:
        for key in ("avg_frame_rate", "r_frame_rate"):
            raw = stream.get(key)
            if not isinstance(raw, str) or "/" not in raw:
                continue
            numerator, _, denominator = raw.partition("/")
            try:
                rate = float(numerator) / float(denominator)
            except (ValueError, ZeroDivisionError):
                continue
            if rate > 0:
                return rate
        return 0.0

    @staticmethod
    def _positive_float(value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        return number if number > 0 else 0.0

    @staticmethod
    def _write_data_uri_to_temp_file(data_uri: str) -> str:
        """Decode a base64 video data URI into a temporary file and return its path.

        The caller deletes the file. A payload over `MAX_INLINE_PROBE_BYTES` (encoded) is refused with a
        ValueError, which leaves the video for the proxy to judge, so decoding can't grow without limit.
        """
        header, _, payload = data_uri.partition(",")
        if ";base64" not in header or not payload:
            msg = "Not a base64 data URI."
            raise ValueError(msg)
        if len(payload) > MAX_INLINE_PROBE_BYTES:
            msg = "The inline video is too large to probe here."
            raise ValueError(msg)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as handle:
            handle.write(base64.b64decode(payload))
            return handle.name

    def _probe_video(self, video_url: str) -> _ProbeResult | None:
        """Probe a video URL/data-URI with one ffprobe. Returns the dimensions, frames and duration, or None."""
        temp_path: str | None = None
        try:
            _, ffprobe_path = run.get_or_fetch_platform_executables_else_raise()

            # Project-saved inputs carry macro paths like {outputs}/clip.mp4 that ffprobe can't open
            location = resolve_media_location(video_url)
            if location.startswith("data:"):
                # A data URI passed as an argument hits the OS limit on one argument (about 128 KB on Linux),
                # so ffprobe reads an inline video from a temporary file instead.
                temp_path = self._write_data_uri_to_temp_file(location)
                location = temp_path

            cmd = [
                ffprobe_path,
                # "error" rather than "quiet" so the log below can report why the probe
                # failed; the JSON stays on stdout, diagnostics go to stderr.
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                "-select_streams",
                "v:0",
                location,
            ]

            result = subprocess.run(  # noqa: S603
                cmd, capture_output=True, text=True, check=True, timeout=60
            )

            data = json.loads(result.stdout)
            streams = data.get("streams", [])
            if not streams:
                return None

            stream = streams[0]
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            if width <= 0 or height <= 0:
                return None
            sample_aspect_ratio = parse_sample_aspect_ratio(stream.get("sample_aspect_ratio"))
            display_width, display_height = round(width * sample_aspect_ratio), height
            # A quarter-turned clip is stored on its side. The swap decides nothing (every check is
            # orientation-agnostic); it only keeps the dimensions in error messages as the viewer sees them.
            if is_quarter_turned(stream):
                width, height = height, width
                display_width, display_height = display_height, display_width

            fps = self._parse_frame_rate(stream)
            duration = self._positive_float(stream.get("duration")) or self._positive_float(
                (data.get("format") or {}).get("duration")
            )
            frames_str = stream.get("nb_frames")
            frames = int(frames_str) if frames_str and str(frames_str).isdigit() else 0
            if frames <= 0 and duration > 0 and fps > 0:
                frames = round(duration * fps)
            if duration <= 0 and frames > 0 and fps > 0:
                duration = frames / fps

            return _ProbeResult(width, height, frames, duration, fps, display_width, display_height)
        except (
            subprocess.TimeoutExpired,
            subprocess.CalledProcessError,
            json.JSONDecodeError,
            FileLoadError,
            # A large data URI is too long for one argument (E2BIG), and ffmpeg may be missing.
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            AttributeError,
            TypeError,
        ) as e:
            logger.debug("%s ffprobe failed to probe video: %s", self.name, describe_ffmpeg_failure(e))
            return None
        finally:
            if temp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(temp_path)

    def _probe_video_cached(self, video_url: str) -> _ProbeResult | None:
        """`_probe_video`, memoised for the current run so a run probes each input once."""
        cache = self._probe_cache
        if cache is None:
            return self._probe_video(video_url)
        if video_url not in cache:
            cache[video_url] = self._probe_video(video_url)
        return cache[video_url]

    def _estimate_output_bytes(self) -> int | None:
        """Estimate the ProRes size, or None when it is not requested (the matte MP4 is small)."""
        if not self._prores_requested():
            return None
        video_url = self._extract_input_video_url(self.get_parameter_value("video"))
        if not video_url:
            return None
        probed = self._probe_video_cached(video_url)
        if probed is None:
            return None
        estimate = estimate_prores_4444_bytes(probed.width, probed.height, probed.duration_seconds)
        return estimate or None

    def _validate_video_input(self, video: Any) -> None:
        """Raise a NodeError when the video is missing or outside the LTX alpha generation limits.

        A video that cannot be probed is left for the proxy to judge.
        """
        label = INPUT_PARAMETER_LABEL
        if not video:
            msg = f"Connect a video to '{label}' to generate an alpha matte."
            raise NodeError(msg)

        video_url = self._extract_input_video_url(video)
        if not video_url:
            return

        probed = self._probe_video_cached(video_url)
        if probed is None:
            return

        width, height, frames, fps = probed.width, probed.height, probed.frames, probed.fps
        long_side = max(width, height)
        short_side = min(width, height)

        if long_side > MAX_LONG_SIDE:
            msg = (
                f"The video in '{label}' is {width}x{height}. Its long side is {long_side} pixels, "
                f"but alpha generation accepts up to {MAX_LONG_SIDE}. Resize it and try again."
            )
            raise NodeError(msg)
        if short_side > MAX_SHORT_SIDE:
            msg = (
                f"The video in '{label}' is {width}x{height}. Its short side is {short_side} pixels, "
                f"but alpha generation accepts up to {MAX_SHORT_SIDE}. Resize it and try again."
            )
            raise NodeError(msg)
        if short_side < MIN_SHORT_SIDE:
            msg = (
                f"The video in '{label}' is {width}x{height}. Its short side is {short_side} pixels, "
                f"but alpha generation needs at least {MIN_SHORT_SIDE}. Resize it and try again."
            )
            raise NodeError(msg)
        if long_side * MAX_ASPECT_SHORT > short_side * MAX_ASPECT_LONG:
            msg = (
                f"The video in '{label}' is {width}x{height}, a wider aspect ratio than the "
                f"{MAX_ASPECT_LONG}:{MAX_ASPECT_SHORT} that alpha generation accepts. Crop it and try again."
            )
            raise NodeError(msg)
        if 0 < fps < MIN_FPS:
            msg = (
                f"The video in '{label}' runs at {fps:g} fps, but alpha generation needs at least "
                f"{MIN_FPS:g}. Re-encode it at a higher frame rate and try again."
            )
            raise NodeError(msg)
        # The frame cap depends on resolution, so it is checked once the dimensions are known to be in range.
        max_frames = _max_frames_for_short_side(short_side)
        if frames > max_frames:
            msg = (
                f"The video in '{label}' is {width}x{height} and has {frames} frames, but alpha generation "
                f"accepts up to {max_frames} at that resolution. Trim the video and try again."
            )
            raise NodeError(msg)

    async def _prepare_video_data_uri_async(self, video_input: Any) -> str | None:
        """Convert video input to a base64 data URI."""
        return await prepare_media_data_uri(video_input, kind="video", node_name=self.name)

    async def _build_payload(self) -> dict[str, Any]:
        video = self.get_parameter_value("video")
        # ffprobe runs in a worker thread so a slow remote input doesn't stall the event loop. With
        # the ProRes off, no pre-submit estimate has probed yet, so this is the run's first probe.
        await asyncio.to_thread(self._validate_video_input, video)

        masks = ltx_video_keyframes.pair_keyframes(
            ltx_video_keyframes.keyframe_rows(self, MASK_IMAGES_PARAMETER),
            ltx_video_keyframes.keyframe_rows(self, MASK_TIMES_PARAMETER),
            MASK_SPEC,
        )
        # Cached by the validation above during a run; off the event loop in case it isn't.
        probed = await asyncio.to_thread(self._probe_cached_input, video)
        # LTX keeps a variable-frame-rate input's own timing and documents no rounding rule for masks, so a
        # time is never mapped to a frame from the average rate: only a repeated time is certainly a clash.
        ltx_video_keyframes.check_keyframe_times(
            [seconds for _, seconds in masks],
            frame_rate=0.0,
            frames=0,
            frames_exact=False,
            timing_uncertain=False,
            spec=MASK_SPEC,
            warn=self._warn,
        )
        # Every mask is checked before any is uploaded, so a bad one leaves nothing uploaded.
        reference_size = probed.displayed_size if probed is not None else None
        prepared = await public_urls.gather_limited(
            self._prepare_mask(mask, label=f"subject mask {index}", reference_size=reference_size)
            for index, (mask, _) in enumerate(masks, start=1)
        )
        mask_uris = await public_urls.gather_limited(
            self._publish_image(mask, label=f"subject mask {index}") for index, mask in enumerate(prepared, start=1)
        )

        # Tier 1: upload to Griptape Cloud and send LTX a public URL it fetches server-side.
        # Tier 2: base64 data URI with a pre-flight size guard.
        # The mixin raises its own user-facing messages (unreadable or too large).
        video_uri = await self._resolve_video_uri(video)
        self._warn_if_proxy_downloads_external_url(video, video_uri)

        # The proxy derives duration and the billing tier from the decoded video, so the
        # request carries no size or length.
        payload: dict[str, Any] = {"video_uri": video_uri}
        if masks:
            payload["keyframes"] = [
                {"image_uri": mask_uri, "time": seconds}
                for mask_uri, (_, seconds) in zip(mask_uris, masks, strict=True)
            ]
        self._check_request_size(payload)
        return payload

    def _probe_cached_input(self, video: Any) -> _ProbeResult | None:
        """The input video's probe from this run's cache, or None when it couldn't be probed."""
        video_url = self._extract_input_video_url(video)
        return self._probe_video_cached(video_url) if video_url else None

    def _warn(self, message: str) -> None:
        """Log a non-fatal notice and show it with the run's earlier ones as its in-progress status.

        An in-progress message leaves the success flag that routes the node untouched.
        """
        logger.warning("%s: %s", self.name, message)
        self._run_warnings.append(message)
        self.status_component.clear_execution_status(initial_message="\n\n".join(self._run_warnings))

    async def _prepare_mask(self, mask_input: Any, *, label: str, reference_size: tuple[int, int] | None) -> str:
        """Read a mask and return it as an 8-bit greyscale PNG data URI with no alpha channel.

        LTX refuses a mask with an alpha channel, even a fully opaque one, so every mask is re-encoded:
        its EXIF orientation is applied, transparent areas become black (excluded), and it is converted to
        greyscale. The result is checked against the video's aspect ratio and LTX's 15 MB image limit.
        """
        if not mask_input:
            msg = f"Connect a mask image to '{label}'."
            raise NodeError(msg)
        source = await prepare_media_data_uri(mask_input, kind="image", node_name=self.name, fallback_mime="image/png")
        if not source:
            msg = f"Could not read the image in '{label}'. Check that it exists and is a supported format."
            raise NodeError(msg)
        # Judged by its bytes: only PNG, JPEG and WEBP are accepted.
        _mime_type, encoded = self._inspect_image(source, label=label)
        encoded = await asyncio.to_thread(self._greyscale_png, encoded, label)
        if reference_size is not None:
            self._check_image_aspect_ratio(encoded, reference_size, label=label)
        data_uri = f"data:image/png;base64,{encoded}"
        decoded_size = public_video_url_mixin.decoded_data_uri_size(data_uri)
        if decoded_size > ltx_video_vfx_base.MAX_IMAGE_FILE_SIZE_BYTES:
            msg = (
                f"The mask in '{label}' is {decoded_size / ltx_video_vfx_base.MB:.1f} MB as a greyscale PNG, over "
                f"LTX's {ltx_video_vfx_base.MAX_IMAGE_FILE_SIZE_BYTES // ltx_video_vfx_base.MB} MB limit. "
                "Reduce its size and try again."
            )
            raise NodeError(msg)
        return data_uri

    @staticmethod
    def _png_bit_depth_and_colour_type(raw: bytes) -> tuple[int, int] | None:
        """The (bit depth, colour type) of a PNG read from its IHDR chunk, or None for anything else."""
        if len(raw) < 26 or not raw.startswith(_PNG_SIGNATURE) or raw[12:16] != b"IHDR":
            return None
        return raw[24], raw[25]

    @staticmethod
    def _scale_16_bit_greyscale(image: Image.Image, transparent_value: Any) -> Image.Image:
        """Scale a 16-bit greyscale image to 8 bits, making the pixels of its transparent value black.

        The transparent value is matched at the file's 16-bit precision, before the scaling, so a value that
        only scales to the same 8-bit level as the transparent one stays opaque. Converting straight to
        8 bits instead clips every level above 255 to white.
        """
        values = np.asarray(image.convert("I"))
        eight = (values // 257).astype(np.uint8)
        if isinstance(transparent_value, int):
            eight[values == transparent_value] = 0
        return Image.fromarray(eight)

    @classmethod
    def _to_greyscale(
        cls, image: Image.Image, transparency: Any, header: tuple[int, int] | None, label: str
    ) -> Image.Image:
        """Return the image as 8-bit greyscale with its transparent areas black (see `_greyscale_png`)."""
        if image.mode in ("I;16", "I;16B", "I;16L", "I"):
            return cls._scale_16_bit_greyscale(image, transparency)
        if transparency is not None and header is not None and header[0] == _PNG_16_BIT:
            msg = (
                f"The mask in '{label}' is a 16-bit PNG with a transparent colour, which can't be read exactly. "
                "Save it as 8-bit, as greyscale, or with an alpha channel, and try again."
            )
            raise NodeError(msg)
        if image.mode in ("RGBA", "LA", "PA") or transparency is not None:
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba)
        return image.convert("L")

    @classmethod
    def _greyscale_png(cls, encoded: str, label: str) -> str:
        """Re-encode a base64 image as a base64 8-bit greyscale PNG, transparent areas black.

        An 8-bit image has its transparency resolved on the way to greyscale. A 16-bit greyscale PNG is scaled
        to 8 bits with its transparent value matched first. A 16-bit RGB PNG with a transparent colour is
        refused, because Pillow reads it at 8 bits and can no longer tell the transparent colour from a
        near-by opaque one. No colour profile is written: one for the source's colour model doesn't describe
        a greyscale file.
        """
        try:
            raw = base64.b64decode(encoded)
            header = cls._png_bit_depth_and_colour_type(raw)
            with Image.open(io.BytesIO(raw)) as opened:
                transparency = opened.info.get("transparency")
                image = ImageOps.exif_transpose(opened)
                if transparency is not None:
                    image.info["transparency"] = transparency
                greyscale = cls._to_greyscale(image, transparency, header, label)
                buffer = io.BytesIO()
                greyscale.save(buffer, format="PNG", optimize=True, icc_profile=None)
        except (OSError, ValueError) as e:
            msg = f"Could not read the image in '{label}' as a mask. Check that it is a PNG, JPEG or WEBP file."
            raise NodeError(msg) from e
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def _warn_if_proxy_downloads_external_url(self, video: Any, video_uri: str) -> None:
        """Tell the user submission may be slow when the proxy must fetch a third-party URL first.

        Griptape Cloud downloads a URL input to check and bill it before submitting. Local files are
        uploaded to Griptape storage, which serves quickly, but an already-public URL is passed through
        and fetched from its own host, which can take minutes for a large file on a slow server.
        """
        # The mixin passes an already-public https URL through unchanged and uploads anything else,
        # so the proxy fetches from a third-party host exactly when the URI sent is the user's own URL.
        connected = coerce_media_url_or_data_uri(video, kind="video")
        if not connected or video_uri != connected or not is_public_https_domain_url(video_uri):
            return
        message = (
            "The input video is a link to another website. Griptape Cloud downloads it to check its "
            "length and size before starting, which can take up to about 2.5 minutes for a large file "
            "on a slow server. Connect a local file instead for a faster start."
        )
        self._warn(message)

    def _direct_download_result_urls(self, result_json: dict[str, Any]) -> list[tuple[str, str]]:
        """Map the LTX job result to the hosted-artifact order: the matte MP4 first, then the ProRes."""
        result = result_json.get("result") if isinstance(result_json, dict) else None
        if not isinstance(result, dict):
            return []
        mask_url = _result_url(result, "matte_video_url")
        if not mask_url:
            # Both outputs are videos told apart by position. Without the matte, the ProRes would land
            # at position 0 and be saved as the matte, so report no outputs and let the matte save fail.
            return []
        urls: list[tuple[str, str]] = [(ArtifactKind.VIDEO, mask_url)]
        rgba_url = _result_url(result, "cutout_video_url")
        if rgba_url:
            urls.append((ArtifactKind.VIDEO, rgba_url))
        return urls

    async def _parse_result(self, _result_json: dict[str, Any], generation_id: str) -> None:
        """Save the matte MP4 and, when requested, the ProRes .mov.

        Both artifacts are videos, so they are told apart by position within the video kind: the
        matte is video 0 and the ProRes is video 1. A failed matte save fails the run. A missing or
        failed ProRes is reported in the status, but the matte is the primary output, so the run succeeds.
        """
        self.parameter_output_values[RGBA_OUTPUT_PARAMETER] = None
        if not await self._save_generated_media(
            generation_id,
            "mask_video",
            lambda v, n: VideoUrlArtifact(value=v, name=n),
            kind=ArtifactKind.VIDEO,
            position=0,
            media_kind="matte video",
        ):
            return

        rgba_note = await self._save_rgba_video(generation_id)
        self._set_status_results(
            was_successful=True,
            result_details=f"Alpha generation finished. The matte video was saved. {rgba_note}",
        )

    async def _save_rgba_video(self, generation_id: str) -> str:
        """Save the ProRes .mov when requested and return a sentence describing the outcome.

        The artifact is resolved once, so a missing ProRes costs no extra lookups.
        """
        if not self._prores_requested():
            return "The ProRes video was not requested."
        try:
            artifact = await self._hosted_artifact(generation_id, kind=ArtifactKind.VIDEO, position=1)
        except HostedArtifactError as e:
            logger.warning("%s: generation %s has no ProRes video: %s", self.name, generation_id, e)
            return "The ProRes video was not produced."
        try:
            saved = await self._save_artifact_to_project(artifact, generation_id, output_file=self._rgba_file)
        except Exception as e:
            logger.warning("%s could not save the ProRes video: %s", self.name, e)
            return f"The ProRes video could not be saved: {e}"
        self.parameter_output_values[RGBA_OUTPUT_PARAMETER] = VideoUrlArtifact(value=saved.location, name=saved.name)
        return "The ProRes video was saved."

    def _extract_error_message(self, response_json: dict[str, Any]) -> str:
        if not response_json:
            return ""

        status_detail = response_json.get("status_detail")
        if isinstance(status_detail, dict):
            error = status_detail.get("error", "")
            details = status_detail.get("details", "")

            if details and isinstance(details, str):
                try:
                    details_obj = json.loads(details)
                    if isinstance(details_obj, dict):
                        error_obj = details_obj.get("error")
                        if isinstance(error_obj, dict):
                            clean_message = error_obj.get("message")
                            if clean_message:
                                details = clean_message
                except (ValueError, json.JSONDecodeError):
                    pass

            if error and details:
                return f"{error}: {details}"
            return str(error or details or "")

        error = response_json.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error.get("type") or "")
        if isinstance(error, str):
            return error

        return ""

    def _handle_payload_build_error(self, e: Exception) -> None:
        if isinstance(e, (NodeError, ValueError)):
            self._set_safe_defaults()
            self._set_status_results(was_successful=False, result_details=str(e))
            self._handle_failure_exception(e)
            return

        super()._handle_payload_build_error(e)

    def _set_safe_defaults(self) -> None:
        self.parameter_output_values["generation_id"] = ""
        self.parameter_output_values["provider_response"] = None
        self.parameter_output_values["mask_video"] = None
        self.parameter_output_values[RGBA_OUTPUT_PARAMETER] = None
