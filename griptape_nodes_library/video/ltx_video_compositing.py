from __future__ import annotations

from typing import Any

from griptape_nodes.exe_types import core_types
from griptape_nodes.exe_types.param_types import parameter_string

from griptape_nodes_library.video import ltx_video_vfx_base

__all__ = ["LTXVideoCompositing", "max_frames_for_size"]

# Input limits per the LTX video compositing docs.
MIN_FRAME_RATE = 20
MAX_FRAME_RATE = 60
MAX_DURATION_SECONDS = 20
MIN_LONG_SIDE = 448
MAX_LONG_SIDE = 3840
MIN_SHORT_SIDE = 256
MAX_SHORT_SIDE = 2176
MAX_VIDEO_MEGABYTES = 100

# Frame cap by frame size (either orientation), as (long side, short side, maximum frames).
# Ordered smallest to largest.
FRAME_CAPS: tuple[tuple[int, int, int], ...] = (
    (1280, 720, 1689),
    (1920, 1080, 761),
    (2560, 1440, 417),
    (3840, 2160, 185),
)


def max_frames_for_size(width: int, height: int) -> int:
    """Return the most frames a clip of this size may have.

    A size not in the table takes the cap of the smallest listed size with at least as many
    pixels. A size with more pixels than the largest listed size takes the largest size's cap.
    """
    pixels = width * height
    for long_side, short_side, cap in FRAME_CAPS:
        if long_side * short_side >= pixels:
            return cap
    return FRAME_CAPS[-1][2]


class LTXVideoCompositing(ltx_video_vfx_base.LTXVideoVfxBase):
    """Blend a foreground element into a shot using LTX AI via Griptape Cloud model proxy.

    Place an element over background footage in your editor, export the rough composite as one video
    and connect it here. The API blends the element into the shot: it matches lighting and colour,
    softens hard edges, and adds details such as contact shadows and reflections.

    Inputs:
        - video (VideoUrlArtifact): The rough composite (required). H.264/H.265 in MP4, MOV or MKV, up to 100 MB,
          constant 20-60 fps, up to 20 seconds, long side 448-3840 px, short side 256-2176 px
        - prompt (str): Optional description of the element you added, such as what it is and where it sits.
          A blank prompt is omitted from the request
        - model (str): Model to use (ltx)

    Outputs:
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): Response from API (latest polling response)
        - video_url (VideoUrlArtifact): Saved composited video
        - was_successful (bool): Whether the generation succeeded
        - result_details (str): Details about the generation result or error
    """

    MAX_VIDEO_BYTES = MAX_VIDEO_MEGABYTES * 1024 * 1024
    ACTION_VERB = "composite"
    API_OPERATION = "video-compositing"
    MODEL_TOOLTIP = "Model to use for video compositing"
    VIDEO_TOOLTIP = (
        "The rough composite: an element already placed over the background footage, exported as one video. "
        f"{MIN_FRAME_RATE}-{MAX_FRAME_RATE} fps (constant), up to {MAX_DURATION_SECONDS} seconds, "
        f"long side {MIN_LONG_SIDE}-{MAX_LONG_SIDE} px and short side {MIN_SHORT_SIDE}-{MAX_SHORT_SIDE} px. "
        "Larger frames also have a frame cap, such as 761 frames at 1920x1080. H.264 or H.265 in an MP4, "
        f"MOV or MKV file, up to {MAX_VIDEO_MEGABYTES} MB. Track the element if the camera moves. "
        "Rough edges and mismatched lighting are fine."
    )
    OUTPUT_FILENAME = "ltx_video_compositing.mp4"
    OUTPUT_ACTION = "composited"
    OUTPUT_TOOLTIP = "Saved composited video, with the element blended into the shot"
    STATUS_TOPIC = "compositing"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # INPUTS / PROPERTIES
        self._add_model_parameter()
        self._add_video_parameter()

        self.add_parameter(
            parameter_string.ParameterString(
                name="prompt",
                tooltip=(
                    "Optional. Describe the element you added to the shot, such as what it is and where it sits, "
                    "for example 'The red bag on the left.' A blank prompt is ignored."
                ),
                allowed_modes={core_types.ParameterMode.INPUT, core_types.ParameterMode.PROPERTY},
                ui_options={
                    "multiline": True,
                    "placeholder_text": "Optional: describe the element you added, e.g. 'The red bag on the left.'",
                },
            )
        )

        # OUTPUTS
        self._add_output_parameters()

    def _check_limits(self, probed: ltx_video_vfx_base.VideoProbe) -> None:
        """Check the probed video against the LTX video compositing limits.

        A limit on something the probe could only estimate (a duration read from a tag, a frame count worked
        out from a duration) is a warning. A limit on a measured value is a rejection.
        """
        label = ltx_video_vfx_base.INPUT_VIDEO_LABEL
        width, height = probed.width, probed.height
        long_side, short_side = probed.long_side, probed.short_side

        self._check_frame_rate_range(probed, minimum=MIN_FRAME_RATE, maximum=MAX_FRAME_RATE, endpoint="compositing")
        if probed.duration_seconds > MAX_DURATION_SECONDS + ltx_video_vfx_base.DURATION_TOLERANCE_SECONDS:
            self._enforce_or_warn(
                exact=probed.duration_exact,
                message=(
                    f"The video in '{label}' is {probed.duration_seconds:.1f}s long, but compositing accepts up to "
                    f"{MAX_DURATION_SECONDS}s. Trim it and try again."
                ),
                estimate_message=(
                    f"The video in '{label}' looks about {probed.duration_seconds:.1f}s long, and compositing "
                    f"accepts up to {MAX_DURATION_SECONDS}s. The run goes ahead and LTX decides. Trim the video "
                    "if LTX rejects it."
                ),
            )
        if not (MIN_LONG_SIDE <= long_side <= MAX_LONG_SIDE):
            msg = (
                f"The video in '{label}' is {width}x{height}. Its long side is {long_side} pixels, but "
                f"compositing accepts {MIN_LONG_SIDE}-{MAX_LONG_SIDE}. Resize it and try again."
            )
            raise core_types.NodeError(msg)
        if not (MIN_SHORT_SIDE <= short_side <= MAX_SHORT_SIDE):
            msg = (
                f"The video in '{label}' is {width}x{height}. Its short side is {short_side} pixels, but "
                f"compositing accepts {MIN_SHORT_SIDE}-{MAX_SHORT_SIDE}. Resize it and try again."
            )
            raise core_types.NodeError(msg)
        frame_cap = max_frames_for_size(width, height)
        if probed.frames > frame_cap:
            self._enforce_or_warn(
                exact=probed.frames_exact,
                message=(
                    f"The video in '{label}' has {probed.frames} frames, but compositing accepts up to {frame_cap} "
                    f"at {width}x{height}. Trim it or lower its resolution and try again."
                ),
                estimate_message=(
                    f"The video in '{label}' looks like it has about {probed.frames} frames, and compositing "
                    f"accepts up to {frame_cap} at {width}x{height}. The run goes ahead and LTX decides. Trim "
                    "the video or lower its resolution if LTX rejects it."
                ),
            )

    async def _build_payload(self) -> dict[str, Any]:
        video = self.get_parameter_value("video")
        await self._probe_and_check_video(video)

        # Tier 1: upload to Griptape Cloud and send LTX a public URL it fetches server-side.
        # Tier 2: base64 data URI with a pre-flight size guard.
        video_uri = await self._resolve_video_uri(video)

        payload: dict[str, Any] = {"video_uri": video_uri}
        prompt = str(self.get_parameter_value("prompt") or "").strip()
        if prompt:
            payload["prompt"] = prompt
        self._check_request_size(payload)
        return payload
