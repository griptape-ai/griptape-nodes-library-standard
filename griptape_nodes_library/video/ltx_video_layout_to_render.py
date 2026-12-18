from __future__ import annotations

import typing

from griptape_nodes.exe_types import core_types
from griptape_nodes.exe_types.param_types import parameter_image, parameter_string

from griptape_nodes_library.media import public_urls
from griptape_nodes_library.video import ltx_video_keyframes, ltx_video_vfx_base

__all__ = ["LTXVideoLayoutToRender"]

LOOK_IMAGE_PARAMETER = "look_image"
LOOK_IMAGE_LABEL = "look image"
KEYFRAME_IMAGES_PARAMETER = "keyframe_images"
KEYFRAME_TIMES_PARAMETER = "keyframe_times"
KEYFRAME_STRENGTHS_PARAMETER = "keyframe_strengths"
KEYFRAME_STRENGTHS_LABEL = "keyframe strengths"

# Input limits per the LTX Layout to Render docs.
MIN_FRAME_RATE = 20
MAX_FRAME_RATE = 60
MAX_FRAMES = 385
MAX_LONG_SIDE = 1920
MIN_SHORT_SIDE = 512
MAX_VIDEO_MEGABYTES = 200
MAX_KEYFRAMES = 3
MAX_PROMPT_CHARACTERS = 5000
MAX_KEYFRAME_STRENGTH = 1.0
# The proxy refuses a keyframe time above the longest clip: the frame cap at the lowest accepted frame rate.
MAX_KEYFRAME_TIME_SECONDS = MAX_FRAMES / MIN_FRAME_RATE

KEYFRAME_SPEC = ltx_video_keyframes.KeyframeSpec(
    endpoint="Layout to Render",
    max_keyframes=MAX_KEYFRAMES,
    max_time_seconds=MAX_KEYFRAME_TIME_SECONDS,
    images_label="keyframe images",
    times_label="keyframe times",
    image_noun="image",
    stills_noun="keyframe images",
    required=False,
)


class LTXVideoLayoutToRender(ltx_video_vfx_base.LTXVideoVfxBase):
    """Render a 3D layout in the look of a reference image using LTX AI via Griptape Cloud model proxy.

    Export a layout from your 3D tool, such as a clay render or viewport playblast, with the camera
    movement, composition and timing you want. The layout guides the camera, motion and framing; the
    look image guides the final appearance throughout the shot. Describe the action and the look in the
    prompt. Add up to 3 keyframes for more control at specific moments.

    Inputs:
        - video (VideoUrlArtifact): The layout video (required). H.264/H.265 in MP4, MOV or MKV, up to 200 MB,
          constant 20-60 fps, up to 385 frames, long side up to 1920 px, short side at least 512 px
        - look_image (ImageArtifact): The look reference (required). PNG, JPEG or WEBP, up to 15 MB. LTX
          centre-crops and scales it to the video's size
        - prompt (str): The intended render, including the action and important visual details (required)
        - keyframe_images (list): Up to 3 stills showing the desired render at given times (optional).
          Same framing and aspect ratio as the layout. PNG, JPEG or WEBP, up to 15 MB each
        - keyframe_times (list[float]): Each still's time in seconds (0 to 19.25), in the same order. With one
          image and no time, the keyframe is at time 0
        - keyframe_strengths (list[float]): How strongly each still guides its frame, in the same order
          (optional; LTX's default is 1)
        - model (str): Model to use (ltx)

    Outputs:
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): Response from API (latest polling response)
        - video_url (VideoUrlArtifact): Saved rendered video
        - was_successful (bool): Whether the generation succeeded
        - result_details (str): Details about the generation result or error
    """

    MAX_VIDEO_BYTES = MAX_VIDEO_MEGABYTES * 1024 * 1024
    ACTION_VERB = "render"
    API_OPERATION = "video-layout-to-render"
    MODEL_TOOLTIP = "Model to use for layout to render"
    VIDEO_TOOLTIP = (
        "The layout video, such as a clay render or viewport playblast. It guides the camera, motion, framing and "
        f"timing of the render. {MIN_FRAME_RATE}-{MAX_FRAME_RATE} fps (constant), up to {MAX_FRAMES} frames (about "
        f"16 seconds at 24 fps), long side up to {MAX_LONG_SIDE} px and short side at least {MIN_SHORT_SIDE} px. "
        f"H.264 or H.265 in an MP4, MOV or MKV file, up to {MAX_VIDEO_MEGABYTES} MB. The render keeps its size, "
        "frame rate, frame count and audio."
    )
    OUTPUT_FILENAME = "ltx_video_layout_to_render.mp4"
    OUTPUT_ACTION = "rendered"
    OUTPUT_TOOLTIP = "Saved rendered video, with the layout's camera and motion in the look image's style"
    STATUS_TOPIC = "layout to render"
    PROMPT_MAX_CHARACTERS = MAX_PROMPT_CHARACTERS
    PROMPT_REQUIRED_MESSAGE = "Enter a 'prompt' describing the render, including the action and the look you want."

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)

        # INPUTS / PROPERTIES
        self._add_model_parameter()
        self._add_video_parameter()

        self.add_parameter(
            parameter_image.ParameterImage(
                name=LOOK_IMAGE_PARAMETER,
                tooltip=(
                    "The look reference (required): an image showing the lighting, materials and visual style you "
                    "want, as PNG, JPEG or WEBP up to 15 MB. LTX centre-crops and scales it to the video's size, so "
                    "match its shape to the layout to keep important details inside the crop."
                ),
                allowed_modes={core_types.ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": LOOK_IMAGE_LABEL},
            )
        )

        self.add_parameter(
            parameter_string.ParameterString(
                name="prompt",
                tooltip=(
                    "Describe the intended render, including the action and any important visual details. "
                    f"Up to {MAX_PROMPT_CHARACTERS:,} characters."
                ),
                allowed_modes={core_types.ParameterMode.INPUT, core_types.ParameterMode.PROPERTY},
                ui_options={
                    "multiline": True,
                    "placeholder_text": "e.g. A bicycle rolls down a cobblestone street in warm evening light.",
                },
            )
        )

        # Keyframes are parallel lists, paired by position: row N of each list describes keyframe N.
        self.add_parameter(
            core_types.ParameterList(
                name=KEYFRAME_IMAGES_PARAMETER,
                input_types=["ImageArtifact", "ImageUrlArtifact", "str"],
                default_value=[],
                tooltip=(
                    f"Optional: up to {MAX_KEYFRAMES} stills, each showing the desired render at one moment, as PNG, "
                    "JPEG or WEBP up to 15 MB. Keep the layout's framing, with an aspect ratio within 1% of the "
                    "video's. Add a row for each keyframe, with its time in 'keyframe times'. Keyframes guide single "
                    "frames; the look image guides the whole shot."
                ),
                allowed_modes={core_types.ParameterMode.INPUT},
                ui_options={"display_name": "keyframe images", "expander": True, "hide_property": True},
                child_prefix="Keyframe Image",
            )
        )
        self.add_parameter(
            core_types.ParameterList(
                name=KEYFRAME_TIMES_PARAMETER,
                type="float",
                input_types=["float", "int", "str"],
                default_value=[],
                tooltip=(
                    "The time in seconds, from the start of the layout video, of each image in 'keyframe images', "
                    f"in the same order, from 0 to {MAX_KEYFRAME_TIME_SECONDS:g} seconds. It is rounded to the nearest "
                    "frame, and a time past the end of the clip counts as the last frame. Two keyframes can't share "
                    "a frame. With a single image and no time set, the keyframe is at time 0."
                ),
                allowed_modes={core_types.ParameterMode.INPUT, core_types.ParameterMode.PROPERTY},
                ui_options={"display_name": "keyframe times", "expander": True},
                child_prefix="Keyframe Time",
            )
        )
        self.add_parameter(
            core_types.ParameterList(
                name=KEYFRAME_STRENGTHS_PARAMETER,
                type="float",
                input_types=["float", "int", "str"],
                default_value=[],
                tooltip=(
                    "Optional: how strongly each image in 'keyframe images' guides the render at its frame, from 0 "
                    "to 1, in the same order. Leave a row, or the whole list, empty for LTX's default of 1."
                ),
                allowed_modes={core_types.ParameterMode.INPUT, core_types.ParameterMode.PROPERTY},
                ui_options={"display_name": KEYFRAME_STRENGTHS_LABEL, "expander": True},
                child_prefix="Keyframe Strength",
            )
        )

        # OUTPUTS
        self._add_output_parameters()

    def _check_limits(self, probed: ltx_video_vfx_base.VideoProbe) -> None:
        """Check the probed video against the LTX Layout to Render limits.

        The frame cap is a rejection only when the frame count is exact. A count worked out from a duration
        can be a frame off, so it is a warning.
        """
        label = ltx_video_vfx_base.INPUT_VIDEO_LABEL
        width, height = probed.width, probed.height

        self._check_frame_rate_range(
            probed, minimum=MIN_FRAME_RATE, maximum=MAX_FRAME_RATE, endpoint="layout to render"
        )
        if probed.frames > MAX_FRAMES:
            self._enforce_or_warn(
                exact=probed.frames_exact,
                message=(
                    f"The video in '{label}' has {probed.frames} frames, but layout to render accepts up to "
                    f"{MAX_FRAMES}. Trim it and try again."
                ),
                estimate_message=(
                    f"The video in '{label}' looks like it has about {probed.frames} frames, and layout to render "
                    f"accepts up to {MAX_FRAMES}. The run goes ahead and LTX decides. Trim the video if LTX rejects it."
                ),
            )
        if probed.long_side > MAX_LONG_SIDE or probed.short_side < MIN_SHORT_SIDE:
            msg = (
                f"The video in '{label}' is {width}x{height}, but layout to render needs a long side of at most "
                f"{MAX_LONG_SIDE} px and a short side of at least {MIN_SHORT_SIDE} px. Resize it and try again."
            )
            raise core_types.NodeError(msg)

    def _keyframe_rows(self, name: str) -> list[typing.Any]:
        return ltx_video_keyframes.keyframe_rows(self, name)

    async def _build_payload(self) -> dict[str, typing.Any]:
        video = self.get_parameter_value("video")
        probed = await self._probe_and_check_video(video)

        keyframes = ltx_video_keyframes.pair_keyframes(
            self._keyframe_rows(KEYFRAME_IMAGES_PARAMETER),
            self._keyframe_rows(KEYFRAME_TIMES_PARAMETER),
            KEYFRAME_SPEC,
        )
        strengths = ltx_video_keyframes.optional_numbers(
            self._keyframe_rows(KEYFRAME_STRENGTHS_PARAMETER),
            len(keyframes),
            label=KEYFRAME_STRENGTHS_LABEL,
            maximum=MAX_KEYFRAME_STRENGTH,
        )
        ltx_video_keyframes.check_keyframe_times(
            [seconds for _, seconds in keyframes],
            frame_rate=probed.frame_rate if probed is not None else 0.0,
            frames=probed.frames if probed is not None else 0,
            frames_exact=probed.frames_exact if probed is not None else False,
            timing_uncertain=probed is not None and (probed.frame_timing_uncertain or probed.variable_frame_rate),
            spec=KEYFRAME_SPEC,
            warn=self._warn,
        )
        prompt = self._required_prompt()

        # Every image is checked before any is uploaded, so a bad one leaves nothing uploaded. The look image
        # is centre-cropped by LTX, so only the keyframes must match the video's aspect ratio.
        reference_size = probed.displayed_size if probed is not None else None
        look = await self._prepare_image(self.get_parameter_value(LOOK_IMAGE_PARAMETER), label=LOOK_IMAGE_LABEL)
        prepared = await public_urls.gather_limited(
            self._prepare_image(image, label=f"keyframe image {index}", reference_size=reference_size)
            for index, (image, _) in enumerate(keyframes, start=1)
        )
        look_uri = await self._publish_image(look, label=LOOK_IMAGE_LABEL)
        image_uris = await public_urls.gather_limited(
            self._publish_image(image, label=f"keyframe image {index}") for index, image in enumerate(prepared, start=1)
        )
        video_uri = await self._resolve_video_uri(video)

        payload: dict[str, typing.Any] = {"video_uri": video_uri, "look_uri": look_uri, "prompt": prompt}
        if keyframes:
            payload["keyframes"] = [
                {"image_uri": image_uri, "time": seconds} | ({"strength": strength} if strength is not None else {})
                for image_uri, (_, seconds), strength in zip(image_uris, keyframes, strengths, strict=True)
            ]
        self._check_request_size(payload)
        return payload
