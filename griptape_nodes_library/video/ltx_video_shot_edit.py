from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from griptape_nodes.exe_types import core_types
from griptape_nodes.exe_types.param_types import parameter_float, parameter_string

from griptape_nodes_library.media import public_urls
from griptape_nodes_library.video import ltx_video_vfx_base

__all__ = ["LTXVideoShotEdit", "pair_keyframes"]

KEYFRAME_IMAGES_PARAMETER = "keyframe_images"
KEYFRAME_TIMES_PARAMETER = "keyframe_times"
# Shot Edit carries edits from up to this many edited stills.
MAX_KEYFRAMES = 3
EFFECT_STRENGTH_PARAMETER = "effect_strength"
DEFAULT_EFFECT_STRENGTH = 1.0
# The time of the single keyframe used when only one image is given and no time is set.
DEFAULT_KEYFRAME_TIME = 0.0

# Input limits per the LTX shot edit docs.
MIN_FRAME_RATE = 20
MAX_FRAME_RATE = 30
MAX_FRAMES = 241
MAX_LONG_SIDE = 1920
MAX_SHORT_SIDE = 1080
MAX_VIDEO_MEGABYTES = 200


def pair_keyframes(images: Any, times: Any) -> list[tuple[Any, float]]:
    """Pair the keyframe images with their times, in the order given.

    The two lists must be the same length, so row N of each describes keyframe N. The one exception
    is the common case: a single image with no time set (or one empty time row) is a keyframe at time 0.

    Raises a NodeError naming the problem when there are no images or more than 3, an image or time is
    missing, the lists differ in length, or a time is not a finite number of seconds at or after 0.
    """
    image_values = list(images) if isinstance(images, (list, tuple)) else []
    time_values = list(times) if isinstance(times, (list, tuple)) else []

    if not image_values:
        msg = "Add at least one edited image to 'keyframe images'. It is a still from the source video, edited."
        raise core_types.NodeError(msg)
    if len(image_values) > MAX_KEYFRAMES:
        msg = f"Shot Edit takes up to {MAX_KEYFRAMES} edited stills; you connected {len(image_values)}."
        raise core_types.NodeError(msg)
    # A single image with no time set, or one empty time row, is a keyframe at time 0.
    if len(image_values) == 1 and (not time_values or (len(time_values) == 1 and _is_blank(time_values[0]))):
        time_values = [DEFAULT_KEYFRAME_TIME]
    if len(image_values) != len(time_values):
        msg = (
            f"'keyframe images' has {len(image_values)} image(s) but 'keyframe times' has {len(time_values)} "
            "time(s). Give each edited image its own time in seconds, in the same order."
        )
        raise core_types.NodeError(msg)

    pairs: list[tuple[Any, float]] = []
    for index, (image, raw_time) in enumerate(zip(image_values, time_values, strict=True), start=1):
        if _is_blank(image):
            msg = f"Keyframe {index} has no image. Connect an edited image to every row of 'keyframe images'."
            raise core_types.NodeError(msg)
        pairs.append((image, _keyframe_time(raw_time, index)))
    return pairs


def _nearest_frame(seconds: float, frame_rate: float, frames: int) -> int:
    """Return the index of the source frame a keyframe time maps to.

    This is the nearest frame, with halves rounding up (not Python's `round`, which rounds halves to
    even). A time after the last frame maps to the last frame. The clamp is skipped when the frame count
    is unknown.
    """
    frame = math.floor(seconds * frame_rate + 0.5)
    return min(frame, max(frames - 1, 0)) if frames > 0 else frame


def _is_blank(value: Any) -> bool:
    """Whether a list row is unset. An unset row of a list reads as an empty list, not None."""
    return value is None or value == [] or (isinstance(value, str) and not value.strip())


def _keyframe_time(raw_time: Any, index: int) -> float:
    if _is_blank(raw_time):
        msg = f"Keyframe {index} has no time. Set a time in seconds on every row of 'keyframe times'."
        raise core_types.NodeError(msg)
    try:
        seconds = float(raw_time)
    except (TypeError, ValueError) as e:
        msg = f"The time for keyframe {index} must be a number of seconds. It's set to {raw_time!r}."
        raise core_types.NodeError(msg) from e
    if not math.isfinite(seconds) or seconds < 0:
        msg = f"The time for keyframe {index} must be 0 or more seconds. It's set to {raw_time!r}."
        raise core_types.NodeError(msg)
    return seconds


class LTXVideoShotEdit(ltx_video_vfx_base.LTXVideoVfxBase):
    """Carry edits made to still frames across a whole shot using LTX AI via Griptape Cloud model proxy.

    Export a frame from the source clip, edit it in an image editor, and connect it here with its time
    in seconds, a short prompt and the source clip. The source clip guides the motion, framing and
    camera movement. One edited frame at time 0 is the common case. Add up to 3 keyframes when the edit
    changes during the clip.

    Inputs:
        - video (VideoUrlArtifact): The source clip (required). H.264/H.265 in MP4, MOV or MKV, up to 200 MB, constant 20-30 fps,
          up to 241 frames, up to 1920x1080
        - keyframe_images (list): Up to 3 edited stills from the source clip, one per keyframe (required).
          PNG, JPEG or WEBP, up to 15 MB each
        - keyframe_times (list[float]): Each still's time in seconds, in the same order. With one image and no
          time, the keyframe is at time 0
        - prompt (str): One short instruction starting with a verb (required)
        - effect_strength (float): How strongly the edit is applied (default 1.0)
        - model (str): Model to use (ltx)

    Outputs:
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): Response from API (latest polling response)
        - video_url (VideoUrlArtifact): Saved edited video
        - was_successful (bool): Whether the generation succeeded
        - result_details (str): Details about the generation result or error
    """

    MAX_VIDEO_BYTES = MAX_VIDEO_MEGABYTES * 1024 * 1024
    ACTION_VERB = "edit"
    API_OPERATION = "video-shot-edit"
    MODEL_TOOLTIP = "Model to use for shot editing"
    VIDEO_TOOLTIP = (
        "The source clip. It guides the motion, framing and camera movement of the edit. "
        f"{MIN_FRAME_RATE}-{MAX_FRAME_RATE} fps (constant), up to {MAX_FRAMES} frames (about 10 seconds at "
        f"24 fps), long side up to {MAX_LONG_SIDE} px and short side up to {MAX_SHORT_SIDE} px. "
        f"H.264 or H.265 in an MP4, MOV or MKV file, up to {MAX_VIDEO_MEGABYTES} MB."
    )
    OUTPUT_FILENAME = "ltx_video_shot_edit.mp4"
    OUTPUT_ACTION = "edited"
    OUTPUT_TOOLTIP = "Saved edited video, with the keyframe edits carried across the shot"
    STATUS_TOPIC = "shot edit"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # INPUTS / PROPERTIES
        self._add_model_parameter()
        self._add_video_parameter()

        # Keyframes are two parallel lists, paired by position: row N of the images goes with row N of
        # the times. A list row holds one value, so an image and its time can't share a row.
        self.add_parameter(
            core_types.ParameterList(
                name=KEYFRAME_IMAGES_PARAMETER,
                input_types=["ImageArtifact", "ImageUrlArtifact", "str"],
                default_value=[],
                tooltip=(
                    f"Up to {MAX_KEYFRAMES} edited stills from the source clip (required), as PNG, JPEG or WEBP up to 15 MB. Edit a frame "
                    "at full resolution and keep its framing, with an aspect ratio within 1% of the video's. Add a row for each keyframe, with its time in 'keyframe times'. "
                    "Start with one edited frame at time 0 and add more when the edit changes during the clip."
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
                    "The time in seconds, from the start of the source clip, of each image in 'keyframe images', "
                    "in the same order, one per image (up to 3). It is rounded to the nearest frame, and two keyframes can't share a frame. "
                    "With a single image and no time set, the keyframe is at time 0."
                ),
                allowed_modes={core_types.ParameterMode.INPUT, core_types.ParameterMode.PROPERTY},
                ui_options={"display_name": "keyframe times", "expander": True},
                child_prefix="Keyframe Time",
            )
        )

        self.add_parameter(
            parameter_string.ParameterString(
                name="prompt",
                tooltip=(
                    "One short instruction describing the change shown in the edited stills, starting with a verb "
                    "such as add, remove, replace or relight. Name the exact target if the shot has similar objects."
                ),
                allowed_modes={core_types.ParameterMode.INPUT, core_types.ParameterMode.PROPERTY},
                ui_options={
                    "multiline": True,
                    "placeholder_text": "e.g. Change the jacket from blue to red.",
                },
            )
        )

        self.add_parameter(
            parameter_float.ParameterFloat(
                name=EFFECT_STRENGTH_PARAMETER,
                default_value=DEFAULT_EFFECT_STRENGTH,
                tooltip="How strongly the edit is applied. 1.0 is the default.",
                allowed_modes={core_types.ParameterMode.INPUT, core_types.ParameterMode.PROPERTY},
                step=0.1,
            )
        )

        # OUTPUTS
        self._add_output_parameters()

    @staticmethod
    def _check_limits(probed: ltx_video_vfx_base.VideoProbe) -> None:
        """Raise a NodeError when the probed video is outside the LTX shot edit limits."""
        label = ltx_video_vfx_base.INPUT_VIDEO_LABEL
        width, height = probed.width, probed.height

        if probed.frame_rate > 0 and not (
            MIN_FRAME_RATE - ltx_video_vfx_base.FRAME_RATE_TOLERANCE
            <= probed.frame_rate
            <= MAX_FRAME_RATE + ltx_video_vfx_base.FRAME_RATE_TOLERANCE
        ):
            msg = (
                f"The video in '{label}' is {probed.frame_rate:.2f} fps, but shot edit accepts "
                f"{MIN_FRAME_RATE}-{MAX_FRAME_RATE} fps. Convert it to a frame rate in that range and try again."
            )
            raise core_types.NodeError(msg)
        if probed.frames > MAX_FRAMES:
            msg = (
                f"The video in '{label}' has {probed.frames} frames, but shot edit accepts up to {MAX_FRAMES}. "
                "Trim it and try again."
            )
            raise core_types.NodeError(msg)
        if probed.long_side > MAX_LONG_SIDE or probed.short_side > MAX_SHORT_SIDE:
            msg = (
                f"The video in '{label}' is {width}x{height}, but shot edit accepts up to "
                f"{MAX_LONG_SIDE}x{MAX_SHORT_SIDE} (in either orientation). Resize it and try again."
            )
            raise core_types.NodeError(msg)

    @staticmethod
    def _check_keyframe_times(times: list[float], probed: ltx_video_vfx_base.VideoProbe | None) -> None:
        """Raise a NodeError when two keyframes share a frame.

        A time after the last frame is not an error: the API maps it to the last frame, so two such times
        share a frame, and so does one time at the last frame and another after it.
        """
        if len(set(times)) != len(times):
            msg = "Two keyframes have the same time. Each keyframe must be at a different time."
            raise core_types.NodeError(msg)
        if probed is None or probed.frame_rate <= 0:
            return

        # The API maps each time to the nearest source frame (halves round up), and a time after the
        # last frame to the last frame. It rejects two keyframes on one frame.
        frames = [_nearest_frame(seconds, probed.frame_rate, probed.frames) for seconds in times]
        if len(set(frames)) != len(frames):
            msg = (
                f"Two keyframes fall on the same frame of the source clip ({probed.frame_rate:.2f} fps). "
                "Space the keyframe times at least one frame apart."
            )
            raise core_types.NodeError(msg)

    def _whole_list_check(self) -> Callable[..., Any] | None:
        """Return the engine's check for a list fed whole by a connection, or None if this engine has none.

        The check is an engine helper with no public equivalent, so it may be renamed or removed.
        """
        check: Any = getattr(self, "_has_connected_whole_list_value", None)
        return check if callable(check) else None

    def _keyframe_rows(self, name: str) -> list[Any]:
        """Return a list parameter's rows in order, keeping unset rows as blanks.

        `get_parameter_value` on a list drops unset rows, which would shift every later row out of step
        with the other list. Reading each row by position keeps the pairing, so a blank row is reported.
        A list fed whole by a connection has no rows to read by position, so it is read as one value. So is
        any list when the engine doesn't offer the check for a connected whole list, which drops unset rows.
        """
        parameter = self.get_parameter_by_name(name)
        if not isinstance(parameter, core_types.ParameterList):
            return []
        has_connected_whole_list = self._whole_list_check()
        if has_connected_whole_list is None or has_connected_whole_list(parameter):
            return list(self.get_parameter_value(name) or [])
        return [self.get_parameter_value(child.name) for child in parameter.get_child_parameters()]

    def _effect_strength(self) -> float:
        raw = self.get_parameter_value(EFFECT_STRENGTH_PARAMETER)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return DEFAULT_EFFECT_STRENGTH
        try:
            strength = float(raw)
        except (TypeError, ValueError) as e:
            msg = f"'effect_strength' must be a number. It's set to {raw!r}."
            raise core_types.NodeError(msg) from e
        if not math.isfinite(strength) or strength < 0:
            msg = f"'effect_strength' must be 0 or more. It's set to {raw!r}."
            raise core_types.NodeError(msg)
        return strength

    async def _build_payload(self) -> dict[str, Any]:
        video = self.get_parameter_value("video")
        probed = await self._probe_and_check_video(video)

        keyframes = pair_keyframes(
            self._keyframe_rows(KEYFRAME_IMAGES_PARAMETER),
            self._keyframe_rows(KEYFRAME_TIMES_PARAMETER),
        )
        self._check_keyframe_times([seconds for _, seconds in keyframes], probed)
        prompt = self._required_prompt()
        effect_strength = self._effect_strength()

        # Every still is checked before any is uploaded, so a bad one leaves nothing uploaded.
        reference_size = probed.displayed_size if probed is not None else None
        prepared = await public_urls.gather_limited(
            self._prepare_image(image, label=f"keyframe image {index}", reference_size=reference_size)
            for index, (image, _) in enumerate(keyframes, start=1)
        )
        image_uris = await public_urls.gather_limited(
            self._publish_image(image, label=f"keyframe image {index}") for index, image in enumerate(prepared, start=1)
        )
        video_uri = await self._resolve_input_video_uri(video)

        payload: dict[str, Any] = {
            "video_uri": video_uri,
            "keyframes": [
                {"image_uri": image_uri, "time": seconds}
                for image_uri, (_, seconds) in zip(image_uris, keyframes, strict=True)
            ],
            "prompt": prompt,
            "effect_strength": effect_strength,
        }
        self._check_request_size(payload)
        return payload
