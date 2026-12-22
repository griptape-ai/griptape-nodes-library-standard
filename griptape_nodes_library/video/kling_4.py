"""Shared request and response handling for Kling 4.0, Kling 4.0 Flash and Kling 4.5.

They use a different API from v1-v3: the request body is `contents[]` (prompt,
images, videos, elements, voices), `settings` (resolution, aspect ratio, duration,
audio) and `options`, and the completed task reports its videos in `outputs[]`.
https://kling.ai/document-api/api/video/4-0/video-omni
https://kling.ai/document-api/api/video/4-5-preview/text-to-video
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from griptape_nodes_library import media

if TYPE_CHECKING:
    from griptape_nodes.exe_types.node_types import BaseNode

KLING_4_0 = "kling-4.0"
KLING_4_0_FLASH = "kling-4.0-flash"
KLING_4_MODELS = (KLING_4_0, KLING_4_0_FLASH)
# Griptape's id for Kling 4.5, which Griptape Cloud maps to the name Kling serves it under. Kling's
# preview name stays out of it, so workflows saved during the preview keep working after it.
KLING_4_5 = "kling-4.5"

RESOLUTION_480P = "480p"
RESOLUTION_720P = "720p"
RESOLUTION_1080P = "1080p"
RESOLUTION_4K = "4k"
DYNAMIC_RANGE_SDR = "sdr"
DYNAMIC_RANGE_HDR = "hdr"
DYNAMIC_RANGES = [DYNAMIC_RANGE_SDR, DYNAMIC_RANGE_HDR]
ASPECT_RATIO_ADAPTIVE = "adaptive"
GENERATED_ASPECT_RATIOS = ["16:9", "9:16", "1:1", "21:9"]
KLING_4_5_ASPECT_RATIOS = [*GENERATED_ASPECT_RATIOS, "4:3", "3:4", ASPECT_RATIO_ADAPTIVE]
AUDIO_MODES = ["native", "original"]

MAX_IMAGES = 10
MAX_ELEMENTS = 7
MAX_VOICES = 3
MAX_VIDEOS = 5
MAX_REFERENCES = 15

MIN_DURATION_SECONDS = 3
KLING_4_0_MAX_DURATION_SECONDS = 30
KLING_4_0_FLASH_MAX_DURATION_SECONDS = 20
KLING_4_5_MAX_DURATION_SECONDS = 45


@dataclass(frozen=True)
class Kling4Capabilities:
    resolutions: list[str]
    default_resolution: str
    max_duration: int
    supports_middle_frames: bool
    supports_end_frame: bool
    supports_voices: bool
    # English-only and non-English prompt limits. Mixed text must satisfy
    # english / max_english_prompt_chars + other / max_other_prompt_chars <= 1.
    max_english_prompt_chars: int = 26_000
    max_other_prompt_chars: int = 11_000
    # Resolutions Kling can render in HDR (`settings.dynamic_range: "hdr"`), for an extra per-second fee.
    hdr_resolutions: tuple[str, ...] = ()

    @property
    def durations(self) -> list[int]:
        return list(range(MIN_DURATION_SECONDS, self.max_duration + 1))


KLING_4_CAPABILITIES: dict[str, Kling4Capabilities] = {
    KLING_4_0: Kling4Capabilities(
        resolutions=[RESOLUTION_720P, RESOLUTION_1080P, RESOLUTION_4K],
        default_resolution=RESOLUTION_1080P,
        max_duration=KLING_4_0_MAX_DURATION_SECONDS,
        supports_middle_frames=True,
        supports_end_frame=True,
        supports_voices=True,
        hdr_resolutions=(RESOLUTION_1080P, RESOLUTION_4K),
    ),
    KLING_4_0_FLASH: Kling4Capabilities(
        resolutions=[RESOLUTION_720P],
        default_resolution=RESOLUTION_720P,
        max_duration=KLING_4_0_FLASH_MAX_DURATION_SECONDS,
        supports_middle_frames=False,
        supports_end_frame=False,
        supports_voices=False,
    ),
    KLING_4_5: Kling4Capabilities(
        resolutions=[RESOLUTION_480P, RESOLUTION_1080P],
        default_resolution=RESOLUTION_1080P,
        max_duration=KLING_4_5_MAX_DURATION_SECONDS,
        supports_middle_frames=False,
        supports_end_frame=True,
        supports_voices=False,
        max_english_prompt_chars=52_000,
        max_other_prompt_chars=22_000,
    ),
}


def is_kling_4(model_id: str) -> bool:
    return model_id in KLING_4_CAPABILITIES


def prompt_length_error(model_id: str, prompt: str) -> str | None:
    """Kling's mixed-language prompt limit, or None when the prompt fits."""
    capabilities = KLING_4_CAPABILITIES[model_id]
    max_english, max_other = capabilities.max_english_prompt_chars, capabilities.max_other_prompt_chars
    english = sum(1 for char in prompt if char.isascii())
    other = len(prompt) - english
    if english / max_english + other / max_other <= 1:
        return None
    return (
        f"'prompt' is too long for {model_id}: up to {max_english:,} English characters or "
        f"{max_other:,} other characters, proportionally when mixed "
        f"(got {english:,} English and {other:,} other)."
    )


def parse_id_list(raw: str | None) -> list[str]:
    """Split a comma-separated list of ids, dropping blanks."""
    return [part.strip() for part in (raw or "").split(",") if part.strip()]


def build_settings(
    *,
    resolution: str,
    duration: int | None,
    aspect_ratio: str | None = None,
    audio: str | None = None,
    dynamic_range: str | None = None,
) -> dict[str, Any]:
    settings: dict[str, Any] = {"resolution": resolution}
    if duration:
        settings["duration"] = int(duration)
    if aspect_ratio:
        settings["aspect_ratio"] = aspect_ratio
    if audio:
        settings["audio"] = audio
    # sdr is Kling's default, so only an HDR request sends the field.
    if dynamic_range == DYNAMIC_RANGE_HDR:
        settings["dynamic_range"] = dynamic_range
    return settings


def image_item(item_type: str, url: str, item_id: str | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {"type": item_type, "url": url}
    if item_id:
        item["id"] = item_id
    return item


def resolution_choice(model_id: str, current: Any) -> str:
    """``current`` when the model offers it, else the model's default resolution."""
    capabilities = KLING_4_CAPABILITIES[model_id]
    return current if current in capabilities.resolutions else capabilities.default_resolution


def supports_hdr(model_id: str, resolution: Any) -> bool:
    """Whether `model_id` can render HDR at `resolution`."""
    return resolution in KLING_4_CAPABILITIES[model_id].hdr_resolutions


def dynamic_range_choice(model_id: str, resolution: Any, current: Any) -> str:
    """`current` when HDR is offered at this model and resolution, else SDR."""
    if current == DYNAMIC_RANGE_HDR and supports_hdr(model_id, resolution):
        return DYNAMIC_RANGE_HDR
    return DYNAMIC_RANGE_SDR


def sync_dynamic_range(node: BaseNode, model_id: str) -> None:
    """Show `dynamic_range` only where `model_id` renders HDR at the node's resolution.

    Everywhere else it is hidden and reset to SDR, so a stale HDR choice never reaches the request.
    """
    if is_kling_4(model_id):
        resolution = node.get_parameter_value("resolution")
        choice = dynamic_range_choice(model_id, resolution, node.get_parameter_value("dynamic_range"))
        offered = supports_hdr(model_id, resolution)
    else:
        choice, offered = DYNAMIC_RANGE_SDR, False
    if node.get_parameter_value("dynamic_range") != choice:
        node.set_parameter_value("dynamic_range", choice)
    if offered:
        node.show_parameter_by_name("dynamic_range")
    else:
        node.hide_parameter_by_name("dynamic_range")


def dynamic_range_error(model_id: str, resolution: Any, dynamic_range: Any) -> str | None:
    if dynamic_range in (None, "", DYNAMIC_RANGE_SDR):
        return None
    if dynamic_range != DYNAMIC_RANGE_HDR:
        return f"Unknown dynamic range '{dynamic_range}'. Use {', '.join(DYNAMIC_RANGES)}."
    if supports_hdr(model_id, resolution):
        return None
    offered = KLING_4_CAPABILITIES[model_id].hdr_resolutions
    if not offered:
        return f"{model_id} does not support HDR. Set 'dynamic_range' to {DYNAMIC_RANGE_SDR}."
    return f"{model_id} supports HDR only at {', '.join(offered)} (got '{resolution}'). Set 'dynamic_range' to {DYNAMIC_RANGE_SDR} or pick a higher resolution."


def resolution_error(model_id: str, resolution: Any) -> str | None:
    supported = KLING_4_CAPABILITIES[model_id].resolutions
    if resolution in supported:
        return None
    return f"{model_id} does not support resolution '{resolution}'. Use {', '.join(supported)}."


def validate_common(
    model_id: str, *, prompt: Any, resolution: Any, duration: Any, dynamic_range: Any = None
) -> list[ValueError]:
    """The checks every Kling 4 node shares: a prompt within Kling's limit, resolution, HDR and duration."""
    errors: list[ValueError] = []
    text = str(prompt or "").strip()
    if not text:
        errors.append(ValueError("A prompt is required to generate video. Enter one in 'prompt'."))
    length_error = prompt_length_error(model_id, text)
    if length_error:
        errors.append(ValueError(length_error))
    error = resolution_error(model_id, resolution)
    if error:
        errors.append(ValueError(error))
    hdr_error = dynamic_range_error(model_id, resolution, dynamic_range)
    if hdr_error:
        errors.append(ValueError(hdr_error))
    capabilities = KLING_4_CAPABILITIES[model_id]
    if duration not in capabilities.durations:
        errors.append(
            ValueError(
                f"{model_id} supports durations of {MIN_DURATION_SECONDS}-{capabilities.max_duration}s "
                f"(got {duration}s)."
            )
        )
    return errors


async def prepare_image(image_input: Any, *, label: str, node_name: str) -> str:
    """Raw base64 for a supplied image input; raises rather than dropping one that won't load.

    Dropping a frame would shift every reference id after it, so a prompt naming
    `@frame_3` would point at the wrong image while the generation still runs.
    """
    data_uri = await media.prepare_media_data_uri(image_input, kind="image", node_name=node_name)
    if not data_uri:
        msg = f"Couldn't load the image connected to '{label}'. Check that it's a valid image file or URL."
        raise ValueError(msg)
    return data_uri.split(";base64,", 1)[-1]


def kling_video_id(result_json: dict[str, Any]) -> str | None:
    """The first generated video's Kling id, from a 4.0 task (`data[].outputs[]`) or v1-v3 (`data.task_result`)."""
    data = result_json.get("data")
    if isinstance(data, dict):
        videos = (data.get("task_result") or {}).get("videos") or []
        first = videos[0] if videos else None
        return str(first["id"]) if isinstance(first, dict) and first.get("id") else None
    if not isinstance(data, list):
        return None
    for task in data:
        outputs = task.get("outputs") if isinstance(task, dict) else None
        if not isinstance(outputs, list):
            continue
        for output in outputs:
            if isinstance(output, dict) and output.get("type") == "video" and output.get("id"):
                return str(output["id"])
    return None
