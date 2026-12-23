from __future__ import annotations

import asyncio
import base64
import io
import logging

import pytest
from griptape.artifacts import ImageUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import ParameterList, ParameterMode
from griptape_nodes.exe_types.param_components.artifact_url.public_artifact_url_parameter import (
    PublicArtifactUrlParameter,
)
from griptape_nodes.traits.options import Options
from PIL import Image

import griptape_nodes_library.video.seedance_common as seedance_common
from griptape_nodes_library.assets import (
    ASSET_GROUP_TYPE_LIVENESS_FACE,
    ASSET_KIND_AUDIO,
    ASSET_KIND_IMAGE,
    ASSET_KIND_VIDEO,
    create_byok_provider_asset_reference,
    create_provider_asset_reference,
    create_registered_provider_asset_reference,
)
from griptape_nodes_library.proxy.griptape_proxy_node import GriptapeProxyNode
from griptape_nodes_library.video.seedance_2_5_video_generation import (
    ADAPTIVE_ONLY_RATIO_CHOICES,
    ALL_DURATION_CHOICES,
    ALL_RATIO_CHOICES,
    MAX_REFERENCE_AUDIO,
    MAX_REFERENCE_IMAGES,
    MAX_REFERENCE_VIDEOS,
    MAX_TOTAL_REFERENCE_ASSETS,
    RESOLUTION_CHOICES,
    SEEDANCE_2_5_FLASH_MODEL_ID,
    SEEDANCE_2_5_MODEL_ID,
    SEEDANCE_2_6_MODEL_ID,
    SEEDANCE_2_6_RESOLUTION_CHOICES,
    SEEDANCE_MODEL_CAPABILITIES,
    SMART_DURATION,
    TASK_CONSTRAINTS,
    GenerationMode,
    OmniReferenceTaskType,
    Seedance25VideoGeneration,
    SeedanceTask,
)

pytestmark = pytest.mark.usefixtures("open_workflow")


def _parameter_list_by_name(node: Seedance25VideoGeneration, parameter_name: str) -> ParameterList:
    return next(
        parameter
        for parameter in node.parameters
        if isinstance(parameter, ParameterList) and parameter.name == parameter_name
    )


def _set_parameter_list_values(node: Seedance25VideoGeneration, parameter_name: str, values: list[object]) -> None:
    parameter_list = _parameter_list_by_name(node, parameter_name)
    parameter_list.clear_list()
    for value in values:
        child = parameter_list.add_child_parameter()
        node.set_parameter_value(child.name, value)


def _parameter_by_name(node: Seedance25VideoGeneration, parameter_name: str):
    return next(parameter for parameter in node.parameters if parameter.name == parameter_name)


def _option_choices(node: Seedance25VideoGeneration, parameter_name: str) -> list:
    parameter = _parameter_by_name(node, parameter_name)
    return parameter.find_elements_by_type(Options)[0].choices


def _editing_node(name: str = "Seedance25") -> Seedance25VideoGeneration:
    """A node configured for a valid Video Editing run."""
    node = Seedance25VideoGeneration(name=name)
    node.set_parameter_value("task", SeedanceTask.VIDEO_EDITING)
    node.set_parameter_value("prompt", "Remove everyone in @Video 1 except the protagonist")
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact("https://public.example/reference.mp4")])
    return node


def _flash_node(name: str = "Seedance25") -> Seedance25VideoGeneration:
    node = Seedance25VideoGeneration(name=name)
    node.set_parameter_value("model_id", SEEDANCE_2_5_FLASH_MODEL_ID)
    return node


def _2_6_node(name: str = "Seedance25") -> Seedance25VideoGeneration:
    node = Seedance25VideoGeneration(name=name)
    node.set_parameter_value("model_id", SEEDANCE_2_6_MODEL_ID)
    return node


# --- Model id and task selector --------------------------------------------------------------


def test_model_defaults_to_seedance_2_5() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert node._get_api_model_id() == SEEDANCE_2_5_MODEL_ID
    assert node._get_catalog_model_id() == SEEDANCE_2_5_MODEL_ID


def test_model_dropdown_offers_every_seedance_model() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert node._model_access is not None
    assert node._model_access.model_choices == [
        SEEDANCE_2_5_MODEL_ID,
        SEEDANCE_2_5_FLASH_MODEL_ID,
        SEEDANCE_2_6_MODEL_ID,
    ]


def test_flash_selection_reaches_the_api_and_catalog_model_id() -> None:
    node = _flash_node()
    assert node._get_api_model_id() == SEEDANCE_2_5_FLASH_MODEL_ID
    assert node._get_catalog_model_id() == SEEDANCE_2_5_FLASH_MODEL_ID


def test_task_dropdown_offers_all_five_tasks() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert _option_choices(node, "task") == [task.value for task in SeedanceTask]


def test_frame_inputs_remain_input_only() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert _parameter_by_name(node, "first_frame").allowed_modes == {ParameterMode.INPUT}
    assert _parameter_by_name(node, "last_frame").allowed_modes == {ParameterMode.INPUT}


@pytest.mark.parametrize(
    ("parameter_name", "cap"),
    [
        ("reference_images", MAX_REFERENCE_IMAGES),
        ("reference_videos", MAX_REFERENCE_VIDEOS),
        ("reference_audio", MAX_REFERENCE_AUDIO),
    ],
)
def test_reference_list_caps_match_seedance_2_5_limits(parameter_name: str, cap: int) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    parameter_list = _parameter_list_by_name(node, parameter_name)

    assert parameter_list.max_items == cap


def test_reference_videos_carries_upload_badge() -> None:
    # Seedance cannot read video base64, so the node uploads each video for a public URL; the
    # badge is how the user learns that before running.
    node = Seedance25VideoGeneration(name="Seedance25")
    badge = _parameter_by_name(node, "reference_videos").get_badge()
    assert badge is not None
    assert badge.variant == "cloud-upload"


# --- Parameter visibility per task -----------------------------------------------------------


@pytest.mark.parametrize(
    ("task", "expect_frames", "expect_references"),
    [
        (SeedanceTask.TEXT_TO_VIDEO, False, False),
        (SeedanceTask.FIRST_LAST_FRAME, True, False),
        (SeedanceTask.REFERENCE_TO_VIDEO, False, True),
        (SeedanceTask.VIDEO_EDITING, False, True),
        (SeedanceTask.VIDEO_EXTENSION, False, True),
    ],
)
def test_media_input_visibility_follows_task(task: SeedanceTask, expect_frames: bool, expect_references: bool) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", task)

    for name in ("first_frame", "last_frame"):
        assert _parameter_by_name(node, name).ui_options.get("hide", False) is not expect_frames
    for name in ("reference_images", "reference_videos", "reference_audio"):
        assert _parameter_by_name(node, name).ui_options.get("hide", False) is not expect_references


def test_last_frame_outputs_hidden_until_requested() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert _parameter_by_name(node, "last_frame_url").ui_options.get("hide") is True
    assert _parameter_by_name(node, "last_frame_file").ui_options.get("hide") is True

    node.set_parameter_value("return_last_frame", True)
    assert _parameter_by_name(node, "last_frame_url").ui_options.get("hide", False) is False
    assert _parameter_by_name(node, "last_frame_file").ui_options.get("hide", False) is False


# --- Ratio / duration narrowing --------------------------------------------------------------


@pytest.mark.parametrize(
    "task",
    [SeedanceTask.FIRST_LAST_FRAME, SeedanceTask.VIDEO_EDITING, SeedanceTask.VIDEO_EXTENSION],
)
def test_ratio_narrows_to_adaptive_for_constrained_tasks(task: SeedanceTask) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", task)
    assert _option_choices(node, "ratio") == list(ADAPTIVE_ONLY_RATIO_CHOICES)


@pytest.mark.parametrize("task", [SeedanceTask.TEXT_TO_VIDEO, SeedanceTask.REFERENCE_TO_VIDEO])
def test_ratio_offers_all_choices_for_unconstrained_tasks(task: SeedanceTask) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", task)
    assert _option_choices(node, "ratio") == list(ALL_RATIO_CHOICES)


def test_duration_narrows_to_smart_only_for_video_editing() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.VIDEO_EDITING)
    assert _option_choices(node, "duration") == [SMART_DURATION]


@pytest.mark.parametrize(
    "task",
    [
        SeedanceTask.TEXT_TO_VIDEO,
        SeedanceTask.FIRST_LAST_FRAME,
        SeedanceTask.REFERENCE_TO_VIDEO,
        SeedanceTask.VIDEO_EXTENSION,
    ],
)
def test_duration_offers_full_range_for_other_tasks(task: SeedanceTask) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", task)
    assert _option_choices(node, "duration") == list(ALL_DURATION_CHOICES)


def test_switching_task_coerces_out_of_range_ratio_and_duration() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("ratio", "16:9")
    node.set_parameter_value("duration", 12)

    node.set_parameter_value("task", SeedanceTask.VIDEO_EDITING)

    assert node.get_parameter_value("ratio") == "adaptive"
    assert node.get_parameter_value("duration") == SMART_DURATION


def test_narrowed_choices_recover_after_a_save_reload_cycle() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.FIRST_LAST_FRAME)

    # A saved workflow replays the merged ui_options into the parameter's stored dict on load,
    # where "simple_dropdown" shadows whatever choices the trait carries afterwards. Reproduce
    # that stored state, then widen the choices by switching back to an unconstrained task.
    for parameter_name in ("ratio", "duration"):
        parameter = _parameter_by_name(node, parameter_name)
        parameter.ui_options = dict(parameter.ui_options)

    node.set_parameter_value("task", SeedanceTask.TEXT_TO_VIDEO)

    assert _option_choices(node, "ratio") == list(ALL_RATIO_CHOICES)
    assert _option_choices(node, "duration") == list(ALL_DURATION_CHOICES)
    assert _parameter_by_name(node, "ratio").ui_options["simple_dropdown"] == list(ALL_RATIO_CHOICES)


# --- Resolution ------------------------------------------------------------------------------


def test_resolution_dropdown_offers_every_supported_tier() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert _option_choices(node, "resolution") == ["480p", "720p", "1080p", "4k"]


@pytest.mark.parametrize("task", list(SeedanceTask))
def test_resolution_choices_do_not_depend_on_the_task(task: SeedanceTask) -> None:
    # Unlike ratio and duration, the provider documents resolution with no per-task constraint, so
    # switching tasks must never narrow the tiers or coerce the selected one.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("resolution", "1080p")
    node.set_parameter_value("task", task)

    assert _option_choices(node, "resolution") == RESOLUTION_CHOICES
    assert node.get_parameter_value("resolution") == "1080p"


# --- Validation: media matches task ----------------------------------------------------------


@pytest.mark.parametrize("model_id", list(SEEDANCE_MODEL_CAPABILITIES))
@pytest.mark.parametrize("prompt", ["", "   "])
def test_text_to_video_requires_a_prompt(model_id: str, prompt: str) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("model_id", model_id)
    node.set_parameter_value("prompt", prompt)

    with pytest.raises(ValueError, match="needs a prompt"):
        node._validate_parameters(node._get_parameters())


def test_first_last_frame_does_not_require_a_prompt() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.FIRST_LAST_FRAME)
    node.set_parameter_value("first_frame", ImageUrlArtifact("https://example.com/first.png"))

    node._validate_parameters(node._get_parameters())


def test_text_to_video_rejects_reference_inputs() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact("https://public.example/reference.mp4")])

    with pytest.raises(ValueError, match="reference image/video/audio inputs are only used"):
        node._validate_parameters(node._get_parameters())


def test_reference_to_video_rejects_frame_inputs() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("first_frame", "data:image/png;base64,AAA")

    with pytest.raises(ValueError, match="only used by the First/Last Frame task"):
        node._validate_parameters(node._get_parameters())


@pytest.mark.parametrize("task", [SeedanceTask.VIDEO_EDITING, SeedanceTask.VIDEO_EXTENSION])
def test_editing_and_extension_require_a_reference_video(task: SeedanceTask) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", task)
    node.set_parameter_value("prompt", "Extend and edit the scene")

    with pytest.raises(ValueError, match="requires at least one reference video"):
        node._validate_parameters(node._get_parameters())


def test_first_last_frame_accepts_frames_only() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.FIRST_LAST_FRAME)
    node.set_parameter_value("prompt", "The girl turns to face the camera")
    node.set_parameter_value("first_frame", "data:image/png;base64,AAA")
    node.set_parameter_value("last_frame", "data:image/png;base64,BBB")

    node._validate_parameters(node._get_parameters())


def test_audio_only_reference_input_is_accepted() -> None:
    # Seedance 2.5 accepts audio with no image or video, unlike the 2.0 series.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("prompt", "Animate a scene to match @Audio 1")
    _set_parameter_list_values(node, "reference_audio", ["data:audio/wav;base64,AAA"])

    node._validate_parameters(node._get_parameters())


def test_reference_to_video_requires_at_least_one_reference() -> None:
    # The provider defines a reference task by the presence of a reference asset, so with none the
    # request would contradict the task the node declares.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("prompt", "A quiet street at dusk")

    with pytest.raises(ValueError, match="requires at least one reference image, video, or audio"):
        node._validate_parameters(node._get_parameters())


# --- Validation: trigger keywords ------------------------------------------------------------


@pytest.mark.parametrize(
    ("task", "prompt"),
    [
        (SeedanceTask.VIDEO_EDITING, "Remove the background music from @Video 1"),
        (SeedanceTask.VIDEO_EDITING, "Replace the character in @Video 1"),
        (SeedanceTask.VIDEO_EXTENSION, "Extend @Video 1 backward"),
        (SeedanceTask.VIDEO_EXTENSION, "Continue the story after @Video 1"),
    ],
)
def test_trigger_keyword_present_passes_validation(task: SeedanceTask, prompt: str) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", task)
    node.set_parameter_value("prompt", prompt)
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact("https://public.example/reference.mp4")])

    node._validate_parameters(node._get_parameters())


@pytest.mark.parametrize("task", [SeedanceTask.VIDEO_EDITING, SeedanceTask.VIDEO_EXTENSION])
def test_missing_trigger_keyword_fails_before_submission(task: SeedanceTask) -> None:
    # The provider only reports a task misclassification asynchronously, after queueing, so this
    # check is what keeps the user from waiting on an avoidable failure.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", task)
    node.set_parameter_value("prompt", "A quiet street at dusk")
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact("https://public.example/reference.mp4")])

    with pytest.raises(ValueError, match="Include at least one of"):
        node._validate_parameters(node._get_parameters())


def test_reference_to_video_needs_no_trigger_keyword() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("prompt", "A quiet street at dusk, styled after @Image 1")
    _set_parameter_list_values(node, "reference_images", [ImageUrlArtifact("https://public.example/style.png")])

    node._validate_parameters(node._get_parameters())


# --- Validation: reference counts ------------------------------------------------------------


def test_too_many_reference_images_is_rejected() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    params = node._get_parameters()
    params["reference_images"] = [f"data:image/png;base64,{index}" for index in range(MAX_REFERENCE_IMAGES + 1)]

    with pytest.raises(ValueError, match=f"up to {MAX_REFERENCE_IMAGES} reference images"):
        node._validate_parameters(params)


def test_too_many_reference_videos_is_rejected() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    params = node._get_parameters()
    params["reference_videos"] = [f"https://public.example/{index}.mp4" for index in range(MAX_REFERENCE_VIDEOS + 1)]

    with pytest.raises(ValueError, match=f"up to {MAX_REFERENCE_VIDEOS} reference videos"):
        node._validate_parameters(params)


@pytest.mark.parametrize("model_id", list(SEEDANCE_MODEL_CAPABILITIES))
def test_per_kind_caps_sum_to_the_total_cap_for_every_model(model_id: str) -> None:
    # Validation enforces the per-kind caps only. That is enough to enforce the total because the
    # caps sum to it, so this pins the arithmetic for every row: a future bump to one cap, or a new
    # model whose caps do not add up, fails here instead of failing at the provider after submission.
    capabilities = SEEDANCE_MODEL_CAPABILITIES[model_id]
    per_kind_sum = (
        capabilities.max_reference_images + capabilities.max_reference_videos + capabilities.max_reference_audio
    )
    assert per_kind_sum == capabilities.max_total_references


def test_every_model_has_its_own_display_name() -> None:
    names = [capabilities.display_name for capabilities in SEEDANCE_MODEL_CAPABILITIES.values()]
    assert all(names)
    assert len(set(names)) == len(names)


def test_reference_lists_at_every_cap_are_accepted() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    params = node._get_parameters()
    params["reference_images"] = [f"data:image/png;base64,{index}" for index in range(MAX_REFERENCE_IMAGES)]
    params["reference_videos"] = [f"https://public.example/{index}.mp4" for index in range(MAX_REFERENCE_VIDEOS)]
    params["reference_audio"] = [f"data:audio/wav;base64,{index}" for index in range(MAX_REFERENCE_AUDIO)]

    node._validate_parameters(params)


# --- Validation: ratio and duration ----------------------------------------------------------


def test_video_editing_rejects_specified_ratio_arriving_over_a_connection() -> None:
    # The dropdown is narrowed to adaptive, but a connected value bypasses the dropdown.
    node = _editing_node()
    params = node._get_parameters()
    params["ratio"] = "16:9"

    with pytest.raises(ValueError, match="only supports ratio adaptive"):
        node._validate_parameters(params)


def test_video_editing_rejects_specified_duration() -> None:
    node = _editing_node()
    params = node._get_parameters()
    params["duration"] = 10

    with pytest.raises(ValueError, match=f"only supports duration {SMART_DURATION}"):
        node._validate_parameters(params)


def test_out_of_range_duration_is_rejected() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    params = node._get_parameters()
    params["duration"] = 45

    with pytest.raises(ValueError, match="supports duration between 4-30 seconds"):
        node._validate_parameters(params)


def test_unknown_task_is_reported() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    params = node._get_parameters()
    params["task"] = "Motion Transfer"

    with pytest.raises(ValueError, match="Unknown task"):
        node._validate_parameters(params)


# --- Validation: resolution ------------------------------------------------------------------


@pytest.mark.parametrize("resolution", ["4K", "1080P", "720", "8k", "", None])
def test_unsupported_resolution_arriving_over_a_connection_is_rejected(resolution: str | None) -> None:
    # The dropdown only offers supported tiers, but a connected value bypasses the dropdown.
    node = Seedance25VideoGeneration(name="Seedance25")
    params = node._get_parameters()
    params["resolution"] = resolution

    with pytest.raises(ValueError, match="supports resolution 480p, 720p, 1080p, 4k"):
        node._validate_parameters(params)


@pytest.mark.parametrize("resolution", RESOLUTION_CHOICES)
def test_every_offered_resolution_passes_validation(resolution: str) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("prompt", "A fox runs through a forest")
    node.set_parameter_value("resolution", resolution)

    node._validate_parameters(node._get_parameters())


# --- Payload ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_text_to_video_payload_carries_all_settings() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("prompt", "  A fox runs through a forest  ")
    node.set_parameter_value("resolution", "480p")
    node.set_parameter_value("ratio", "16:9")
    node.set_parameter_value("duration", 8)
    node.set_parameter_value("generate_audio", True)
    node.set_parameter_value("output_format", "mov")
    node.set_parameter_value("watermark", True)
    node.set_parameter_value("return_last_frame", True)

    payload = await node._build_payload()

    assert payload == {
        "model": SEEDANCE_2_5_MODEL_ID,
        "resolution": "480p",
        "ratio": "16:9",
        "duration": 8,
        "generate_audio": True,
        "output_format": "mov",
        "watermark": True,
        "return_last_frame": True,
        "content": [{"type": "text", "text": "A fox runs through a forest"}],
    }


@pytest.mark.asyncio
async def test_4k_reaches_the_payload_verbatim() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("prompt", "A fox runs through a forest")
    node.set_parameter_value("resolution", "4k")

    assert (await node._build_payload())["resolution"] == "4k"


@pytest.mark.asyncio
async def test_1080p_reaches_the_payload_verbatim() -> None:
    # The tier drives the provider's encoding and our billing rate, so it must pass through as-is.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("prompt", "A fox runs through a forest")
    node.set_parameter_value("resolution", "1080p")

    payload = await node._build_payload()

    assert payload["resolution"] == "1080p"


def _image_data_uri(width: int, height: int) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color=(90, 120, 60)).save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _decode_image_size(data_uri: str) -> tuple[int, int]:
    _, _, encoded = data_uri.partition(";base64,")
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as img:
        return img.size


@pytest.mark.asyncio
async def test_oversized_frame_is_downscaled_to_the_provider_cap() -> None:
    # Seedance rejects input images whose width or height exceeds 6000px (the 2.5 backend fails
    # the whole task; 2.0's downscales silently), so the node downscales before sending.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.FIRST_LAST_FRAME)
    node.set_parameter_value("prompt", "Drone Shot")
    node.set_parameter_value("first_frame", ImageUrlArtifact(_image_data_uri(6500, 2000)))

    payload = await node._build_payload()

    frame_uri = payload["content"][1]["image_url"]["url"]
    assert _decode_image_size(frame_uri) == (6000, 1846)


@pytest.mark.asyncio
async def test_within_limit_frame_bytes_pass_through_unchanged() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.FIRST_LAST_FRAME)
    node.set_parameter_value("prompt", "Drone Shot")
    within_limit_uri = _image_data_uri(1280, 720)
    node.set_parameter_value("first_frame", ImageUrlArtifact(within_limit_uri))

    payload = await node._build_payload()

    assert payload["content"][1]["image_url"]["url"] == within_limit_uri


@pytest.mark.asyncio
async def test_undecodable_image_data_uri_passes_through_unchanged() -> None:
    # Seedance accepts formats PIL has no codec for (HEIC/HEIF), so bytes PIL cannot decode must
    # be sent unchanged rather than blocked by the downscale check.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.FIRST_LAST_FRAME)
    node.set_parameter_value("prompt", "Drone Shot")
    heic_like_uri = "data:image/heic;base64," + base64.b64encode(b"not decodable by PIL").decode()
    node.set_parameter_value("first_frame", ImageUrlArtifact(heic_like_uri))

    payload = await node._build_payload()

    assert payload["content"][1]["image_url"]["url"] == heic_like_uri


@pytest.mark.asyncio
async def test_first_last_frame_payload_assigns_frame_roles() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.FIRST_LAST_FRAME)
    node.set_parameter_value("prompt", "The girl turns to face the camera")
    node.set_parameter_value("first_frame", ImageUrlArtifact("https://public.example/first.png"))
    node.set_parameter_value("last_frame", ImageUrlArtifact("https://public.example/last.png"))

    payload = await node._build_payload()

    assert payload["content"] == [
        {"type": "text", "text": "The girl turns to face the camera"},
        {"type": "image_url", "image_url": {"url": "https://public.example/first.png"}, "role": "first_frame"},
        {"type": "image_url", "image_url": {"url": "https://public.example/last.png"}, "role": "last_frame"},
    ]


@pytest.mark.asyncio
async def test_reference_payload_preserves_list_order_per_kind() -> None:
    # List order is what @Image N / @Video N / @Audio N in the prompt resolve against.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("prompt", "@Image 1 walks toward @Image 2 while @Audio 1 plays")
    _set_parameter_list_values(
        node,
        "reference_images",
        [
            ImageUrlArtifact("https://public.example/one.png"),
            ImageUrlArtifact("https://public.example/two.png"),
        ],
    )
    _set_parameter_list_values(
        node,
        "reference_videos",
        [
            VideoUrlArtifact("https://public.example/first.mp4"),
            VideoUrlArtifact("https://public.example/second.mp4"),
        ],
    )
    _set_parameter_list_values(node, "reference_audio", ["https://public.example/track.mp3"])

    payload = await node._build_payload()

    assert payload["content"] == [
        {"type": "text", "text": "@Image 1 walks toward @Image 2 while @Audio 1 plays"},
        {
            "type": "image_url",
            "image_url": {"url": "https://public.example/one.png"},
            "role": "reference_image",
        },
        {
            "type": "image_url",
            "image_url": {"url": "https://public.example/two.png"},
            "role": "reference_image",
        },
        {
            "type": "video_url",
            "video_url": {"url": "https://public.example/first.mp4"},
            "role": "reference_video",
        },
        {
            "type": "video_url",
            "video_url": {"url": "https://public.example/second.mp4"},
            "role": "reference_video",
        },
        {
            "type": "audio_url",
            "audio_url": {"url": "https://public.example/track.mp3"},
            "role": "reference_audio",
        },
    ]


@pytest.mark.asyncio
async def test_non_public_reference_video_is_uploaded_for_a_public_url(upload_env, tmp_path) -> None:
    # Seedance rejects video base64, so a local/non-public video must be uploaded first. Asserted
    # against the engine's real get_public_url_for_parameter, so the upload has to actually happen
    # rather than being mocked into existence.
    local_clip = tmp_path / "local-clip.mp4"
    local_clip.write_bytes(b"clip bytes")
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("prompt", "Match the motion in @Video 1")
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact(str(local_clip))])

    payload = await node._build_payload()

    assert payload["content"][1] == {
        "type": "video_url",
        "video_url": {"url": upload_env.signed_url},
        "role": "reference_video",
    }
    assert len(upload_env.uploaded_keys) == 1
    assert upload_env.uploaded_keys[0].endswith("/local-clip.mp4")


@pytest.mark.asyncio
async def test_build_payload_registers_private_asset_references(monkeypatch: pytest.MonkeyPatch) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("prompt", "Animate the reference portrait")
    _set_parameter_list_values(
        node,
        "reference_images",
        [create_provider_asset_reference(value="https://public.example/portrait.png", asset_kind=ASSET_KIND_IMAGE)],
    )

    registered: list[tuple[str, str]] = []

    async def fake_create_provider_asset(self, ref, public_url: str, asset_kind: str, headers: dict[str, str]) -> str:  # noqa: ANN001, ARG001
        registered.append((public_url, asset_kind))
        return "provider-asset-id"

    async def fake_poll_provider_asset(
        self, provider_asset_id: str, headers: dict[str, str], *, label: str
    ) -> seedance_common.ActiveProviderAsset:
        assert provider_asset_id == "provider-asset-id"
        assert label == "reference image 1"
        return seedance_common.ActiveProviderAsset(asset_id="generated-asset-id", group_id=None)

    monkeypatch.setattr(Seedance25VideoGeneration, "_create_provider_asset", fake_create_provider_asset)
    monkeypatch.setattr(Seedance25VideoGeneration, "_poll_provider_asset", fake_poll_provider_asset)
    monkeypatch.setattr(seedance_common, "require_proxy_credential", lambda _name, *, attempted: "test-key")

    payload = await node._build_payload()

    assert registered == [("https://public.example/portrait.png", ASSET_KIND_IMAGE)]
    assert payload["content"][1] == {
        "type": "image_url",
        "image_url": {"url": "asset://generated-asset-id"},
        "role": "reference_image",
    }


# --- Omni reference task type ----------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task", "prompt", "expected"),
    [
        (SeedanceTask.REFERENCE_TO_VIDEO, "A street at dusk, styled after @Image 1", "reference"),
        (SeedanceTask.VIDEO_EDITING, "Remove the background music from @Video 1", "edit"),
        (SeedanceTask.VIDEO_EXTENSION, "Extend @Video 1 backward", "extend"),
    ],
)
async def test_reference_subtasks_are_declared_to_the_provider(task: SeedanceTask, prompt: str, expected: str) -> None:
    # Declaring the subtask is what moves the provider's ratio/duration checks to submission time.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", task)
    node.set_parameter_value("prompt", prompt)
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact("https://public.example/reference.mp4")])

    payload = await node._build_payload()

    assert payload["omni_reference_task_type"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("task", [SeedanceTask.TEXT_TO_VIDEO, SeedanceTask.FIRST_LAST_FRAME])
async def test_non_reference_tasks_omit_the_task_type(task: SeedanceTask) -> None:
    # Neither is an omni reference task, and omitting the field is what the provider treats as auto.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", task)
    node.set_parameter_value("prompt", "A fox runs through a forest")

    payload = await node._build_payload()

    assert "omni_reference_task_type" not in payload


def test_every_task_declares_a_value_the_provider_accepts() -> None:
    accepted = {None, *OmniReferenceTaskType}
    for task, constraints in TASK_CONSTRAINTS.items():
        assert constraints.omni_reference_task_type in accepted, task


# --- Private-asset gating --------------------------------------------------------------------


def test_private_assets_active_regardless_of_byok() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert node._private_assets_active() is True

    node.set_parameter_value("api_key_provider", True)
    assert node._is_byok_enabled() is True
    assert node._private_assets_active() is True


def test_byok_node_rejects_a_griptape_account_reference() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("api_key_provider", True)
    _set_parameter_list_values(
        node,
        "reference_images",
        [create_provider_asset_reference(value="https://public.example/portrait.png", asset_kind=ASSET_KIND_IMAGE)],
    )

    with pytest.raises(ValueError, match="Turn this node.s API Key Provider"):
        node._validate_parameters(node._get_parameters())


def test_griptape_account_node_rejects_a_byok_reference() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    _set_parameter_list_values(
        node,
        "reference_images",
        [
            create_byok_provider_asset_reference(
                value="https://public.example/portrait.png", asset_kind=ASSET_KIND_IMAGE
            )
        ],
    )

    with pytest.raises(ValueError, match="Turn this node.s API Key Provider"):
        node._validate_parameters(node._get_parameters())


@pytest.mark.usefixtures("byteplus_asset_secrets")
def test_byok_node_accepts_a_matching_byok_reference() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("api_key_provider", True)
    node.set_parameter_value("auto_register", True)
    _set_parameter_list_values(
        node,
        "reference_images",
        [
            create_byok_provider_asset_reference(
                value="https://public.example/portrait.png", asset_kind=ASSET_KIND_IMAGE
            )
        ],
    )

    node._validate_parameters(node._get_parameters())


@pytest.mark.usefixtures("byteplus_asset_secrets")
def test_liveness_face_reference_requires_byok() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("api_key_provider", True)
    node.set_parameter_value("auto_register", True)
    _set_parameter_list_values(
        node,
        "reference_images",
        [
            create_byok_provider_asset_reference(
                value="https://public.example/portrait.png",
                asset_kind=ASSET_KIND_IMAGE,
                group_type=ASSET_GROUP_TYPE_LIVENESS_FACE,
                group_id="grp_1",
            )
        ],
    )

    node._validate_parameters(node._get_parameters())


# --- auto_register: BYOK-only visibility and the refusal when it's off ---------------------


def test_auto_register_hidden_until_byok_is_enabled() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    auto_register = _parameter_by_name(node, "auto_register")
    assert auto_register.ui_options.get("hide") is True

    node.set_parameter_value("api_key_provider", True)
    assert auto_register.ui_options.get("hide") is False

    node.set_parameter_value("api_key_provider", False)
    assert auto_register.ui_options.get("hide") is True


def test_byok_refuses_an_unregistered_reference_when_auto_register_is_off() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("api_key_provider", True)
    _set_parameter_list_values(
        node,
        "reference_images",
        [
            create_byok_provider_asset_reference(
                value="https://public.example/portrait.png", asset_kind=ASSET_KIND_IMAGE
            )
        ],
    )

    with pytest.raises(ValueError, match="Auto-Register References is off"):
        node._validate_parameters(node._get_parameters())


def test_byok_allows_an_already_registered_reference_when_auto_register_is_off() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("api_key_provider", True)
    _set_parameter_list_values(
        node,
        "reference_images",
        [create_registered_provider_asset_reference("asset_123", ASSET_KIND_IMAGE)],
    )

    node._validate_parameters(node._get_parameters())


def test_griptape_account_ignores_auto_register() -> None:
    """auto_register is BYOK-only: the Griptape account registers per run regardless of it."""
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    _set_parameter_list_values(
        node,
        "reference_images",
        [create_provider_asset_reference(value="https://public.example/portrait.png", asset_kind=ASSET_KIND_IMAGE)],
    )

    node._validate_parameters(node._get_parameters())


def test_byok_asset_credential_is_checked_before_a_run_that_will_register(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise(_config: object) -> str:
        msg = "BYTEPLUS_ACCESS_KEY is not set. Add it in Settings → API Keys & Secrets, then run the node again."
        raise ValueError(msg)

    monkeypatch.setattr(seedance_common, "resolve_auth_info", _raise)

    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("api_key_provider", True)
    node.set_parameter_value("auto_register", True)
    _set_parameter_list_values(
        node,
        "reference_images",
        [
            create_byok_provider_asset_reference(
                value="https://public.example/portrait.png", asset_kind=ASSET_KIND_IMAGE
            )
        ],
    )

    with pytest.raises(ValueError, match="BYTEPLUS_ACCESS_KEY is not set"):
        node._validate_parameters(node._get_parameters())


def test_byok_asset_credential_is_not_checked_when_nothing_needs_registering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise(_config: object) -> str:
        pytest.fail("the asset credential must not be resolved when no reference needs registering")

    monkeypatch.setattr(seedance_common, "resolve_auth_info", _raise)

    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("api_key_provider", True)
    node.set_parameter_value("auto_register", True)
    _set_parameter_list_values(
        node,
        "reference_images",
        [create_registered_provider_asset_reference("asset_123", ASSET_KIND_IMAGE)],
    )

    node._validate_parameters(node._get_parameters())


def test_mismatched_private_asset_kind_is_rejected() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    _set_parameter_list_values(
        node,
        "reference_images",
        [create_provider_asset_reference(value="https://public.example/clip.mp4", asset_kind=ASSET_KIND_VIDEO)],
    )

    with pytest.raises(ValueError, match=f"A {ASSET_KIND_VIDEO} private-asset reference is connected"):
        node._validate_parameters(node._get_parameters())


def test_audio_private_asset_reference_is_accepted_on_the_audio_input() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("prompt", "Match the voice in @Audio 1")
    _set_parameter_list_values(
        node,
        "reference_audio",
        [create_provider_asset_reference(value="https://public.example/voice.wav", asset_kind=ASSET_KIND_AUDIO)],
    )

    node._validate_parameters(node._get_parameters())


# --- Output format / filename ----------------------------------------------------------------


def test_output_filename_extension_follows_output_format() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert node.get_parameter_value("output_file") == "seedance_2_5_video.mp4"

    node.set_parameter_value("output_format", "mov")
    assert node.get_parameter_value("output_file") == "seedance_2_5_video.mov"

    node.set_parameter_value("output_format", "mp4")
    assert node.get_parameter_value("output_file") == "seedance_2_5_video.mp4"


def test_custom_output_filename_is_not_rewritten_by_output_format() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("output_file", "my_shot.mp4")

    node.set_parameter_value("output_format", "mov")

    assert node.get_parameter_value("output_file") == "my_shot.mp4"


# --- Result parsing --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parse_result_saves_last_frame_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("return_last_frame", True)

    saved_media_calls: list[str] = []

    async def fake_save_generated_media(self, generation_id, output_param, artifact_factory, **kwargs) -> bool:
        saved_media_calls.append(generation_id)
        self.parameter_output_values[output_param] = artifact_factory("https://hosted.example/output.mp4", "video.mp4")
        return True

    downloaded: list[str] = []

    async def fake_download_bytes(url: str) -> bytes:
        downloaded.append(url)
        return b"last-frame-bytes"

    saved_bytes: list[bytes] = []

    class FakeSavedFile:
        location = "project://seedance_2_5_last_frame.png"
        name = "seedance_2_5_last_frame.png"

    class FakeDestination:
        async def awrite_bytes(self, data: bytes) -> FakeSavedFile:
            saved_bytes.append(data)
            return FakeSavedFile()

    monkeypatch.setattr(Seedance25VideoGeneration, "_save_generated_media", fake_save_generated_media)
    monkeypatch.setattr(Seedance25VideoGeneration, "_download_bytes_from_url", staticmethod(fake_download_bytes))
    monkeypatch.setattr(node._last_frame_file, "build_file", lambda **kwargs: FakeDestination())

    await node._parse_result(
        {"content": {"last_frame_url": "https://public.example/output_last.png"}},
        "generation-1",
    )

    assert saved_media_calls == ["generation-1"]
    assert downloaded == ["https://public.example/output_last.png"]
    assert saved_bytes == [b"last-frame-bytes"]
    assert node.parameter_output_values["last_frame_url"].value == "project://seedance_2_5_last_frame.png"


@pytest.mark.asyncio
async def test_parse_result_skips_last_frame_when_not_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")

    async def fake_save_generated_media(self, generation_id, output_param, artifact_factory, **kwargs) -> bool:
        self.parameter_output_values[output_param] = artifact_factory("https://hosted.example/output.mp4", "video.mp4")
        return True

    def fail_if_called(url: str) -> bytes:
        raise AssertionError("the last frame must not be downloaded unless return_last_frame is set")

    monkeypatch.setattr(Seedance25VideoGeneration, "_save_generated_media", fake_save_generated_media)
    monkeypatch.setattr(Seedance25VideoGeneration, "_download_bytes_from_url", staticmethod(fail_if_called))

    await node._parse_result(
        {"content": {"last_frame_url": "https://public.example/output_last.png"}},
        "generation-1",
    )

    assert "last_frame_url" not in node.parameter_output_values


@pytest.mark.asyncio
async def test_failed_last_frame_download_does_not_fail_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    # The video already succeeded (and was billed), so a missing last frame is logged, not fatal.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("return_last_frame", True)

    async def fake_save_generated_media(self, generation_id, output_param, artifact_factory, **kwargs) -> bool:
        self.parameter_output_values[output_param] = artifact_factory("https://hosted.example/output.mp4", "video.mp4")
        return True

    async def failing_download(url: str) -> bytes:
        msg = "410 Gone"
        raise RuntimeError(msg)

    monkeypatch.setattr(Seedance25VideoGeneration, "_save_generated_media", fake_save_generated_media)
    monkeypatch.setattr(Seedance25VideoGeneration, "_download_bytes_from_url", staticmethod(failing_download))

    await node._parse_result(
        {"content": {"last_frame_url": "https://public.example/output_last.png"}},
        "generation-1",
    )

    assert node.parameter_output_values["video_url"].value == "https://hosted.example/output.mp4"
    assert "last_frame_url" not in node.parameter_output_values


@pytest.mark.asyncio
async def test_parse_result_skips_last_frame_when_video_is_not_hosted(monkeypatch: pytest.MonkeyPatch) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("return_last_frame", True)

    async def fake_save_generated_media(self, generation_id, output_param, artifact_factory, **kwargs) -> bool:
        self.parameter_output_values[output_param] = None
        self._set_status_results(was_successful=False, result_details="no video hosted")
        return False

    def fail_if_called(url: str) -> bytes:
        raise AssertionError("the last frame must not be downloaded when the video was not saved")

    monkeypatch.setattr(Seedance25VideoGeneration, "_save_generated_media", fake_save_generated_media)
    monkeypatch.setattr(Seedance25VideoGeneration, "_download_bytes_from_url", staticmethod(fail_if_called))

    await node._parse_result({"content": {}}, "generation-1")

    assert node.parameter_output_values["video_url"] is None
    assert node.parameter_output_values["was_successful"] is False
    assert "last_frame_url" not in node.parameter_output_values


# --- Draft and final generation ---------------------------------------------------------------


def test_default_mode_and_visibility() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert node.get_parameter_value("mode") == GenerationMode.NORMAL
    assert _option_choices(node, "mode") == [mode.value for mode in GenerationMode]
    assert _parameter_by_name(node, "draft_task_id").ui_options.get("hide") is True
    assert _parameter_by_name(node, "draft_task_id_output").ui_options.get("hide") is True
    assert _parameter_by_name(node, "resolution").ui_options.get("hide", False) is False


def test_draft_task_id_input_and_output_are_distinguishable() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    draft_input = _parameter_by_name(node, "draft_task_id")
    draft_output = _parameter_by_name(node, "draft_task_id_output")
    assert draft_input.ui_options["display_name"] != draft_output.ui_options["display_name"]
    assert draft_input.ui_options["placeholder_text"]
    assert draft_output.ui_options["placeholder_text"]
    assert draft_input.ui_options["placeholder_text"] != draft_output.ui_options["placeholder_text"]


@pytest.mark.parametrize("initial_setup", [False, True])
def test_mode_visibility_and_workflow_load(initial_setup: bool) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("mode", GenerationMode.FINAL, initial_setup=initial_setup)
    for name in ("task", "prompt", "resolution", "ratio", "duration", "generate_audio", "reference_images"):
        assert _parameter_by_name(node, name).ui_options.get("hide") is True
    assert not _parameter_by_name(node, "draft_task_id").ui_options.get("hide", False)
    for name in ("final_resolution", "output_format", "watermark", "return_last_frame"):
        assert not _parameter_by_name(node, name).ui_options.get("hide", False)

    node.set_parameter_value("mode", GenerationMode.DRAFT, initial_setup=initial_setup)
    assert _parameter_by_name(node, "draft_task_id").ui_options.get("hide") is True
    assert _parameter_by_name(node, "final_resolution").ui_options.get("hide") is True
    assert _parameter_by_name(node, "resolution").ui_options.get("hide") is True
    assert not _parameter_by_name(node, "draft_task_id_output").ui_options.get("hide", False)
    assert not _parameter_by_name(node, "reference_images").ui_options.get("hide", False)

    node.set_parameter_value("mode", GenerationMode.NORMAL, initial_setup=initial_setup)
    assert not _parameter_by_name(node, "resolution").ui_options.get("hide", False)
    assert _parameter_by_name(node, "final_resolution").ui_options.get("hide") is True


@pytest.mark.asyncio
async def test_draft_payload_forces_480p_without_changing_normal_resolution() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("resolution", "1080p")
    node.set_parameter_value("mode", GenerationMode.DRAFT)
    node.set_parameter_value("prompt", "A fox")
    payload = await node._build_payload()
    assert payload["draft"] is True
    assert payload["resolution"] == "480p"
    assert payload["content"] == [{"type": "text", "text": "A fox"}]
    node.set_parameter_value("mode", GenerationMode.NORMAL)
    assert (await node._build_payload())["resolution"] == "1080p"
    assert "draft" not in await node._build_payload()


@pytest.mark.asyncio
async def test_final_payload_omits_all_inherited_inputs() -> None:
    node = _editing_node()
    node.set_parameter_value("mode", GenerationMode.FINAL)
    node.set_parameter_value("draft_task_id", "  cgt-draft-123  ")
    node.set_parameter_value("output_format", "mov")
    node.set_parameter_value("watermark", True)
    node.set_parameter_value("return_last_frame", True)
    node.set_parameter_value("resolution", "invalid connected value")
    node.set_parameter_value("ratio", "invalid connected value")
    node.set_parameter_value("duration", 99)
    assert await node._build_payload() == {
        "model": SEEDANCE_2_5_MODEL_ID,
        "resolution": "1080p",
        "content": [{"type": "draft_task", "draft_task": {"id": "cgt-draft-123"}}],
        "output_format": "mov",
        "watermark": True,
        "return_last_frame": True,
    }


def test_final_resolution_defaults_to_1080p_and_offers_4k() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    assert node.get_parameter_value("final_resolution") == "1080p"
    assert _option_choices(node, "final_resolution") == ["1080p", "4k"]


@pytest.mark.asyncio
async def test_final_4k_payload_keeps_normal_resolution() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("resolution", "720p")
    node.set_parameter_value("mode", GenerationMode.FINAL)
    node.set_parameter_value("draft_task_id", "cgt-draft-123")
    node.set_parameter_value("final_resolution", "4k")
    assert (await node._build_payload())["resolution"] == "4k"
    node.set_parameter_value("mode", GenerationMode.NORMAL)
    node.set_parameter_value("prompt", "A fox")
    assert (await node._build_payload())["resolution"] == "720p"


@pytest.mark.parametrize("final_resolution", ["480p", "720p", "4K", "", None])
def test_unsupported_final_resolution_over_a_connection_is_rejected(final_resolution: str | None) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("mode", GenerationMode.FINAL)
    params = node._get_parameters()
    params.update(draft_task_id="cgt-draft-123", final_resolution=final_resolution)
    with pytest.raises(ValueError, match="Final supports resolution 1080p, 4k"):
        node._validate_parameters(params)


@pytest.mark.asyncio
async def test_final_requires_provider_task_id() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("mode", GenerationMode.FINAL)
    node.set_parameter_value("draft_task_id", "   ")
    with pytest.raises(ValueError, match="completed provider Draft Task ID"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_unknown_connected_mode_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    original_get = node.get_parameter_value
    monkeypatch.setattr(
        node, "get_parameter_value", lambda name: "unexpected" if name == "mode" else original_get(name)
    )
    with pytest.raises(ValueError, match="Unknown mode"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_result_exposes_provider_id_only_for_completed_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")

    async def save_media(self, generation_id, output_param, artifact_factory, **kwargs) -> bool:
        return True

    monkeypatch.setattr(Seedance25VideoGeneration, "_save_generated_media", save_media)
    # The result, not the current mode, identifies the generation during Refresh.
    await node._parse_result({"draft": True, "id": "provider-draft"}, "proxy-generation")
    assert node.parameter_output_values["draft_task_id_output"] == "provider-draft"
    assert not _parameter_by_name(node, "draft_task_id_output").ui_options.get("hide", False)
    await node._parse_result({"draft": False, "id": "provider-final"}, "proxy-generation-2")
    assert node.parameter_output_values["draft_task_id_output"] == ""


@pytest.mark.asyncio
async def test_draft_missing_provider_id_fails_and_clears_stale_value(monkeypatch: pytest.MonkeyPatch) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.parameter_output_values["draft_task_id_output"] = "stale"

    async def save_media(self, generation_id, output_param, artifact_factory, **kwargs) -> bool:
        return True

    monkeypatch.setattr(Seedance25VideoGeneration, "_save_generated_media", save_media)
    await node._parse_result({"draft": True}, "proxy-generation")
    assert node.parameter_output_values["draft_task_id_output"] == ""
    assert node.parameter_output_values["was_successful"] is False


def test_failure_clears_provider_task_id() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.parameter_output_values["draft_task_id_output"] = "stale"
    node._set_safe_defaults()
    assert node.parameter_output_values["draft_task_id_output"] == ""


def test_validation_failure_clears_provider_task_id() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("mode", GenerationMode.FINAL)
    node.parameter_output_values["draft_task_id_output"] = "stale"
    assert node.validate_before_node_run()
    assert node.parameter_output_values["draft_task_id_output"] == ""


@pytest.mark.asyncio
async def test_refresh_uses_original_result_not_current_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("mode", GenerationMode.FINAL)
    node.parameter_output_values["generation_id"] = "proxy-generation"

    async def fetch_result(self, generation_id):
        assert generation_id == "proxy-generation"
        return {"draft": True, "id": "provider-draft"}

    async def save_media(self, generation_id, output_param, artifact_factory, **kwargs) -> bool:
        return True

    monkeypatch.setattr(Seedance25VideoGeneration, "_fetch_generation_result", fetch_result)
    monkeypatch.setattr(Seedance25VideoGeneration, "_save_generated_media", save_media)
    await node._refresh_completed("proxy-generation")
    assert node.parameter_output_values["draft_task_id_output"] == "provider-draft"
    assert node.parameter_output_values["generation_id"] == "proxy-generation"
    assert node.parameter_output_values["was_successful"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("marker_fields", "generation_id", "expected"),
    [
        ({}, "proxy-draft", "provider-id"),
        ({"draft": False}, "proxy-draft", ""),
        ({"draft": None}, "proxy-draft", ""),
        ({"draft": "true"}, "proxy-draft", ""),
        ({}, "other-generation", ""),
        ({"draft": True}, "other-generation", "provider-id"),
    ],
)
async def test_missing_draft_marker_uses_submitted_generation_not_current_mode(
    monkeypatch: pytest.MonkeyPatch, marker_fields: dict[str, object], generation_id: str, expected: str
) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node._submitted_draft_generation_id = "proxy-draft"
    node.set_parameter_value("mode", GenerationMode.FINAL)

    async def save_media(self, generation_id, output_param, artifact_factory, **kwargs) -> bool:
        return True

    monkeypatch.setattr(Seedance25VideoGeneration, "_save_generated_media", save_media)
    result = {"id": "provider-id", **marker_fields}
    await node._parse_result(result, generation_id)
    assert node.parameter_output_values["draft_task_id_output"] == expected


@pytest.mark.asyncio
async def test_submitted_generation_tracks_payload_mode(monkeypatch: pytest.MonkeyPatch) -> None:

    node = Seedance25VideoGeneration(name="Seedance25")

    async def submit(self, payload, headers, api_model_id):
        return "proxy-draft"

    monkeypatch.setattr(GriptapeProxyNode, "_submit_generation", submit)
    await node._submit_generation({"draft": True}, {}, SEEDANCE_2_5_MODEL_ID)
    assert node._submitted_draft_generation_id == "proxy-draft"
    await node._submit_generation({}, {}, SEEDANCE_2_5_MODEL_ID)
    assert node._submitted_draft_generation_id is None


@pytest.mark.asyncio
async def test_connected_final_mode_and_task_id(monkeypatch: pytest.MonkeyPatch) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    original_get = node.get_parameter_value
    connected = {"mode": GenerationMode.FINAL, "draft_task_id": "connected-provider-id"}
    monkeypatch.setattr(node, "get_parameter_value", lambda name: connected.get(name, original_get(name)))
    assert (await node._build_payload())["content"] == [
        {"type": "draft_task", "draft_task": {"id": "connected-provider-id"}}
    ]


# --- Seedance 2.5 Flash ------------------------------------------------------------------------

FLASH = SEEDANCE_MODEL_CAPABILITIES[SEEDANCE_2_5_FLASH_MODEL_ID]


def test_flash_offers_only_480p_and_720p() -> None:
    node = _flash_node()
    assert _option_choices(node, "resolution") == ["480p", "720p"]


@pytest.mark.parametrize("resolution", ["1080p", "4k"])
def test_switching_to_flash_falls_back_to_720p(resolution: str) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("resolution", resolution)
    node.set_parameter_value("model_id", SEEDANCE_2_5_FLASH_MODEL_ID)
    assert node.get_parameter_value("resolution") == "720p"


def test_switching_to_flash_keeps_a_supported_resolution() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("resolution", "480p")
    node.set_parameter_value("model_id", SEEDANCE_2_5_FLASH_MODEL_ID)
    assert node.get_parameter_value("resolution") == "480p"


def test_switching_back_from_flash_restores_every_tier() -> None:
    node = _flash_node()
    node.set_parameter_value("model_id", SEEDANCE_2_5_MODEL_ID)
    assert _option_choices(node, "resolution") == RESOLUTION_CHOICES
    assert _option_choices(node, "mode") == [mode.value for mode in GenerationMode]


@pytest.mark.parametrize("resolution", ["1080p", "4k"])
def test_flash_replaces_high_resolution_arriving_over_a_connection_and_warns(
    resolution: str, caplog: pytest.LogCaptureFixture
) -> None:
    # A connected value goes through set_parameter_value just as an editor edit does, so the dropdown
    # swaps it for its first choice. That swap has to be reported rather than silent.
    node = _flash_node()
    node.set_parameter_value("prompt", "A fox runs through a forest")
    with caplog.at_level(logging.WARNING, logger="griptape_nodes"):
        node.set_parameter_value("resolution", resolution)

    assert node.get_parameter_value("resolution") == "480p"
    assert f"{resolution!r} is not an available choice for resolution" in caplog.text
    assert "'480p' was used instead" in caplog.text
    node._validate_parameters(node._get_parameters())


@pytest.mark.parametrize("resolution", ["1080p", "4k"])
def test_flash_validation_still_rejects_high_resolution_written_past_the_dropdown(resolution: str) -> None:
    # Backstop for a value that never went through set_parameter_value.
    node = _flash_node()
    params = node._get_parameters()
    params["resolution"] = resolution

    with pytest.raises(ValueError, match="Seedance 2.5 Flash supports resolution 480p, 720p"):
        node._validate_parameters(params)


@pytest.mark.parametrize("resolution", ["1080p", "4k"])
def test_switching_to_flash_warns_when_it_resets_the_resolution(
    resolution: str, caplog: pytest.LogCaptureFixture
) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("resolution", resolution)

    with caplog.at_level(logging.WARNING, logger="griptape_nodes"):
        node.set_parameter_value("model_id", SEEDANCE_2_5_FLASH_MODEL_ID)

    assert node.get_parameter_value("resolution") == "720p"
    assert f"{resolution!r} is not available with the current settings" in caplog.text
    assert "resolution was reset to '720p'" in caplog.text


def test_valid_values_do_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    with caplog.at_level(logging.WARNING, logger="griptape_nodes"):
        node.set_parameter_value("resolution", "1080p")
        node.set_parameter_value("model_id", SEEDANCE_2_5_FLASH_MODEL_ID)
        node.set_parameter_value("resolution", "480p")

    # Moving to Flash resets 1080p, which is reported; the valid sets are not.
    assert caplog.text.count("resolution was reset") == 1
    assert "is not an available choice" not in caplog.text


def test_resolution_tooltip_names_flash_resolutions_from_the_capability_table() -> None:
    tooltip = _parameter_by_name(Seedance25VideoGeneration(name="Seedance25"), "resolution").tooltip
    assert "Seedance 2.5 Flash supports 480p and 720p only" in tooltip


def test_flash_offers_only_normal_mode() -> None:
    node = _flash_node()
    assert _option_choices(node, "mode") == [GenerationMode.NORMAL]
    assert _parameter_by_name(node, "draft_task_id").ui_options.get("hide") is True


@pytest.mark.parametrize("mode", [GenerationMode.DRAFT, GenerationMode.FINAL])
def test_switching_to_flash_resets_draft_and_final_to_normal(mode: GenerationMode) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("mode", mode)
    node.set_parameter_value("model_id", SEEDANCE_2_5_FLASH_MODEL_ID)
    assert node.get_parameter_value("mode") == GenerationMode.NORMAL
    assert _parameter_by_name(node, "draft_task_id").ui_options.get("hide") is True
    assert _parameter_by_name(node, "final_resolution").ui_options.get("hide") is True


@pytest.mark.parametrize("mode", [GenerationMode.DRAFT, GenerationMode.FINAL])
def test_flash_replaces_draft_and_final_arriving_over_a_connection_and_warns(
    mode: GenerationMode, caplog: pytest.LogCaptureFixture
) -> None:
    node = _flash_node()
    node.set_parameter_value("prompt", "A fox runs through a forest")
    with caplog.at_level(logging.WARNING, logger="griptape_nodes"):
        node.set_parameter_value("mode", mode)

    assert node.get_parameter_value("mode") == GenerationMode.NORMAL
    assert f"{str(mode)!r} is not an available choice for mode" in caplog.text
    node._validate_parameters(node._get_parameters())


@pytest.mark.parametrize("mode", [GenerationMode.DRAFT, GenerationMode.FINAL])
def test_flash_validation_still_rejects_draft_and_final_written_past_the_dropdown(mode: GenerationMode) -> None:
    node = _flash_node()
    params = node._get_parameters()
    params["mode"] = mode
    params["draft_task_id"] = "cgt-draft-123"
    params["final_resolution"] = "1080p"

    with pytest.raises(ValueError, match=f"Seedance 2.5 Flash does not support {mode} mode"):
        node._validate_parameters(params)


def test_flash_reference_caps_match_its_documented_limits() -> None:
    # BytePlus documents 10/5/5 for Flash and no separate combined total, so the total is their sum.
    assert (FLASH.max_reference_images, FLASH.max_reference_videos, FLASH.max_reference_audio) == (10, 5, 5)
    assert FLASH.max_total_references == 20


@pytest.mark.parametrize(
    ("parameter_name", "cap", "label", "item"),
    [
        ("reference_images", FLASH.max_reference_images, "reference images", "data:image/png;base64,{}"),
        ("reference_videos", FLASH.max_reference_videos, "reference videos", "https://public.example/{}.mp4"),
        ("reference_audio", FLASH.max_reference_audio, "reference audio clips", "data:audio/wav;base64,{}"),
    ],
)
def test_flash_rejects_references_over_its_caps(parameter_name: str, cap: int, label: str, item: str) -> None:
    node = _flash_node()
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    params = node._get_parameters()
    params[parameter_name] = [item.format(index) for index in range(cap + 1)]

    with pytest.raises(ValueError, match=f"Seedance 2.5 Flash supports up to {cap} {label}"):
        node._validate_parameters(params)


def test_flash_accepts_references_at_its_caps() -> None:
    node = _flash_node()
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    params = node._get_parameters()
    params["reference_images"] = [f"data:image/png;base64,{index}" for index in range(FLASH.max_reference_images)]
    params["reference_videos"] = [f"https://public.example/{index}.mp4" for index in range(FLASH.max_reference_videos)]
    params["reference_audio"] = [f"data:audio/wav;base64,{index}" for index in range(FLASH.max_reference_audio)]

    node._validate_parameters(params)


def test_unknown_model_arriving_over_a_connection_is_rejected() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    params = node._get_parameters()
    params["model_id"] = "dreamina-seedance-9-9"

    with pytest.raises(ValueError, match="Unknown model"):
        node._validate_parameters(params)


@pytest.mark.asyncio
async def test_flash_payload_names_the_flash_model() -> None:
    node = _flash_node()
    node.set_parameter_value("prompt", "A fox")
    node.set_parameter_value("resolution", "480p")
    payload = await node._build_payload()
    assert payload["model"] == SEEDANCE_2_5_FLASH_MODEL_ID
    assert payload["resolution"] == "480p"
    assert "draft" not in payload


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        # A workflow saved before the model choice existed has no model_id and keeps its settings.
        ({"mode": GenerationMode.DRAFT, "resolution": "1080p"}, (SEEDANCE_2_5_MODEL_ID, "Draft", "1080p")),
        (
            {"model_id": SEEDANCE_2_5_FLASH_MODEL_ID, "mode": GenerationMode.NORMAL, "resolution": "480p"},
            (SEEDANCE_2_5_FLASH_MODEL_ID, "Normal", "480p"),
        ),
    ],
)
def test_workflow_load_keeps_saved_model_mode_and_resolution(saved: dict, expected: tuple) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    for name, value in saved.items():
        node.set_parameter_value(name, value, initial_setup=True)

    assert (
        node.get_parameter_value("model_id"),
        node.get_parameter_value("mode"),
        node.get_parameter_value("resolution"),
    ) == expected


# --- Reference uploads after a Draft -----------------------------------------------------------


class _UploadRun:
    """A faked run that uploads references, recording which uploads cleanup deleted."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path, **outcome: object) -> None:
        self.node = Seedance25VideoGeneration(name="Seedance25")
        self.scratch_names: list[str] = []
        self.registration_helpers: list[PublicArtifactUrlParameter] = []
        self.deleted: list[PublicArtifactUrlParameter] = []
        local_clip = tmp_path / "local-clip.mp4"
        local_clip.write_bytes(b"clip bytes")
        portrait = tmp_path / "portrait.png"
        portrait.write_bytes(b"portrait bytes")
        run = self

        async def process_generation(self: Seedance25VideoGeneration) -> None:
            # A payload reference, then a private-asset registration whose URL never reaches it.
            await self._resolve_public_url_for_media(
                VideoUrlArtifact(str(local_clip)), artifact_type="VideoUrlArtifact"
            )
            if outcome.get("register_private_asset"):
                await self._resolve_public_url_for_asset(
                    create_provider_asset_reference(value=str(portrait), asset_kind=ASSET_KIND_IMAGE),
                    asset_kind=ASSET_KIND_IMAGE,
                )
                run.registration_helpers.extend(self._registration_only_uploads)
            run.scratch_names.extend(name for _, name in self._pending_asset_uploads)
            if outcome.get("submitted_draft"):
                self._submitted_draft_generation_id = "generation-id"
            self.parameter_output_values["generation_status"] = outcome.get("status", "")
            self.parameter_output_values["draft_task_id_output"] = outcome.get("draft_task_id", "")
            self._draft_result_lacked_task_id = bool(outcome.get("result_lacked_task_id"))
            if outcome.get("cancelled_by_user"):
                # The base class's own cancel request, against a faked proxy, then the unwind.
                await self._cancel_generation_best_effort("generation-id", {})
                raise asyncio.CancelledError

        async def adelete_uploaded_artifact(helper: PublicArtifactUrlParameter) -> None:
            run.deleted.append(helper)

        monkeypatch.setattr(GriptapeProxyNode, "_process_generation", process_generation)
        monkeypatch.setattr(PublicArtifactUrlParameter, "adelete_uploaded_artifact", adelete_uploaded_artifact)


@pytest.mark.asyncio
async def test_completed_draft_keeps_its_reference_uploads(
    upload_env, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # The Final carries only the Draft's task ID and the provider can fetch the Draft's reference
    # URLs again, so deleting them made the Final fail with InvalidParameter (#1148).
    run = _UploadRun(monkeypatch, tmp_path, submitted_draft=True, status="COMPLETED", draft_task_id="cgt-draft")

    await run.node._process_generation()

    assert len(upload_env.uploaded_keys) == 1
    assert run.deleted == []
    # The scratch parameter still goes, so parameters don't pile up on the node across runs.
    assert run.scratch_names
    assert all(run.node.get_parameter_by_name(name) is None for name in run.scratch_names)
    assert all(name not in run.node.parameter_values for name in run.scratch_names)


@pytest.mark.asyncio
async def test_timed_out_draft_keeps_its_reference_uploads(
    upload_env, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # Polling gave up while the provider was still rendering. Refresh can still recover the
    # Draft's task ID, so its Final needs the references as much as a completed Draft's does.
    run = _UploadRun(monkeypatch, tmp_path, submitted_draft=True, status="TIMED_OUT")

    await run.node._process_generation()

    assert len(upload_env.uploaded_keys) == 1
    assert run.deleted == []


@pytest.mark.asyncio
async def test_completed_draft_whose_video_was_not_saved_keeps_its_reference_uploads(
    upload_env, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # Saving the video failed, so the run ends COMPLETED with no task ID shown. Refresh can still
    # retrieve the result and fill the task ID in, so its Final needs the references.
    run = _UploadRun(monkeypatch, tmp_path, submitted_draft=True, status="COMPLETED")

    await run.node._process_generation()

    assert len(upload_env.uploaded_keys) == 1
    assert run.deleted == []


@pytest.mark.parametrize(
    ("result_json", "saved", "lacked_task_id"),
    [
        pytest.param({"draft": True}, True, True, id="saved-without-task-id"),
        pytest.param({"draft": True, "id": "cgt-draft"}, True, False, id="saved-with-task-id"),
        pytest.param({"draft": True}, False, False, id="not-saved"),
    ],
)
@pytest.mark.asyncio
async def test_parse_result_records_a_draft_result_without_a_task_id(
    monkeypatch: pytest.MonkeyPatch, result_json: dict[str, object], *, saved: bool, lacked_task_id: bool
) -> None:
    # Only a saved result that names no provider task ID marks the Draft unusable; a result that
    # was never saved says nothing about its task ID.
    node = Seedance25VideoGeneration(name="Seedance25")

    async def save_generated_media(self, *_args: object, **_kwargs: object) -> bool:
        return saved

    monkeypatch.setattr(Seedance25VideoGeneration, "_save_generated_media", save_generated_media)

    await node._parse_result(result_json, "generation-id")

    assert node._draft_result_lacked_task_id is lacked_task_id


class _CancelResponse:
    """The proxy's answer to POST generations/<id>/cancel."""

    def __init__(self, status_code: int, body: object) -> None:
        self.status_code = status_code
        self._body = body

    @property
    def is_success(self) -> bool:
        return 200 <= self.status_code < 300  # noqa: PLR2004

    def json(self) -> object:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


@pytest.mark.parametrize(
    ("status_code", "body", "keeps_uploads"),
    [
        # Cancelled while queued: the proxy reports CANCELLED, nothing ran, so no Final is possible.
        pytest.param(200, {"status": "CANCELLED"}, False, id="cancelled-before-it-ran"),
        # Too late to cancel: the Draft runs to completion and Refresh can still pick it up.
        pytest.param(400, {"status": "RUNNING"}, True, id="already-started"),
        # An unreadable answer leaves the last polled status, so the uploads are kept.
        pytest.param(200, ValueError("not JSON"), True, id="unreadable-response"),
    ],
)
@pytest.mark.asyncio
async def test_user_cancelled_draft_keeps_uploads_only_if_it_may_still_run(
    upload_env, monkeypatch: pytest.MonkeyPatch, tmp_path, status_code: int, body: object, *, keeps_uploads: bool
) -> None:
    # The cancel path records the proxy's reported status on generation_status, which is what
    # decides whether the Draft's uploads go. Exercised through the real cancel request.
    class FakeAsyncClient:
        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *_exc_info: object) -> None:
            return None

        async def post(self, *_args: object, **_kwargs: object) -> _CancelResponse:
            return _CancelResponse(status_code, body)

    monkeypatch.setattr("griptape_nodes_library.proxy.griptape_proxy_node.httpx.AsyncClient", FakeAsyncClient)
    run = _UploadRun(monkeypatch, tmp_path, submitted_draft=True, status="RUNNING", cancelled_by_user=True)

    with pytest.raises(asyncio.CancelledError):
        await run.node._process_generation()

    assert len(upload_env.uploaded_keys) == 1
    assert len(run.deleted) == (0 if keeps_uploads else 1)
    assert all(run.node.get_parameter_by_name(name) is None for name in run.scratch_names)


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param({"submitted_draft": True, "status": "FAILED"}, id="failed-draft"),
        pytest.param({"submitted_draft": True, "status": "CANCELLED"}, id="cancelled-draft"),
        pytest.param(
            {"submitted_draft": True, "status": "COMPLETED", "result_lacked_task_id": True},
            id="draft-result-without-task-id",
        ),
        pytest.param({"status": "COMPLETED"}, id="normal-run"),
    ],
)
@pytest.mark.asyncio
async def test_run_with_no_usable_draft_deletes_its_reference_uploads(
    upload_env, monkeypatch: pytest.MonkeyPatch, tmp_path, outcome: dict[str, object]
) -> None:
    run = _UploadRun(monkeypatch, tmp_path, **outcome)

    await run.node._process_generation()

    assert len(upload_env.uploaded_keys) == 1
    assert len(run.deleted) == 1
    assert all(run.node.get_parameter_by_name(name) is None for name in run.scratch_names)


@pytest.mark.asyncio
async def test_draft_deletes_uploads_made_only_for_private_asset_registration(
    upload_env, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # The payload sends the asset:// ID, so no Final reads the upload that fed the registration.
    run = _UploadRun(
        monkeypatch,
        tmp_path,
        submitted_draft=True,
        status="COMPLETED",
        draft_task_id="cgt-draft",
        register_private_asset=True,
    )
    monkeypatch.setattr(Seedance25VideoGeneration, "_validate_api_key", lambda self: "test-key")
    monkeypatch.setattr(seedance_common, "require_proxy_credential", lambda _name, *, attempted: "test-key")

    await run.node._process_generation()

    assert len(upload_env.uploaded_keys) == 2
    assert len(run.registration_helpers) == 1
    assert len(run.deleted) == 1
    assert run.deleted[0] is run.registration_helpers[0]
    assert run.node._registration_only_uploads == []


@pytest.mark.asyncio
async def test_a_private_asset_is_labeled_by_its_prompt_number_after_a_skipped_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An empty entry adds nothing to the payload, so the asset after it is @Image 1, not list item 2.
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("task", SeedanceTask.REFERENCE_TO_VIDEO)
    node.set_parameter_value("prompt", "Animate @Image 1")
    _set_parameter_list_values(
        node,
        "reference_images",
        [
            None,
            create_provider_asset_reference(value="https://public.example/portrait.png", asset_kind=ASSET_KIND_IMAGE),
        ],
    )
    labels: list[str] = []

    async def fake_create_provider_asset(self, ref, public_url: str, asset_kind: str, headers: dict[str, str]) -> str:  # noqa: ANN001, ARG001
        return "provider-asset-id"

    async def fake_poll_provider_asset(
        self,  # noqa: ANN001
        provider_asset_id: str,  # noqa: ARG001
        headers: dict[str, str],  # noqa: ARG001
        *,
        label: str,
    ) -> seedance_common.ActiveProviderAsset:
        labels.append(label)
        return seedance_common.ActiveProviderAsset(asset_id="generated-asset-id", group_id=None)

    monkeypatch.setattr(Seedance25VideoGeneration, "_create_provider_asset", fake_create_provider_asset)
    monkeypatch.setattr(Seedance25VideoGeneration, "_poll_provider_asset", fake_poll_provider_asset)
    monkeypatch.setattr(seedance_common, "require_proxy_credential", lambda _name, *, attempted: "test-key")

    payload = await node._build_payload()

    assert labels == ["reference image 1"]
    assert payload["content"][1]["image_url"] == {"url": "asset://generated-asset-id"}


# --- Seedance 2.6 ------------------------------------------------------------------------------

SEEDANCE_2_6 = SEEDANCE_MODEL_CAPABILITIES[SEEDANCE_2_6_MODEL_ID]


def test_2_6_offers_720p_1080p_and_4k_but_not_480p() -> None:
    node = _2_6_node()
    assert _option_choices(node, "resolution") == list(SEEDANCE_2_6_RESOLUTION_CHOICES)


def test_switching_to_2_6_falls_back_to_720p_from_480p(caplog: pytest.LogCaptureFixture) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("resolution", "480p")

    with caplog.at_level(logging.WARNING, logger="griptape_nodes"):
        node.set_parameter_value("model_id", SEEDANCE_2_6_MODEL_ID)

    assert node.get_parameter_value("resolution") == "720p"
    assert "resolution was reset to '720p'" in caplog.text


def test_switching_to_2_6_keeps_a_supported_resolution() -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("resolution", "4k")
    node.set_parameter_value("model_id", SEEDANCE_2_6_MODEL_ID)
    assert node.get_parameter_value("resolution") == "4k"


def test_switching_back_from_2_6_restores_480p_and_draft() -> None:
    node = _2_6_node()
    node.set_parameter_value("model_id", SEEDANCE_2_5_MODEL_ID)
    assert _option_choices(node, "resolution") == RESOLUTION_CHOICES
    assert _option_choices(node, "mode") == [mode.value for mode in GenerationMode]


def test_2_6_validation_rejects_480p_written_past_the_dropdown() -> None:
    node = _2_6_node()
    params = node._get_parameters()
    params["resolution"] = "480p"

    with pytest.raises(ValueError, match="Seedance 2.6 supports resolution 720p, 1080p, 4k"):
        node._validate_parameters(params)


def test_2_6_offers_only_normal_mode() -> None:
    node = _2_6_node()
    assert _option_choices(node, "mode") == [GenerationMode.NORMAL]
    assert _parameter_by_name(node, "draft_task_id").ui_options.get("hide") is True


@pytest.mark.parametrize("mode", [GenerationMode.DRAFT, GenerationMode.FINAL])
def test_switching_to_2_6_resets_draft_and_final_to_normal(mode: GenerationMode) -> None:
    node = Seedance25VideoGeneration(name="Seedance25")
    node.set_parameter_value("mode", mode)
    node.set_parameter_value("model_id", SEEDANCE_2_6_MODEL_ID)
    assert node.get_parameter_value("mode") == GenerationMode.NORMAL


@pytest.mark.parametrize("mode", [GenerationMode.DRAFT, GenerationMode.FINAL])
def test_2_6_validation_rejects_draft_and_final_written_past_the_dropdown(mode: GenerationMode) -> None:
    node = _2_6_node()
    params = node._get_parameters()
    params["mode"] = mode

    with pytest.raises(ValueError, match=f"Seedance 2.6 does not support {mode} mode"):
        node._validate_parameters(params)


def test_2_6_reference_caps_match_seedance_2_5() -> None:
    # Seedance 2.6's reference limits are the same as Seedance 2.5's, unlike Flash's lower caps.
    assert (SEEDANCE_2_6.max_reference_images, SEEDANCE_2_6.max_reference_videos, SEEDANCE_2_6.max_reference_audio) == (
        MAX_REFERENCE_IMAGES,
        MAX_REFERENCE_VIDEOS,
        MAX_REFERENCE_AUDIO,
    )
    assert SEEDANCE_2_6.max_total_references == MAX_TOTAL_REFERENCE_ASSETS


@pytest.mark.asyncio
async def test_2_6_payload_names_the_2_6_model() -> None:
    node = _2_6_node()
    node.set_parameter_value("prompt", "A fox")
    node.set_parameter_value("resolution", "1080p")
    payload = await node._build_payload()
    assert payload["model"] == SEEDANCE_2_6_MODEL_ID
    assert payload["resolution"] == "1080p"
    assert "draft" not in payload
