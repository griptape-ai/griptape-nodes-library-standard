from __future__ import annotations

from unittest import mock

import pytest
from griptape.artifacts import AudioArtifact, ImageArtifact, ImageUrlArtifact
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import ParameterList
from griptape_nodes.traits.options import Options

from griptape_nodes_library.media.public_urls import PublicListItemUrl
from griptape_nodes_library.proxy import ArtifactKind
from griptape_nodes_library.video import happywan_video_generation
from griptape_nodes_library.video.happywan_video_generation import (
    ALL_DURATION_CHOICES,
    HAPPYWAN_MODEL_ID,
    HAPPYWAN_PRIME_MODEL_ID,
    MAX_DURATION,
    MAX_REFERENCE_AUDIO,
    MAX_REFERENCE_IMAGES,
    MAX_REFERENCE_VIDEOS,
    MIN_DURATION,
    PROMPT_MAX_LENGTH,
    RATIO_CHOICES_4K_ONLY,
    SMART_DURATION,
    HappyWanVideoGeneration,
    ReferenceTaskType,
)

pytestmark = pytest.mark.usefixtures("open_workflow")


def _parameter_by_name(node: HappyWanVideoGeneration, name: str):
    return next(parameter for parameter in node.parameters if parameter.name == name)


def _option_choices(node: HappyWanVideoGeneration, name: str) -> list:
    return _parameter_by_name(node, name).find_elements_by_type(Options)[0].choices


def _is_hidden(node: HappyWanVideoGeneration, name: str) -> bool:
    return _parameter_by_name(node, name).hide


def _parameter_list_by_name(node: HappyWanVideoGeneration, name: str) -> ParameterList:
    return next(
        parameter for parameter in node.parameters if isinstance(parameter, ParameterList) and parameter.name == name
    )


def _set_parameter_list_values(node: HappyWanVideoGeneration, name: str, values: list[object]) -> None:
    parameter_list = _parameter_list_by_name(node, name)
    parameter_list.clear_list()
    for value in values:
        child = parameter_list.add_child_parameter()
        node.set_parameter_value(child.name, value)


def _editing_node(name: str = "HappyWan") -> HappyWanVideoGeneration:
    node = HappyWanVideoGeneration(name=name)
    node.set_parameter_value("prompt", "edit the video")
    node.set_parameter_value("task_type", ReferenceTaskType.EDIT)
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact("https://public.example/reference.mp4")])
    return node


def _prime_node(name: str = "HappyWanPrime") -> HappyWanVideoGeneration:
    node = HappyWanVideoGeneration(name=name)
    node.set_parameter_value("model", HAPPYWAN_PRIME_MODEL_ID)
    return node


def _mock_prepare_media(monkeypatch: pytest.MonkeyPatch, url_by_kind: dict[str, str] | None = None) -> mock.AsyncMock:
    default_urls = {
        "image": "data:image/png;base64,aGk=",
    }
    urls = {**default_urls, **(url_by_kind or {})}

    async def fake(value, *, kind, node_name=None, fallback_mime=None):  # noqa: ARG001
        return urls[kind] if value else None

    mocked = mock.AsyncMock(side_effect=fake)
    monkeypatch.setattr(happywan_video_generation, "prepare_media_data_uri", mocked)
    return mocked


# --- Model and resolution -------------------------------------------------------------------


def test_model_defaults_to_happywan() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    assert node._get_api_model_id() == HAPPYWAN_MODEL_ID
    assert node._get_catalog_model_id() == HAPPYWAN_MODEL_ID


def test_model_dropdown_offers_happywan_and_prime() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    assert node._model_access is not None
    assert node._model_access.model_choices == [HAPPYWAN_MODEL_ID, HAPPYWAN_PRIME_MODEL_ID]


def test_base_model_does_not_offer_4k() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    assert "4K" not in _option_choices(node, "resolution")


def test_prime_model_offers_4k() -> None:
    node = _prime_node()
    assert "4K" in _option_choices(node, "resolution")


def test_switching_away_from_prime_drops_4k_selection() -> None:
    node = _prime_node()
    node.set_parameter_value("resolution", "4K")
    node.set_parameter_value("model", HAPPYWAN_MODEL_ID)
    assert node.get_parameter_value("resolution") != "4K"


# --- Dynamic range (4K only) -----------------------------------------------------------------


def test_dynamic_range_hidden_by_default() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    assert _is_hidden(node, "dynamic_range") is True


def test_dynamic_range_shown_at_4k() -> None:
    node = _prime_node()
    node.set_parameter_value("resolution", "4K")
    assert _is_hidden(node, "dynamic_range") is False


@pytest.mark.asyncio
async def test_hdr_rejected_without_4k() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    node.set_parameter_value("dynamic_range", "hdr")
    with pytest.raises(ValueError, match="hdr"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_hdr_accepted_at_4k(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = _prime_node()
    node.set_parameter_value("prompt", "a cat")
    node.set_parameter_value("resolution", "4K")
    node.set_parameter_value("dynamic_range", "hdr")
    payload = await node._build_payload()
    assert payload["parameters"]["dynamic_range"] == "hdr"


# --- Output format locked to mp4 at 4K -------------------------------------------------------


def test_output_format_locked_to_mp4_at_4k() -> None:
    node = _prime_node()
    node.set_parameter_value("output_format", "mov")
    node.set_parameter_value("resolution", "4K")
    assert node.get_parameter_value("output_format") == "mp4"
    assert _option_choices(node, "output_format") == ["mp4"]


def test_output_format_choices_restored_off_4k() -> None:
    node = _prime_node()
    node.set_parameter_value("resolution", "4K")
    node.set_parameter_value("resolution", "1080P")
    assert _option_choices(node, "output_format") == ["mp4", "mov"]


# --- Ratio / duration per task type -----------------------------------------------------------


def test_ratio_locked_to_adaptive_for_edit_and_extend() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("ratio", "16:9")
    node.set_parameter_value("task_type", ReferenceTaskType.EDIT)
    assert node.get_parameter_value("ratio") == "adaptive"
    assert _option_choices(node, "ratio") == ["adaptive"]


def test_ratio_offers_uhd_and_dci_only_at_4k() -> None:
    node = _prime_node()
    assert RATIO_CHOICES_4K_ONLY[0] not in _option_choices(node, "ratio")
    node.set_parameter_value("resolution", "4K")
    assert set(RATIO_CHOICES_4K_ONLY).issubset(_option_choices(node, "ratio"))


def test_duration_locked_to_smart_for_edit() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("duration", 10)
    node.set_parameter_value("task_type", ReferenceTaskType.EDIT)
    assert node.get_parameter_value("duration") == SMART_DURATION
    assert _option_choices(node, "duration") == [SMART_DURATION]


def test_duration_choices_restored_off_edit() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("task_type", ReferenceTaskType.EDIT)
    node.set_parameter_value("task_type", ReferenceTaskType.AUTO)
    assert _option_choices(node, "duration") == list(ALL_DURATION_CHOICES)


# --- Last frame output visibility --------------------------------------------------------------


def test_last_frame_output_hidden_by_default() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    assert _is_hidden(node, "last_frame_url") is True
    assert _is_hidden(node, "last_frame_file") is True


def test_last_frame_output_shown_when_requested() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("return_last_frame", True)
    assert _is_hidden(node, "last_frame_url") is False
    assert _is_hidden(node, "last_frame_file") is False


# --- Prompt / media presence validation ---------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_too_long_is_rejected() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "x" * (PROMPT_MAX_LENGTH + 1))
    with pytest.raises(ValueError, match="character limit"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_no_prompt_and_no_media_is_rejected() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    with pytest.raises(ValueError, match="Prompt"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_prompt_only_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    payload = await node._build_payload()
    assert payload["input"] == {"prompt": "a cat"}


# --- Task type / media requirement validation ---------------------------------------------------


@pytest.mark.asyncio
async def test_auto_accepts_reference_media(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    _set_parameter_list_values(node, "reference_images", [ImageUrlArtifact("https://example.com/a.png")])
    payload = await node._build_payload()
    assert payload["parameters"]["reference_task_type"] == ReferenceTaskType.AUTO
    assert payload["input"]["media"] == [{"type": "reference_image", "url": "https://example.com/a.png"}]


@pytest.mark.asyncio
async def test_frames_and_references_are_exclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    node.set_parameter_value("first_frame", ImageUrlArtifact("https://example.com/a.png"))
    _set_parameter_list_values(node, "reference_images", [ImageUrlArtifact("https://example.com/b.png")])
    with pytest.raises(ValueError, match="can't be combined"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_unloadable_media_raises_instead_of_being_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake(value, *, kind, node_name=None, fallback_mime=None):  # noqa: ARG001
        return None

    monkeypatch.setattr(happywan_video_generation, "prepare_media_data_uri", mock.AsyncMock(side_effect=fake))
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    node.set_parameter_value("first_frame", ImageUrlArtifact("https://example.com/missing.png"))
    with pytest.raises(ValueError, match="'First Frame' could not be loaded"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_reference_task_requires_a_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    node.set_parameter_value("task_type", ReferenceTaskType.REFERENCE)
    with pytest.raises(ValueError, match="requires at least one reference"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_reference_task_rejects_frame_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    node.set_parameter_value("first_frame", ImageUrlArtifact("https://example.com/a.png"))
    node.set_parameter_value("task_type", ReferenceTaskType.REFERENCE)
    with pytest.raises(ValueError, match="only used when 'Task Type' is auto"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_edit_requires_a_reference_video(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "edit it")
    node.set_parameter_value("task_type", ReferenceTaskType.EDIT)
    _set_parameter_list_values(node, "reference_images", [ImageUrlArtifact("https://example.com/a.png")])
    with pytest.raises(ValueError, match="requires at least one reference video"):
        await node._build_payload()


@pytest.mark.parametrize("prompt", ["", "a cat"])
@pytest.mark.parametrize("task_type", [ReferenceTaskType.EDIT, ReferenceTaskType.EXTEND])
def test_edit_and_extend_without_media_ask_for_a_video(task_type: ReferenceTaskType, prompt: str) -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", prompt)
    node.set_parameter_value("task_type", task_type)
    with pytest.raises(ValueError, match="requires at least one reference video"):
        node._validate_parameters(node._get_parameters())


@pytest.mark.asyncio
async def test_extend_requires_a_reference_video(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "extend it")
    node.set_parameter_value("task_type", ReferenceTaskType.EXTEND)
    _set_parameter_list_values(node, "reference_images", [ImageUrlArtifact("https://example.com/a.png")])
    with pytest.raises(ValueError, match="requires at least one reference video"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_edit_takes_only_reference_videos(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "edit it")
    node.set_parameter_value("task_type", ReferenceTaskType.EDIT)
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact("https://example.com/a.mp4")])
    _set_parameter_list_values(node, "reference_images", [ImageUrlArtifact("https://example.com/b.png")])
    with pytest.raises(ValueError, match="only takes reference videos"):
        await node._build_payload()


# --- Reference count caps -------------------------------------------------------------------


def test_reference_images_over_cap_is_rejected() -> None:
    """The ParameterList itself enforces max_items through the UI/connection path, so this
    validates directly against a params dict -- the same defense-in-depth the ratio/duration
    connection-value tests exercise below."""
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    params = node._get_parameters()
    params["task_type"] = ReferenceTaskType.REFERENCE
    params["reference_images"] = [
        ImageUrlArtifact(f"https://example.com/{i}.png") for i in range(MAX_REFERENCE_IMAGES + 1)
    ]
    with pytest.raises(ValueError, match="reference images"):
        node._validate_parameters(params)


def test_reference_videos_over_cap_is_rejected() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    params = node._get_parameters()
    params["task_type"] = ReferenceTaskType.REFERENCE
    params["reference_videos"] = [
        VideoUrlArtifact(f"https://example.com/{i}.mp4") for i in range(MAX_REFERENCE_VIDEOS + 1)
    ]
    with pytest.raises(ValueError, match="reference videos"):
        node._validate_parameters(params)


def test_reference_audio_over_cap_is_rejected() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    params = node._get_parameters()
    params["task_type"] = ReferenceTaskType.REFERENCE
    params["reference_audio"] = [
        AudioUrlArtifact(f"https://example.com/{i}.mp3") for i in range(MAX_REFERENCE_AUDIO + 1)
    ]
    with pytest.raises(ValueError, match="reference audio"):
        node._validate_parameters(params)


# --- Ratio / duration value validation (can arrive over a connection) --------------------------


def test_ratio_outside_choices_is_rejected() -> None:
    """UHD/DCI are only valid once resolution is 4K; a value arriving over a connection must still be checked."""
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    params = node._get_parameters()
    params["ratio"] = "UHD"
    with pytest.raises(ValueError, match="Ratio"):
        node._validate_parameters(params)


@pytest.mark.parametrize("frame", ["first_frame", "last_frame"])
@pytest.mark.parametrize("ratio", RATIO_CHOICES_4K_ONLY)
def test_uhd_and_dci_are_rejected_with_a_frame(ratio: str, frame: str) -> None:
    node = _prime_node()
    node.set_parameter_value("prompt", "a cat")
    node.set_parameter_value("resolution", "4K")
    node.set_parameter_value("ratio", ratio)
    node._validate_parameters(node._get_parameters())

    node.set_parameter_value(frame, ImageUrlArtifact("https://example.com/a.png"))
    with pytest.raises(ValueError, match="image to video"):
        node._validate_parameters(node._get_parameters())


@pytest.mark.asyncio
async def test_duration_outside_range_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    params = node._get_parameters()
    params["duration"] = MAX_DURATION + 1
    with pytest.raises(ValueError, match="Duration"):
        node._validate_parameters(params)


def test_duration_choices_bounds() -> None:
    assert ALL_DURATION_CHOICES[0] == SMART_DURATION
    assert ALL_DURATION_CHOICES[1] == MIN_DURATION
    assert ALL_DURATION_CHOICES[-1] == MAX_DURATION


# --- Payload builder: each media type ------------------------------------------------------------


@pytest.mark.asyncio
async def test_payload_includes_first_and_last_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch, {"image": "data:image/png;base64,Zmlyc3Q="})
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    node.set_parameter_value("first_frame", ImageUrlArtifact("https://example.com/first.png"))
    node.set_parameter_value("last_frame", ImageUrlArtifact("https://example.com/last.png"))

    payload = await node._build_payload()

    assert payload["input"]["media"] == [
        {"type": "first_frame", "url": "data:image/png;base64,Zmlyc3Q="},
        {"type": "last_frame", "url": "data:image/png;base64,Zmlyc3Q="},
    ]


@pytest.mark.asyncio
async def test_payload_includes_reference_media_in_order() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "reference them")
    node.set_parameter_value("task_type", ReferenceTaskType.REFERENCE)
    _set_parameter_list_values(node, "reference_images", [ImageUrlArtifact("https://example.com/a.png")])
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact("https://example.com/a.mp4")])
    _set_parameter_list_values(node, "reference_audio", [AudioUrlArtifact("https://example.com/a.mp3")])

    payload = await node._build_payload()

    assert payload["input"]["media"] == [
        {"type": "reference_image", "url": "https://example.com/a.png"},
        {"type": "reference_video", "url": "https://example.com/a.mp4"},
        {"type": "reference_audio", "url": "https://example.com/a.mp3"},
    ]
    assert payload["parameters"]["reference_task_type"] == ReferenceTaskType.REFERENCE


@pytest.mark.asyncio
async def test_edit_payload_locks_ratio_and_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = _editing_node()

    payload = await node._build_payload()

    assert payload["parameters"]["reference_task_type"] == ReferenceTaskType.EDIT
    assert payload["parameters"]["ratio"] == "adaptive"
    assert payload["parameters"]["duration"] == SMART_DURATION
    assert payload["input"]["media"] == [{"type": "reference_video", "url": "https://public.example/reference.mp4"}]


@pytest.mark.parametrize("run_fails", [False, True])
@pytest.mark.asyncio
async def test_reference_media_is_uploaded_and_deleted_after_the_run(
    monkeypatch: pytest.MonkeyPatch, *, run_fails: bool
) -> None:
    async def fake_upload(self: PublicListItemUrl) -> str:
        return f"https://storage.example/{self._get_url_to_publish()}"

    delete = mock.AsyncMock()
    monkeypatch.setattr(PublicListItemUrl, "aget_public_url_for_parameter", fake_upload)
    monkeypatch.setattr(PublicListItemUrl, "adelete_uploaded_artifact", delete)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "reference them")
    node.set_parameter_value("task_type", ReferenceTaskType.REFERENCE)
    _set_parameter_list_values(node, "reference_images", [ImageUrlArtifact("a.png")])
    _set_parameter_list_values(node, "reference_videos", [VideoUrlArtifact("a.mp4"), VideoUrlArtifact("b.mp4")])
    _set_parameter_list_values(node, "reference_audio", [AudioUrlArtifact("a.mp3")])
    payloads = []

    async def build_then_run() -> None:
        payloads.append(await node._build_payload())
        if run_fails:
            msg = "generation failed"
            raise RuntimeError(msg)

    monkeypatch.setattr(node, "_process_generation", build_then_run)

    if run_fails:
        with pytest.raises(RuntimeError, match="generation failed"):
            await node.aprocess()
    else:
        await node.aprocess()

    assert payloads[0]["input"]["media"] == [
        {"type": "reference_image", "url": "https://storage.example/a.png"},
        {"type": "reference_video", "url": "https://storage.example/a.mp4"},
        {"type": "reference_video", "url": "https://storage.example/b.mp4"},
        {"type": "reference_audio", "url": "https://storage.example/a.mp3"},
    ]
    assert delete.await_count == 4


@pytest.mark.asyncio
async def test_raw_image_and_audio_artifacts_are_uploaded(monkeypatch: pytest.MonkeyPatch) -> None:
    published: list[str] = []

    async def fake_upload(self: PublicListItemUrl) -> str:
        published.append(self._get_url_to_publish())
        return "https://storage.example/upload"

    monkeypatch.setattr(PublicListItemUrl, "aget_public_url_for_parameter", fake_upload)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "reference them")
    _set_parameter_list_values(
        node, "reference_images", [ImageArtifact(value=b"image", format="png", width=1, height=1)]
    )
    _set_parameter_list_values(node, "reference_audio", [AudioArtifact(value=b"audio", format="wav")])

    await node._build_payload()

    assert published == ["data:image/png;base64,aW1hZ2U=", "data:audio/wav;base64,YXVkaW8="]


@pytest.mark.asyncio
async def test_payload_omits_dynamic_range_below_4k(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_prepare_media(monkeypatch)
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("prompt", "a cat")
    payload = await node._build_payload()
    assert "dynamic_range" not in payload["parameters"]


# --- Result parsing -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_failed_status_sets_safe_defaults_and_fails() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    await node._parse_result({"task_status": "FAILED", "error": {"message": "boom"}}, "gen1")
    assert node.parameter_output_values["video"] is None
    assert node.get_parameter_value("was_successful") is False
    assert "boom" in node.get_parameter_value("result_details")


@pytest.mark.asyncio
async def test_successful_result_saves_video_via_hosted_artifact() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    calls: list[tuple[str, str | None]] = []

    async def fake_save(generation_id, output_param, factory, *, kind=None, media_kind="video", output_file=None, **kw):  # noqa: ARG001
        calls.append((output_param, kind))
        node.parameter_output_values[output_param] = factory("https://hosted.example/video.mp4", "video.mp4")
        node._set_status_results(was_successful=True, result_details="ok")
        return True

    with mock.patch.object(node, "_save_generated_media", side_effect=fake_save):
        await node._parse_result({"task_status": "SUCCEEDED"}, "gen1")

    assert calls == [("video", ArtifactKind.VIDEO)]
    assert node.get_parameter_value("was_successful") is True


def _node_with_saved_video(monkeypatch: pytest.MonkeyPatch) -> HappyWanVideoGeneration:
    """A node that asked for the last frame and whose video saves as video.mp4."""
    node = HappyWanVideoGeneration(name="HappyWan")
    node.set_parameter_value("return_last_frame", True)

    async def fake_save(generation_id, output_param, factory, **kwargs) -> bool:  # noqa: ARG001
        node.parameter_output_values[output_param] = factory("https://hosted.example/video.mp4", "video.mp4")
        node._set_status_results(was_successful=True, result_details="video ok")
        return True

    monkeypatch.setattr(node, "_save_generated_media", fake_save)
    return node


@pytest.mark.asyncio
async def test_last_frame_is_saved_from_the_hosted_image_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node_with_saved_video(monkeypatch)
    hosted = mock.AsyncMock()
    saved = mock.Mock(location="{outputs}/last_frame.jpg")
    saved.name = "last_frame.jpg"
    save = mock.AsyncMock(return_value=saved)
    monkeypatch.setattr(node, "_hosted_artifact", hosted)
    monkeypatch.setattr(node, "_save_artifact_to_project", save)

    await node._parse_result({"task_status": "SUCCEEDED"}, "gen1")

    hosted.assert_awaited_once_with("gen1", kind=ArtifactKind.IMAGE)
    save.assert_awaited_once_with(hosted.return_value, "gen1", output_file=node._last_frame_file)
    assert node.parameter_output_values["last_frame_url"].value == "{outputs}/last_frame.jpg"
    assert node.get_parameter_value("was_successful") is True
    assert "saved as video.mp4" in node.get_parameter_value("result_details")
    assert "Last frame saved as last_frame.jpg" in node.get_parameter_value("result_details")


@pytest.mark.asyncio
async def test_an_unretrievable_last_frame_keeps_the_run_successful(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node_with_saved_video(monkeypatch)
    monkeypatch.setattr(node, "_hosted_artifact", mock.AsyncMock(side_effect=RuntimeError("no image artifact")))

    await node._parse_result({"task_status": "SUCCEEDED"}, "gen1")

    assert node._execution_succeeded is True
    assert node.get_parameter_value("was_successful") is True
    assert node.parameter_output_values["video"].name == "video.mp4"
    assert node.parameter_output_values["last_frame_url"] is None
    assert "saved as video.mp4" in node.get_parameter_value("result_details")
    assert "last frame could not be retrieved: no image artifact" in node.get_parameter_value("result_details")


def test_extract_status_reads_task_status() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    assert node._extract_status({"task_status": "RUNNING"}) == "RUNNING"
    assert node._extract_status({}) is None
    assert node._extract_status(None) is None


def test_extract_error_message_prefers_error_dict_message() -> None:
    node = HappyWanVideoGeneration(name="HappyWan")
    assert node._extract_error_message({"error": {"message": "nope"}}) == "nope"
    assert node._extract_error_message({"error": "plain"}) == "plain"
    assert node._extract_error_message({}) == ""
