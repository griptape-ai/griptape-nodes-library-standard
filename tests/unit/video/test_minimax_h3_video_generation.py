from __future__ import annotations

from typing import TYPE_CHECKING
from unittest import mock

import pytest
from griptape.artifacts import AudioArtifact, ImageArtifact, ImageUrlArtifact
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape.artifacts.error_artifact import ErrorArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import ParameterList
from griptape_nodes.traits.options import Options

from griptape_nodes_library.media.public_urls import PublicListItemUrl
from griptape_nodes_library.proxy import ArtifactKind
from griptape_nodes_library.video import minimax_h3_video_generation
from griptape_nodes_library.video.minimax_h3_video_generation import (
    H3_HIGHSPEED_MODEL_ID,
    H3_LITE_MODEL_ID,
    H3_MODEL_ID,
    PROMPT_MAX_LENGTH,
    GenerationMode,
    MinimaxH3VideoGeneration,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("open_workflow")

IMAGE = ImageUrlArtifact("https://example.com/a.png")
VIDEO = VideoUrlArtifact("https://example.com/a.mp4")
AUDIO = AudioUrlArtifact("https://example.com/a.mp3")


@pytest.fixture(autouse=True)
def cloud(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    """Fake Griptape Cloud storage beneath the engine's real upload helper.

    Patches the sync accessor: the unit conftest routes async uploads through the sync methods.
    """
    driver = mock.Mock()
    driver.upload_file.side_effect = lambda path, file_content: f"https://uploads.example/{path.name}"  # noqa: ARG005
    monkeypatch.setattr(PublicListItemUrl, "_get_storage_driver", lambda self: driver)  # noqa: ARG005
    return driver


def _node(**values: object) -> MinimaxH3VideoGeneration:
    node = MinimaxH3VideoGeneration(name="H3")
    for name, value in {"prompt": "a paper boat", **values}.items():
        node.set_parameter_value(name, value)
    return node


def _references_node(*, images: int = 0, videos: int = 0, audio: int = 0, **values: object) -> MinimaxH3VideoGeneration:
    node = _node(mode=GenerationMode.REFERENCES, **values)
    for name, artifact, count in (
        ("reference_images", IMAGE, images),
        ("reference_videos", VIDEO, videos),
        ("reference_audio", AUDIO, audio),
    ):
        parameter_list = node.get_parameter_by_name(name)
        assert isinstance(parameter_list, ParameterList)
        for _ in range(count):
            node.set_parameter_value(parameter_list.add_child_parameter().name, artifact)
    return node


def _choices(node: MinimaxH3VideoGeneration, name: str) -> list:
    parameter = node.get_parameter_by_name(name)
    assert parameter is not None
    return parameter.find_elements_by_type(Options)[0].choices


def _is_hidden(node: MinimaxH3VideoGeneration, name: str) -> bool:
    parameter = node.get_parameter_by_name(name)
    assert parameter is not None
    return parameter.hide


# --- Dropdowns and visibility ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "resolutions"),
    [
        (H3_MODEL_ID, ["768P", "2K"]),
        (H3_HIGHSPEED_MODEL_ID, ["480P", "768P"]),
        (H3_LITE_MODEL_ID, ["480P", "768P"]),
    ],
)
def test_each_model_offers_its_own_resolutions(model: str, resolutions: list[str]) -> None:
    assert _choices(_node(model=model), "resolution") == resolutions


def test_switching_model_resets_a_resolution_it_does_not_offer() -> None:
    node = _node(resolution="2K")
    node.set_parameter_value("model", H3_LITE_MODEL_ID)
    assert node.get_parameter_value("resolution") == "768P"


def test_adaptive_ratio_is_only_offered_for_references_and_not_on_lite() -> None:
    node = _node()
    assert "adaptive" not in _choices(node, "ratio")
    node.set_parameter_value("mode", GenerationMode.REFERENCES)
    assert "adaptive" in _choices(node, "ratio")
    node.set_parameter_value("ratio", "adaptive")
    node.set_parameter_value("model", H3_LITE_MODEL_ID)
    assert "adaptive" not in _choices(node, "ratio")
    assert node.get_parameter_value("ratio") == "16:9"


def test_only_the_modes_own_inputs_are_shown() -> None:
    node = _node()
    names = ("first_frame", "last_frame", "reference_images", "reference_videos", "reference_audio", "ratio")

    def shown() -> list[str]:
        return [name for name in names if not _is_hidden(node, name)]

    assert shown() == ["ratio"]
    node.set_parameter_value("mode", GenerationMode.FRAMES)
    assert shown() == ["first_frame", "last_frame"]
    node.set_parameter_value("mode", GenerationMode.REFERENCES)
    assert shown() == ["reference_images", "reference_videos", "reference_audio", "ratio"]


# --- Payload --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_text_payload() -> None:
    payload = await _node(resolution="2K", duration=8, ratio="9:16", generate_audio=False)._build_payload()

    assert payload == {
        "model": "MiniMax-H3",
        "content": [{"type": "text", "text": "a paper boat"}],
        "resolution": "2K",
        "duration": 8,
        "ratio": "9:16",
        "generate_audio": False,
    }


@pytest.mark.asyncio
async def test_frames_payload_leaves_out_the_ratio() -> None:
    payload = await _node(mode=GenerationMode.FRAMES, first_frame=IMAGE, last_frame=IMAGE)._build_payload()

    assert payload["content"][1:] == [
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}, "role": "first_frame"},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}, "role": "last_frame"},
    ]
    assert "ratio" not in payload


@pytest.mark.asyncio
async def test_a_last_frame_alone_is_accepted() -> None:
    payload = await _node(mode=GenerationMode.FRAMES, last_frame=IMAGE)._build_payload()

    assert [item.get("role") for item in payload["content"]] == [None, "last_frame"]


@pytest.mark.asyncio
async def test_references_payload_passes_public_urls_through(cloud: mock.Mock) -> None:
    payload = await _references_node(images=1, videos=1, audio=1, ratio="adaptive")._build_payload()

    assert payload["content"][1:] == [
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}, "role": "reference_image"},
        {"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}, "role": "reference_video"},
        {"type": "audio_url", "audio_url": {"url": "https://example.com/a.mp3"}, "role": "reference_audio"},
    ]
    assert payload["ratio"] == "adaptive"
    cloud.upload_file.assert_not_called()


@pytest.mark.asyncio
async def test_inputs_of_another_mode_are_not_sent() -> None:
    node = _references_node(images=1)
    node.set_parameter_value("first_frame", IMAGE)
    node.set_parameter_value("mode", "Text to Video")

    assert (await node._build_payload())["content"] == [{"type": "text", "text": "a paper boat"}]


@pytest.mark.asyncio
async def test_local_files_are_uploaded(cloud: mock.Mock, tmp_path: Path) -> None:
    image = tmp_path / "still.png"
    image.write_bytes(b"image bytes")

    payload = await _node(mode=GenerationMode.FRAMES, first_frame=ImageUrlArtifact(str(image)))._build_payload()

    assert payload["content"][1]["image_url"] == {"url": "https://uploads.example/still.png"}
    assert cloud.upload_file.call_args.kwargs["file_content"] == b"image bytes"


@pytest.mark.asyncio
async def test_artifacts_holding_raw_bytes_are_uploaded(cloud: mock.Mock) -> None:
    node = _references_node(images=1, audio=1)
    params = node._get_parameters()
    params["reference_images"] = [ImageArtifact(b"image bytes", format="png", width=1, height=1)]
    params["reference_audio"] = [AudioArtifact(b"audio bytes", format="wav")]

    with mock.patch.object(node, "_get_parameters", return_value=params):
        payload = await node._build_payload()

    urls = [item[item["type"]]["url"] for item in payload["content"][1:]]
    assert all(url.startswith("https://uploads.example/") for url in urls)
    assert [call.kwargs["file_content"] for call in cloud.upload_file.call_args_list] == [
        b"image bytes",
        b"audio bytes",
    ]


@pytest.mark.asyncio
async def test_an_upstream_error_is_reported_as_itself() -> None:
    node = _node(mode=GenerationMode.FRAMES, first_frame=IMAGE)
    params = {**node._get_parameters(), "first_frame": ErrorArtifact("upstream broke")}

    with (
        mock.patch.object(node, "_get_parameters", return_value=params),
        pytest.raises(RuntimeError, match="upstream broke"),
    ):
        await node._build_payload()


# --- Validation -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"prompt": "  "}, "'Prompt' is empty"),
        ({"prompt": "x" * (PROMPT_MAX_LENGTH + 1)}, "character limit"),
        ({"mode": GenerationMode.FRAMES}, "needs an image"),
        ({"mode": GenerationMode.REFERENCES}, "at least one reference"),
    ],
)
def test_missing_or_oversized_inputs_are_refused_before_the_run(values: dict, message: str) -> None:
    errors = _node(**values).validate_before_node_run() or []

    assert any(message in str(error) for error in errors)


def test_the_longest_prompt_is_accepted() -> None:
    node = _node(prompt="x" * PROMPT_MAX_LENGTH)
    node._validate_parameters(node._get_parameters())


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"model": "MiniMax-H3-Max"}, "Unknown model"),
        ({"mode": "Edit"}, "Unknown mode"),
        ({"resolution": "480P"}, "MiniMax H3 supports resolution 768P or 2K"),
        ({"ratio": "adaptive"}, "supports ratio"),
        ({"duration": 3}, "'Duration' must be 4 to 15"),
        ({"duration": 16}, "'Duration' must be 4 to 15"),
    ],
)
def test_a_value_the_model_does_not_accept_is_refused_not_replaced(values: dict, message: str) -> None:
    errors = _node(**values).validate_before_node_run() or []

    assert any(message in str(error) for error in errors)


def test_changing_the_model_leaves_a_connected_resolution_to_be_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node(resolution="2K")
    monkeypatch.setattr(node, "_param_has_incoming_connection", lambda name: name == "resolution")

    node.set_parameter_value("model", H3_LITE_MODEL_ID)

    assert node.get_parameter_value("resolution") == "2K"
    errors = node.validate_before_node_run() or []
    assert any("supports resolution 480P or 768P" in str(error) for error in errors)


def test_reference_counts_are_limited_each_and_in_total() -> None:
    node = _references_node(images=9, videos=3)
    params = node._get_parameters()
    node._validate_parameters(params)

    with pytest.raises(ValueError, match="up to 12 references in total, got 13"):
        node._validate_parameters({**params, "reference_audio": [AUDIO]})
    with pytest.raises(ValueError, match="up to 3 reference videos, got 4"):
        node._validate_parameters({**params, "reference_videos": [VIDEO] * 4})


# --- Result ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_hosted_video_is_saved() -> None:
    node = _node()
    with mock.patch.object(node, "_save_generated_media", new=mock.AsyncMock(return_value=True)) as save:
        await node._parse_result({}, "generation-1")

    assert save.await_args is not None
    assert save.await_args.args[:2] == ("generation-1", "video")
    assert save.await_args.kwargs["kind"] == ArtifactKind.VIDEO


@pytest.mark.asyncio
async def test_uploads_are_deleted_after_a_failed_run(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _references_node(images=1, videos=1, audio=1)
    delete = mock.AsyncMock()
    monkeypatch.setattr(minimax_h3_video_generation, "adelete_uploaded_artifacts", delete)

    async def failing_run(self: MinimaxH3VideoGeneration) -> None:
        await self._build_payload()
        msg = "submission failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(minimax_h3_video_generation.GriptapeProxyNode, "aprocess", failing_run)
    with pytest.raises(RuntimeError, match="submission failed"):
        await node.aprocess()

    assert delete.await_args is not None
    assert len(delete.await_args.args[0]) == 3
    assert node._upload_helpers == []
