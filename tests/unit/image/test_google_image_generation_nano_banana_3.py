"""Tests for Nano Banana 3 in GoogleImageGeneration: its options, its Interactions API
request, and reading its response."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from griptape_nodes.node_library.library_registry import LibraryRegistry
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from griptape_nodes.traits.options import Options

from griptape_nodes_library.image.google_image_generation import GoogleImageGeneration, ImageTask
from griptape_nodes_library.proxy.hosted_artifacts import ArtifactKind, HostedArtifact

LIBRARY_NAME = "Griptape Nodes Library"
NANO_BANANA_3 = "gemini-nano-banana-3"
INTERACTIONS_PARAMETERS = ("task", "transparent_background", "thinking_level")
# The outputs a layers or segmentation task fills: the images, and their names.
MULTI_IMAGE_OUTPUTS = ("all_images", "text")


@pytest.fixture
def node(griptape_nodes: GriptapeNodes) -> GoogleImageGeneration:  # noqa: ARG001
    library = LibraryRegistry.get_library(name=LIBRARY_NAME)
    return cast(
        "GoogleImageGeneration",
        library.create_node(node_type="GoogleImageGeneration", name="Google Image Generation"),
    )


@pytest.fixture
def nb3(node: GoogleImageGeneration, monkeypatch: pytest.MonkeyPatch) -> GoogleImageGeneration:
    node.set_parameter_value("model", NANO_BANANA_3)
    node.set_parameter_value("prompt", "a lighthouse at dusk")

    async def fake_process_input_image(_image: Any, *, auto_image_resize: bool = True) -> tuple[str, str]:  # noqa: ARG001
        return ("image/png", "aW1n")

    monkeypatch.setattr(node, "_process_input_image", fake_process_input_image)
    return node


def _choices(node: GoogleImageGeneration, name: str) -> list[str]:
    parameter = node.get_parameter_by_name(name)
    assert parameter is not None
    return parameter.find_elements_by_type(Options)[0].choices


def _is_hidden(node: GoogleImageGeneration, name: str) -> bool:
    parameter = node.get_parameter_by_name(name)
    assert parameter is not None
    return bool(parameter.ui_options.get("hide", False))


def test_nano_banana_3_is_offered(node: GoogleImageGeneration) -> None:
    assert NANO_BANANA_3 in _choices(node, "model")


def test_nano_banana_3_offers_8k(node: GoogleImageGeneration) -> None:
    node.set_parameter_value("model", NANO_BANANA_3)

    assert _choices(node, "image_size") == ["1K", "2K", "4K", "8K"]


@pytest.mark.parametrize("model", ["gemini-3-pro-image", "gemini-nano-banana-2.1", "gemini-3.1-flash-image"])
def test_switching_off_nano_banana_3_moves_an_8k_size_to_1k(node: GoogleImageGeneration, model: str) -> None:
    node.set_parameter_value("model", NANO_BANANA_3)
    node.set_parameter_value("image_size", "8K")

    node.set_parameter_value("model", model)

    assert node.get_parameter_value("image_size") == "1K"


def test_only_nano_banana_3_shows_its_own_settings(node: GoogleImageGeneration) -> None:
    assert all(_is_hidden(node, name) for name in INTERACTIONS_PARAMETERS)

    node.set_parameter_value("model", NANO_BANANA_3)
    assert not any(_is_hidden(node, name) for name in INTERACTIONS_PARAMETERS)
    assert _is_hidden(node, "use_google_image_search")

    node.set_parameter_value("model", "gemini-nano-banana-2.1")
    assert all(_is_hidden(node, name) for name in INTERACTIONS_PARAMETERS)


def test_nano_banana_3_offers_only_the_thinking_levels_google_accepts(node: GoogleImageGeneration) -> None:
    node.set_parameter_value("model", NANO_BANANA_3)

    assert _choices(node, "thinking_level") == ["minimal", "medium", "high"]
    assert node.get_parameter_value("thinking_level") == "medium"


@pytest.mark.parametrize("task", [ImageTask.LAYERS, ImageTask.SEGMENT])
def test_a_multi_image_task_shows_all_images_and_text(node: GoogleImageGeneration, task: ImageTask) -> None:
    node.set_parameter_value("model", NANO_BANANA_3)
    assert all(_is_hidden(node, name) for name in MULTI_IMAGE_OUTPUTS)

    node.set_parameter_value("task", task)

    assert not any(_is_hidden(node, name) for name in MULTI_IMAGE_OUTPUTS)


def test_all_images_and_text_show_when_nano_banana_3_is_chosen_after_a_multi_image_task(
    node: GoogleImageGeneration,
) -> None:
    node.set_parameter_value("task", ImageTask.LAYERS)
    assert all(_is_hidden(node, name) for name in MULTI_IMAGE_OUTPUTS)

    node.set_parameter_value("model", NANO_BANANA_3)

    assert not any(_is_hidden(node, name) for name in MULTI_IMAGE_OUTPUTS)


def test_all_images_and_text_stay_shown_when_the_task_returns_to_generate(node: GoogleImageGeneration) -> None:
    node.set_parameter_value("model", NANO_BANANA_3)
    node.set_parameter_value("task", ImageTask.LAYERS)

    node.set_parameter_value("task", ImageTask.GENERATE)

    assert not any(_is_hidden(node, name) for name in MULTI_IMAGE_OUTPUTS)


@pytest.mark.asyncio
async def test_generate_sends_an_interactions_request(nb3: GoogleImageGeneration) -> None:
    nb3.set_parameter_value("aspect_ratio", "1:8")
    nb3.set_parameter_value("image_size", "8K")
    nb3.set_parameter_value("thinking_level", "minimal")
    nb3.set_parameter_value("use_google_search", True)
    nb3.set_parameter_value("input_images", ["/tmp/reference.png"])

    payload = await nb3._build_payload()

    assert payload["model"] == NANO_BANANA_3
    assert payload["input"] == [
        {"type": "text", "text": "Generate the following image(s): a lighthouse at dusk"},
        {"type": "image", "mime_type": "image/png", "data": "aW1n"},
    ]
    assert payload["response_format"] == [
        {"type": "text"},
        {"type": "image", "aspect_ratio": "1:8", "image_size": "8K"},
    ]
    assert payload["generation_config"]["thinking_level"] == "minimal"
    assert payload["tools"] == [{"type": "google_search"}]
    assert "contents" not in payload
    assert "generationConfig" not in payload


@pytest.mark.asyncio
async def test_a_transparent_background_asks_for_a_png(nb3: GoogleImageGeneration) -> None:
    nb3.set_parameter_value("transparent_background", True)

    payload = await nb3._build_payload()

    image_format = payload["response_format"][1]
    assert image_format["background"] == "transparent"
    assert image_format["mime_type"] == "image/png"


@pytest.mark.asyncio
@pytest.mark.parametrize("task", [ImageTask.LAYERS, ImageTask.SEGMENT])
async def test_layers_and_segmentation_come_back_transparent(nb3: GoogleImageGeneration, task: ImageTask) -> None:
    nb3.set_parameter_value("task", task)
    nb3.set_parameter_value("prompt", "keep the sky as one layer")
    nb3.set_parameter_value("input_images", ["/tmp/reference.png"])

    payload = await nb3._build_payload()

    instruction = payload["input"][0]["text"]
    assert not instruction.startswith("Generate the following")
    assert instruction.endswith("keep the sky as one layer")
    assert payload["response_format"][1]["background"] == "transparent"
    assert "aspect_ratio" not in payload["response_format"][1]


def test_layers_need_an_input_image_but_no_prompt(nb3: GoogleImageGeneration) -> None:
    nb3.set_parameter_value("task", ImageTask.LAYERS)
    nb3.set_parameter_value("prompt", "")

    messages = [str(e) for e in nb3.validate_before_node_run() or []]

    assert any("needs an image" in m for m in messages)
    assert not any("'Prompt' is empty" in m for m in messages)


@pytest.mark.asyncio
async def test_a_task_left_set_is_ignored_on_another_model(nb3: GoogleImageGeneration) -> None:
    nb3.set_parameter_value("task", ImageTask.LAYERS)
    nb3.set_parameter_value("model", "gemini-3-pro-image")

    payload = await nb3._build_payload()

    assert payload["contents"][0]["parts"][0]["text"].startswith("Generate the following")


@pytest.mark.asyncio
async def test_an_interactions_response_reads_model_output_text(
    nb3: GoogleImageGeneration, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    async def fake_hosted_artifacts(_generation_id: str) -> list[HostedArtifact]:
        return [cast("HostedArtifact", SimpleNamespace(kind=ArtifactKind.IMAGE))] * 2

    async def fake_load(_generation_id: str, *, kind: Any, position: int) -> bytes:  # noqa: ARG001
        return b"png"

    class _Destination:
        def __init__(self) -> None:
            self.path = tmp_path / "layer.png"

        async def awrite_bytes(self, data: bytes) -> SimpleNamespace:
            self.path.write_bytes(data)
            return SimpleNamespace(location=str(self.path), name=self.path.name)

    monkeypatch.setattr(nb3, "_hosted_artifacts", fake_hosted_artifacts)
    monkeypatch.setattr(nb3, "_load_generated_media", fake_load)
    monkeypatch.setattr(nb3._output_file, "build_file", _Destination)
    status_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(nb3, "_set_status_results", lambda **kwargs: status_calls.append(kwargs))

    await nb3._handle_response(
        {
            "steps": [
                {"type": "thought", "content": [{"type": "text", "text": "thinking"}]},
                {
                    "type": "model_output",
                    "content": [
                        {"type": "text", "text": "1. Sky 2. Lighthouse"},
                        {"type": "image", "mime_type": "image/png"},
                        {"type": "image", "mime_type": "image/png"},
                    ],
                },
            ]
        },
        "gen-1",
    )

    assert status_calls[0]["was_successful"] is True
    assert len(nb3.parameter_output_values["all_images"]) == 2
    assert nb3.parameter_output_values["text"] == "1. Sky 2. Lighthouse"
