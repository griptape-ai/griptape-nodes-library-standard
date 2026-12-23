"""Kling 4.5 on the text and image nodes: what it offers, sends and rejects."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

import pytest
from griptape.artifacts import ImageArtifact

from griptape_nodes_library.video import kling_4
from griptape_nodes_library.video.kling_image_to_video_generation import KlingImageToVideoGeneration
from griptape_nodes_library.video.kling_omni_video_generation import KlingOmniVideoGeneration
from griptape_nodes_library.video.kling_text_to_video_generation import KlingTextToVideoGeneration

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
NODES = [(KlingTextToVideoGeneration, "text2video"), (KlingImageToVideoGeneration, "image2video")]


def _image() -> ImageArtifact:
    return ImageArtifact(value=PNG, format="png", width=1, height=1)


def _node(node_class: type) -> Any:
    node = node_class(name="Kling")
    node.set_parameter_value("model_name", "kling-4.5")
    node.set_parameter_value("prompt", "a paper boat")
    return node


def _hidden(node: Any) -> set[str]:
    return {parameter.name for parameter in node.parameters if parameter.ui_options.get("hide")}


def _choices(node: Any, name: str) -> list[Any]:
    return list(node.get_parameter_by_name(name).ui_options["simple_dropdown"])


def _validation_messages(node: Any) -> list[str]:
    # Outside the engine the base class reports that no model policy is loaded; that is not ours.
    return [str(error) for error in node.validate_before_node_run() or [] if "allowed to use" not in str(error)]


@pytest.mark.parametrize(("node_class", "suffix"), NODES)
def test_offers_its_own_controls_and_is_called_by_griptapes_id(node_class: type, suffix: str) -> None:
    node = _node(node_class)

    assert node._get_api_model_id() == f"kling-4.5:{suffix}"
    assert _choices(node, "resolution") == ["480p", "1080p"]
    assert _choices(node, "duration") == list(range(3, 46))
    assert {"mode", "cfg_scale", "negative_prompt", "dynamic_range"} <= _hidden(node)


@pytest.mark.parametrize(("node_class", "suffix"), NODES)
def test_resolution_follows_the_model(node_class: type, suffix: str) -> None:  # noqa: ARG001
    node = node_class(name="Kling")
    node.set_parameter_value("model_name", "kling-4.0")
    node.set_parameter_value("resolution", "4k")

    node.set_parameter_value("model_name", "kling-4.5")
    assert node.get_parameter_value("resolution") == "1080p"

    node.set_parameter_value("resolution", "480p")
    node.set_parameter_value("model_name", "kling-4.0")
    assert node.get_parameter_value("resolution") == "1080p"


def test_text_payload() -> None:
    node = _node(KlingTextToVideoGeneration)
    node.set_parameter_value("resolution", "480p")
    node.set_parameter_value("duration", 45)
    node.set_parameter_value("aspect_ratio", "adaptive")

    assert _validation_messages(node) == []
    assert asyncio.run(node._build_payload()) == {
        "prompt": "a paper boat",
        "settings": {"resolution": "480p", "duration": 45, "aspect_ratio": "adaptive"},
    }


def test_leaving_for_kling_4_0_resets_a_ratio_it_does_not_offer() -> None:
    node = _node(KlingTextToVideoGeneration)
    node.set_parameter_value("aspect_ratio", "adaptive")

    node.set_parameter_value("model_name", "kling-4.0")

    assert node.get_parameter_value("aspect_ratio") == "16:9"


@pytest.mark.parametrize("has_end_frame", [True, False])
def test_image_payload_sends_the_start_and_end_frames(*, has_end_frame: bool) -> None:
    node = _node(KlingImageToVideoGeneration)
    node.set_parameter_value("image", _image())
    if has_end_frame:
        node.set_parameter_value("image_tail", _image())

    payload = asyncio.run(node._build_payload())

    assert _validation_messages(node) == []
    expected = [("prompt", None), ("first_frame", "frame_1"), ("last_frame", "frame_2")]
    assert [(item["type"], item.get("id")) for item in payload["contents"]] == expected[: 2 + has_end_frame]
    assert payload["settings"] == {"resolution": "1080p", "duration": 5}


def test_image_shows_the_end_frame_and_rejects_middle_frames() -> None:
    node = _node(KlingImageToVideoGeneration)
    assert "image_tail" not in _hidden(node)
    assert "middle_frames" in _hidden(node)

    node.set_parameter_value("image", _image())
    node.set_parameter_value("middle_frames", [_image()])

    assert "middle_frames" not in _hidden(node)
    assert _validation_messages(node) == [
        "kling-4.5 does not take middle frames. Clear 'Middle Frames', or select Kling 4.0 to use them."
    ]


def test_image_needs_a_start_frame() -> None:
    node = _node(KlingImageToVideoGeneration)
    node.set_parameter_value("image_tail", _image())

    assert _validation_messages(node) == ["kling-4.5 needs a start frame. Connect an image to 'Start Frame'."]


def test_prompt_limit_is_twice_kling_4_0s() -> None:
    assert kling_4.prompt_length_error("kling-4.5", "a" * 52_000) is None
    assert kling_4.prompt_length_error("kling-4.5", "字" * 22_000) is None
    error = kling_4.prompt_length_error("kling-4.5", "a" * 52_001)
    assert error is not None
    assert "too long for kling-4.5: up to 52,000 English" in error


def test_omni_node_does_not_offer_it() -> None:
    model_name: Any = KlingOmniVideoGeneration(name="Kling").get_parameter_by_name("model_name")

    assert "kling-4.5" not in {row["name"] for row in model_name.ui_options["data"]}
