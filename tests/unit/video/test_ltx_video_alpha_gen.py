"""LTX Video Alpha Generation: payload, input validation, the ProRes toggle, outputs and direct download."""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import os
import struct
import subprocess
import threading
import zlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from griptape.artifacts import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import NodeError, Parameter
from PIL import Image, ImageCms

from griptape_nodes_library.proxy.griptape_proxy_node import DIRECT_DOWNLOAD_PARAMETER
from griptape_nodes_library.proxy.hosted_artifacts import ArtifactKind, HostedArtifact, HostedArtifactError
from griptape_nodes_library.proxy.output_size import estimate_prores_4444_bytes
from griptape_nodes_library.video import inline_video_probe
from griptape_nodes_library.video import ltx_video_alpha_gen as alpha_module
from griptape_nodes_library.video.ltx_video_alpha_gen import LTXVideoAlphaGen

GENERATION_ID = "gen-1"
MASK_URL = "https://provider.example/mask.mp4?sig=x"
PRORES_URL = "https://provider.example/rgba.mov?sig=x"
TOGGLE = "output_rgba_prores"
VIDEO_URL = "https://example.com/in.mp4"


def _node() -> LTXVideoAlphaGen:
    return LTXVideoAlphaGen(name="Alpha")


def _param(node: LTXVideoAlphaGen, name: str) -> Parameter:
    param = node.get_parameter_by_name(name)
    assert param is not None
    return param


def _hidden(node: LTXVideoAlphaGen, name: str) -> bool:
    return bool(_param(node, name).ui_options.get("hide"))


def _probed(width: int, height: int, frames: int = 100, duration: float = 4.0, fps: float = 0.0) -> Any:
    return alpha_module._ProbeResult(width, height, frames, duration, fps)


def _stub_probe(node: LTXVideoAlphaGen, monkeypatch: pytest.MonkeyPatch, result: Any) -> MagicMock:
    probe = MagicMock(return_value=result)
    monkeypatch.setattr(node, "_probe_video", probe)
    return probe


# --- model and payload ------------------------------------------------------------------------


def test_model_id_and_single_choice() -> None:
    node = _node()

    assert node._get_api_model_id() == "ltx:video-alpha-gen"
    rows = {row["name"] for row in _param(node, "model").ui_options["data"]}
    assert rows == {"ltx"}


@pytest.mark.asyncio
async def test_payload_only_carries_video_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value("video", VIDEO_URL)
    _stub_probe(node, monkeypatch, _probed(1920, 1080))
    monkeypatch.setattr(node, "_resolve_video_uri", AsyncMock(return_value="https://cdn.example/u.mp4"))

    assert await node._build_payload() == {"video_uri": "https://cdn.example/u.mp4"}


@pytest.mark.asyncio
async def test_payload_requires_a_video() -> None:
    node = _node()

    with pytest.raises(NodeError, match="input video"):
        await node._build_payload()


# --- validation -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "height", "frames", "message"),
    [
        (1920, 1080, 3072, None),
        (1920, 1080, 3073, "3073 frames"),
        # Below 1080 is still the 1080 tier.
        (1280, 720, 3072, None),
        (1280, 720, 3073, "3073 frames"),
        (2560, 1440, 2800, None),
        (2560, 1440, 2801, "2801 frames"),
        (1440, 2560, 2801, "2801 frames"),
        (3840, 2160, 720, None),
        (3840, 2160, 721, "721 frames"),
        # Portrait uses the short side too.
        (2160, 3840, 721, "721 frames"),
        (3840, 2160, 100, None),
        (3842, 1080, 100, "long side is 3842"),
        (1080, 3842, 100, "long side is 3842"),
        (3840, 2162, 100, "short side is 2162"),
        (2162, 2162, 100, "short side is 2162"),
        (3840, 1080, 100, None),
        (3200, 900, 100, None),
        (3200, 899, 100, "aspect ratio"),
        (899, 3200, 100, "aspect ratio"),
        (900, 3200, 100, None),
        (854, 480, 100, None),
        (480, 854, 100, None),
        (852, 479, 100, "short side is 479"),
        (479, 852, 100, "short side is 479"),
    ],
)
def test_validation_boundaries(
    monkeypatch: pytest.MonkeyPatch, width: int, height: int, frames: int, message: str | None
) -> None:
    node = _node()
    _stub_probe(node, monkeypatch, _probed(width, height, frames))

    if message is None:
        node._validate_video_input(VIDEO_URL)
        return
    with pytest.raises(NodeError, match=message) as excinfo:
        node._validate_video_input(VIDEO_URL)
    assert "'input video'" in str(excinfo.value)


@pytest.mark.parametrize(
    ("fps", "message"),
    [
        (1.0, None),
        (24.0, None),
        (0.99, "0.99 fps"),
        (0.5, "0.5 fps"),
        # An unknown rate (ffprobe reported none) is not rejected.
        (0.0, None),
    ],
)
def test_minimum_frame_rate(monkeypatch: pytest.MonkeyPatch, fps: float, message: str | None) -> None:
    node = _node()
    _stub_probe(node, monkeypatch, _probed(1920, 1080, frames=10, duration=10.0, fps=fps))

    if message is None:
        node._validate_video_input(VIDEO_URL)
        return
    with pytest.raises(NodeError, match=message) as excinfo:
        node._validate_video_input(VIDEO_URL)
    assert "at least 1" in str(excinfo.value)
    assert "'input video'" in str(excinfo.value)


def test_frame_limit_message_names_the_resolution_and_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    _stub_probe(node, monkeypatch, _probed(3840, 2160, frames=744))

    with pytest.raises(NodeError) as excinfo:
        node._validate_video_input(VIDEO_URL)

    assert "3840x2160" in str(excinfo.value)
    assert "744 frames" in str(excinfo.value)
    assert "up to 720" in str(excinfo.value)


def test_probe_reports_the_frame_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = {"width": 1920, "height": 1080, "nb_frames": "48", "duration": "2.0", "avg_frame_rate": "24/1"}
    _patch_ffprobe(monkeypatch, _ffprobe_output(stream))

    probed = _node()._probe_video(VIDEO_URL)

    assert probed is not None
    assert probed.fps == 24.0


def _ffprobe_output(stream: dict[str, Any], duration: str | None = None) -> MagicMock:
    payload: dict[str, Any] = {"streams": [stream], "format": {"duration": duration} if duration else {}}
    return MagicMock(stdout=json.dumps(payload))


def _patch_ffprobe(monkeypatch: pytest.MonkeyPatch, completed: MagicMock) -> MagicMock:
    run = MagicMock(return_value=completed)
    monkeypatch.setattr(alpha_module.run, "get_or_fetch_platform_executables_else_raise", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(alpha_module, "resolve_media_location", lambda url: url)
    monkeypatch.setattr(alpha_module.subprocess, "run", run)
    return run


def test_probe_swaps_dimensions_of_a_quarter_turned_input(monkeypatch: pytest.MonkeyPatch) -> None:
    # Stored landscape 4000x1000 and rotated 90 degrees, so it is really 1000x4000. The long side is
    # over 3840 either way, but the message must name the displayed dimensions.
    stream = {
        "width": 4000,
        "height": 1000,
        "nb_frames": "10",
        "avg_frame_rate": "10/1",
        "side_data_list": [{"rotation": -90}],
    }
    _patch_ffprobe(monkeypatch, _ffprobe_output(stream))
    node = _node()

    probed = node._probe_video(VIDEO_URL)

    assert probed is not None
    assert (probed.width, probed.height) == (1000, 4000)
    with pytest.raises(NodeError, match="1000x4000"):
        node._validate_video_input(VIDEO_URL)


def test_probe_falls_back_to_duration_times_fps_for_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = {"width": 1920, "height": 1080, "avg_frame_rate": "24000/1001"}
    _patch_ffprobe(monkeypatch, _ffprobe_output(stream, duration="10.0"))

    probed = _node()._probe_video(VIDEO_URL)

    assert probed is not None
    assert probed.frames == round(10.0 * 24000 / 1001)
    assert probed.duration_seconds == 10.0


def test_probe_failure_skips_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    run = MagicMock(side_effect=subprocess.CalledProcessError(1, "ffprobe"))
    monkeypatch.setattr(alpha_module.run, "get_or_fetch_platform_executables_else_raise", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(alpha_module, "resolve_media_location", lambda url: url)
    monkeypatch.setattr(alpha_module.subprocess, "run", run)
    node = _node()
    node.set_parameter_value("output_rgba_prores", True)
    node.set_parameter_value("video", VideoUrlArtifact(value=VIDEO_URL))
    node._probe_cache = {}

    node._validate_video_input(VIDEO_URL)

    # The ProRes is requested and a video is set, so only the failed probe makes this None.
    assert node._estimate_output_bytes() is None
    assert run.called


def test_validation_and_estimate_share_one_probe_per_run(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value("video", VIDEO_URL)
    node.set_parameter_value(TOGGLE, True)
    probe = _stub_probe(node, monkeypatch, _probed(1920, 1080))
    node._probe_cache = {}

    node._validate_video_input(VIDEO_URL)
    node._estimate_output_bytes()

    assert probe.call_count == 1


# --- toggle -----------------------------------------------------------------------------------


def test_toggle_defaults_to_off() -> None:
    node = _node()

    assert _param(node, TOGGLE).default_value is False
    assert node.get_parameter_value(TOGGLE) is False
    assert "42 MB" in _param(node, TOGGLE).tooltip


def test_estimate_is_none_when_off_and_the_prores_estimate_when_on(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value("video", VIDEO_URL)
    _stub_probe(node, monkeypatch, _probed(1920, 1080, frames=100, duration=4.0))

    assert node._estimate_output_bytes() is None

    node.set_parameter_value(TOGGLE, True)
    assert node._estimate_output_bytes() == estimate_prores_4444_bytes(1920, 1080, 4.0)


def test_rgba_outputs_are_hidden_for_a_new_node_and_follow_the_toggle() -> None:
    node = _node()
    assert _hidden(node, "rgba_video")
    assert _hidden(node, "rgba_video_file")

    node.set_parameter_value(TOGGLE, True)
    assert not _hidden(node, "rgba_video")
    assert not _hidden(node, "rgba_video_file")

    node.set_parameter_value(TOGGLE, False)
    assert _hidden(node, "rgba_video")
    assert _hidden(node, "rgba_video_file")


def test_rgba_visibility_is_correct_on_workflow_load() -> None:
    # Load restores values with initial_setup=True, which skips after_value_set.
    node = _node()
    node.set_parameter_value(TOGGLE, True, initial_setup=True)
    assert not _hidden(node, "rgba_video")
    assert not _hidden(node, "rgba_video_file")

    node.set_parameter_value(TOGGLE, False, initial_setup=True)
    assert _hidden(node, "rgba_video")
    assert _hidden(node, "rgba_video_file")


# --- direct download --------------------------------------------------------------------------


def test_direct_download_is_used_whenever_the_prores_is_not_requested() -> None:
    node = _node()
    assert node._direct_download_enabled()

    node.set_parameter_value(TOGGLE, True)
    assert not node._direct_download_enabled()

    node.set_parameter_value(DIRECT_DOWNLOAD_PARAMETER, True)
    assert node._direct_download_enabled()


def test_direct_download_urls_keep_mask_then_prores_order() -> None:
    node = _node()
    result = {"result": {"cutout_video_url": PRORES_URL, "matte_video_url": MASK_URL}}

    assert node._direct_download_result_urls(result) == [
        (ArtifactKind.VIDEO, MASK_URL),
        (ArtifactKind.VIDEO, PRORES_URL),
    ]


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"result": {"matte_video_url": MASK_URL}}, [(ArtifactKind.VIDEO, MASK_URL)]),
        # No matte: report nothing rather than let the ProRes take the matte's position.
        ({"result": {"cutout_video_url": PRORES_URL}}, []),
        ({"result": {"matte_video_url": "", "cutout_video_url": None}}, []),
        ({"result": "nope"}, []),
        ({}, []),
    ],
)
def test_direct_download_urls_are_defensive(result: dict[str, Any], expected: list[tuple[str, str]]) -> None:
    assert _node()._direct_download_result_urls(result) == expected


# --- _parse_result ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _SavedFile:
    location: str
    name: str


class _Harness:
    def __init__(self, node: LTXVideoAlphaGen, monkeypatch: pytest.MonkeyPatch) -> None:
        self.node = node
        self.resolved: list[tuple[str | None, int]] = []
        self.saved_to: list[Any] = []
        self.statuses: list[tuple[bool, str]] = []
        self.has_prores = True
        self.mask_ok = True
        self.prores_save_error: Exception | None = None

        monkeypatch.setattr(node, "_save_generated_media", self._save_media)
        monkeypatch.setattr(node, "_hosted_artifact", self._artifact)
        monkeypatch.setattr(node, "_save_artifact_to_project", self._save_artifact)
        monkeypatch.setattr(node, "_set_status_results", self._status)

    async def _save_media(self, _generation_id: str, output_param: str, factory: Any, **kwargs: Any) -> bool:
        assert kwargs["kind"] == ArtifactKind.VIDEO
        assert kwargs["position"] == 0
        assert kwargs.get("output_file") is None
        if not self.mask_ok:
            self.node.parameter_output_values[output_param] = None
            self._status(was_successful=False, result_details="The generation finished, but the matte video failed.")
            return False
        self.node.parameter_output_values[output_param] = factory("{outputs}/mask.mp4", "mask.mp4")
        return True

    async def _artifact(self, _generation_id: str, *, kind: str | None = None, position: int = 0) -> HostedArtifact:
        self.resolved.append((kind, position))
        if not self.has_prores:
            msg = "no second video"
            raise HostedArtifactError(msg)
        return HostedArtifact(index=position, kind=str(kind), url=PRORES_URL)

    async def _save_artifact(self, _artifact: HostedArtifact, _generation_id: str, **kwargs: Any) -> Any:
        self.saved_to.append(kwargs.get("output_file"))
        if self.prores_save_error:
            raise self.prores_save_error
        return _SavedFile(location="{outputs}/rgba.mov", name="rgba.mov")

    def _status(self, *, was_successful: bool, result_details: str) -> None:
        self.statuses.append((was_successful, result_details))


@pytest.mark.asyncio
async def test_toggle_off_never_resolves_or_saves_the_prores(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    harness = _Harness(node, monkeypatch)

    await node._parse_result({}, GENERATION_ID)

    assert harness.resolved == []
    assert harness.saved_to == []
    assert node.parameter_output_values["rgba_video"] is None
    assert node.parameter_output_values["mask_video"] is not None
    success, details = harness.statuses[-1]
    assert success is True
    assert "matte video was saved" in details
    assert "not requested" in details


@pytest.mark.asyncio
async def test_toggle_on_saves_both_with_the_prores_at_video_position_one(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value(TOGGLE, True)
    harness = _Harness(node, monkeypatch)

    await node._parse_result({}, GENERATION_ID)

    assert harness.resolved == [(ArtifactKind.VIDEO, 1)]
    assert harness.saved_to == [node._rgba_file]
    assert node.parameter_output_values["mask_video"].value == "{outputs}/mask.mp4"
    assert node.parameter_output_values["rgba_video"].value == "{outputs}/rgba.mov"
    success, details = harness.statuses[-1]
    assert success is True
    assert "matte video was saved" in details
    assert "ProRes video was saved" in details


@pytest.mark.asyncio
async def test_missing_prores_is_tolerated(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value(TOGGLE, True)
    harness = _Harness(node, monkeypatch)
    harness.has_prores = False

    await node._parse_result({}, GENERATION_ID)

    assert harness.saved_to == []
    assert node.parameter_output_values["rgba_video"] is None
    success, details = harness.statuses[-1]
    assert success is True
    assert "not produced" in details


@pytest.mark.asyncio
async def test_prores_save_failure_keeps_the_run_successful(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value(TOGGLE, True)
    harness = _Harness(node, monkeypatch)
    harness.prores_save_error = OSError("disk full")

    await node._parse_result({}, GENERATION_ID)

    assert node.parameter_output_values["mask_video"] is not None
    assert node.parameter_output_values["rgba_video"] is None
    success, details = harness.statuses[-1]
    assert success is True
    assert "could not be saved" in details
    assert "disk full" in details


@pytest.mark.asyncio
async def test_mask_save_failure_fails_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value(TOGGLE, True)
    harness = _Harness(node, monkeypatch)
    harness.mask_ok = False

    await node._parse_result({}, GENERATION_ID)

    assert harness.resolved == []
    assert node.parameter_output_values["mask_video"] is None
    assert harness.statuses[-1][0] is False


# --- external URL warning and timeout ---------------------------------------------------------


@pytest.mark.parametrize(
    ("video", "video_uri", "warns"),
    [
        (VIDEO_URL, VIDEO_URL, True),
        (VIDEO_URL, "https://cdn.example/uploaded.mp4", False),
        ("/local/clip.mp4", "https://cdn.example/uploaded.mp4", False),
        ("http://example.com/in.mp4", "http://example.com/in.mp4", False),
        ("data:video/mp4;base64,AAAA", "data:video/mp4;base64,AAAA", False),
    ],
)
def test_warning_fires_only_for_a_passed_through_external_url(
    monkeypatch: pytest.MonkeyPatch, video: str, video_uri: str, warns: bool
) -> None:
    node = _node()
    clear = MagicMock()
    monkeypatch.setattr(node.status_component, "clear_execution_status", clear)

    node._warn_if_proxy_downloads_external_url(video, video_uri)

    assert clear.called is warns
    if warns:
        assert "another website" in clear.call_args.kwargs["initial_message"]


def test_submit_timeout_outlasts_the_proxy_download_window() -> None:
    assert LTXVideoAlphaGen.SUBMIT_TIMEOUT_SECONDS > 150


@pytest.mark.asyncio
async def test_build_payload_probes_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value("video", VideoUrlArtifact(value=VIDEO_URL))
    threads: list[int] = []
    main_thread = threading.get_ident()

    def recording_validate(_video: Any) -> None:
        threads.append(threading.get_ident())

    monkeypatch.setattr(node, "_validate_video_input", recording_validate)
    monkeypatch.setattr(node, "_resolve_video_uri", AsyncMock(return_value=VIDEO_URL))
    monkeypatch.setattr(node, "_warn_if_proxy_downloads_external_url", lambda *_: None)

    payload = await node._build_payload()

    assert payload == {"video_uri": VIDEO_URL}
    assert threads
    assert threads[0] != main_thread


@pytest.mark.asyncio
async def test_real_selection_saves_matte_and_prores_to_their_own_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs the real `_hosted_artifact` position selection over both hosted videos."""
    node = _node()
    node.set_parameter_value("output_rgba_prores", True)
    hosted = [
        HostedArtifact(index=0, kind=ArtifactKind.VIDEO, url=MASK_URL, content_type="video/mp4"),
        HostedArtifact(index=1, kind=ArtifactKind.VIDEO, url=PRORES_URL, content_type="video/quicktime"),
    ]
    monkeypatch.setattr(node, "_hosted_artifacts", AsyncMock(return_value=hosted))
    saved: dict[str, str] = {}

    async def fake_save(artifact: HostedArtifact, _generation_id: str, *, output_file: Any = None) -> _SavedFile:
        target = "rgba" if output_file is node._rgba_file else "matte"
        saved[target] = artifact.url
        return _SavedFile(location=f"{{outputs}}/{target}", name=target)

    monkeypatch.setattr(node, "_save_artifact_to_project", fake_save)
    monkeypatch.setattr(node, "_download_artifact", AsyncMock(side_effect=AssertionError("hosted save path")))

    async def fake_save_generated_media(generation_id: str, output_param: str, factory: Any, **kwargs: Any) -> bool:
        artifact = await node._hosted_artifact(generation_id, kind=kwargs["kind"], position=kwargs["position"])
        result = await fake_save(artifact, generation_id)
        node.parameter_output_values[output_param] = factory(result.location, result.name)
        return True

    monkeypatch.setattr(node, "_save_generated_media", fake_save_generated_media)

    await node._parse_result({}, GENERATION_ID)

    assert saved == {"matte": MASK_URL, "rgba": PRORES_URL}


def test_direct_download_ignores_the_retired_result_keys() -> None:
    """LTX's docs name only matte_video_url and cutout_video_url, so the pre-launch names are not read."""
    result = {"result": {"video_url": MASK_URL, "rgba_video_url": PRORES_URL}}

    assert _node()._direct_download_result_urls(result) == []


# --- subject masks (AlphaGen V2) --------------------------------------------------------------


def _mask_uri(width: int, height: int, mode: str = "L", colour: object = 255) -> str:
    buffer = io.BytesIO()
    Image.new(mode, (width, height), colour).save(buffer, format="PNG")  # type: ignore[arg-type]
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _decoded_mask(data_uri: str) -> Any:
    return Image.open(io.BytesIO(base64.b64decode(data_uri.partition(",")[2])))


def _mask_node(monkeypatch: pytest.MonkeyPatch, masks: list[Any], *, fps: float = 24.0) -> LTXVideoAlphaGen:
    node = _node()
    node.set_parameter_value("video", VIDEO_URL)
    node.set_parameter_value("subject_masks", masks)
    _stub_probe(node, monkeypatch, _probed(1920, 1080, frames=240, duration=10.0, fps=fps))
    monkeypatch.setattr(node, "_resolve_video_uri", AsyncMock(return_value="https://cdn.example/u.mp4"))
    monkeypatch.setattr(node, "_upload_image_to_public_url", AsyncMock(return_value=None))
    return node


def _serve_masks(monkeypatch: pytest.MonkeyPatch, *uris: str) -> None:
    monkeypatch.setattr(alpha_module, "prepare_media_data_uri", AsyncMock(side_effect=list(uris)))


@pytest.mark.asyncio
async def test_without_masks_the_payload_has_no_keyframes(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _mask_node(monkeypatch, [])

    assert await node._build_payload() == {"video_uri": "https://cdn.example/u.mp4"}


@pytest.mark.asyncio
async def test_masks_are_sent_as_keyframes_with_their_times(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _mask_node(monkeypatch, ["{outputs}/m0.png", "{outputs}/m1.png"])
    node.set_parameter_value("mask_times", [0.0, 2.5])
    _serve_masks(monkeypatch, _mask_uri(1920, 1080), _mask_uri(1920, 1080))

    payload = await node._build_payload()

    assert [keyframe["time"] for keyframe in payload["keyframes"]] == [0.0, 2.5]
    assert all(keyframe["image_uri"].startswith("data:image/png;base64,") for keyframe in payload["keyframes"])


@pytest.mark.asyncio
async def test_a_single_mask_without_a_time_is_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _mask_node(monkeypatch, ["{outputs}/m0.png"])
    _serve_masks(monkeypatch, _mask_uri(1920, 1080))

    payload = await node._build_payload()

    assert payload["keyframes"][0]["time"] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "colour"),
    [("RGBA", (255, 255, 255, 255)), ("RGB", (255, 255, 255)), ("LA", (255, 255))],
)
async def test_a_mask_is_re_encoded_as_greyscale_without_alpha(
    monkeypatch: pytest.MonkeyPatch, mode: str, colour: object
) -> None:
    node = _mask_node(monkeypatch, ["{outputs}/m0.png"])
    _serve_masks(monkeypatch, _mask_uri(1920, 1080, mode, colour))

    payload = await node._build_payload()

    with _decoded_mask(payload["keyframes"][0]["image_uri"]) as mask:
        assert mask.mode == "L"
        assert mask.getpixel((0, 0)) == 255


@pytest.mark.asyncio
async def test_transparent_areas_of_a_mask_become_black(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _mask_node(monkeypatch, ["{outputs}/m0.png"])
    _serve_masks(monkeypatch, _mask_uri(1920, 1080, "RGBA", (255, 255, 255, 0)))

    payload = await node._build_payload()

    with _decoded_mask(payload["keyframes"][0]["image_uri"]) as mask:
        assert mask.getpixel((0, 0)) == 0


@pytest.mark.asyncio
async def test_a_mask_must_match_the_videos_aspect_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _mask_node(monkeypatch, ["{outputs}/m0.png"])
    _serve_masks(monkeypatch, _mask_uri(1080, 1080))

    with pytest.raises(NodeError, match="subject mask 1' is 1080x1080.*source video is 1920x1080"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_at_most_five_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _mask_node(monkeypatch, [f"{{outputs}}/m{i}.png" for i in range(6)])
    node.set_parameter_value("mask_times", [float(i) for i in range(6)])

    with pytest.raises(NodeError, match="Alpha Gen takes up to 5 masks; you connected 6"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_consecutive_frame_start_times_at_23_976_fps_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    fps = 24000 / 1001
    node = _mask_node(monkeypatch, ["{outputs}/m0.png", "{outputs}/m1.png"], fps=fps)
    node.set_parameter_value("mask_times", [0.0, 1 / fps])
    _serve_masks(monkeypatch, _mask_uri(1920, 1080), _mask_uri(1920, 1080))

    payload = await node._build_payload()

    assert len(payload["keyframes"]) == 2


@pytest.mark.asyncio
async def test_a_negative_mask_time_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _mask_node(monkeypatch, ["{outputs}/m0.png"])
    node.set_parameter_value("mask_times", [-1.0])

    with pytest.raises(NodeError, match="between 0 and 3072 seconds"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds", [3072.01, 1e308])
async def test_a_mask_time_past_the_longest_input_is_rejected(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    node = _mask_node(monkeypatch, ["{outputs}/m0.png"])
    node.set_parameter_value("mask_times", [seconds])

    with pytest.raises(NodeError, match="between 0 and 3072 seconds"):
        await node._build_payload()


def test_warnings_in_one_run_are_shown_together() -> None:
    node = _node()
    node.status_component = MagicMock()

    node._warn("first")
    node._warn("second")

    node.status_component.clear_execution_status.assert_called_with(initial_message="first\n\nsecond")


def _encoded(image: Any, **save_kwargs: Any) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **save_kwargs)
    return base64.b64encode(buffer.getvalue()).decode()


def _greyscale(encoded: str) -> list[int]:
    with Image.open(io.BytesIO(base64.b64decode(LTXVideoAlphaGen._greyscale_png(encoded, "mask")))) as mask:
        assert mask.mode == "L"
        return [int(mask.getpixel((x, 0))) for x in range(mask.width)]  # type: ignore[arg-type]


def test_a_16_bit_mask_is_scaled_not_clipped() -> None:
    image = Image.new("I;16", (4, 1))
    image.putdata([0, 300, 32768, 65535])

    assert _greyscale(_encoded(image)) == [0, 1, 127, 255]


@pytest.mark.parametrize(
    ("mode", "colour", "transparent"),
    [("RGB", (0, 255, 0), (0, 255, 0)), ("L", 200, 200)],
)
def test_a_transparent_colour_becomes_black_in_any_mode(mode: str, colour: Any, transparent: Any) -> None:
    image = Image.new(mode, (2, 1), colour)

    assert _greyscale(_encoded(image, transparency=transparent)) == [0, 0]


@pytest.mark.asyncio
async def test_a_mask_is_judged_against_the_displayed_size(monkeypatch: pytest.MonkeyPatch) -> None:
    # Anamorphic: stored 1440x1080 with 4:3 pixels, displayed 1920x1080.
    node = _mask_node(monkeypatch, ["{outputs}/m0.png"])
    _stub_probe(node, monkeypatch, alpha_module._ProbeResult(1440, 1080, 240, 10.0, 24.0, 1920, 1080))
    _serve_masks(monkeypatch, _mask_uri(1920, 1080))

    payload = await node._build_payload()

    assert len(payload["keyframes"]) == 1


def test_the_probe_reads_the_sample_aspect_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    stream = {"width": 1440, "height": 1080, "sample_aspect_ratio": "4:3", "avg_frame_rate": "24/1", "nb_frames": "48"}
    completed = MagicMock(stdout=json.dumps({"streams": [stream], "format": {"duration": "2.0"}}))
    monkeypatch.setattr(alpha_module.run, "get_or_fetch_platform_executables_else_raise", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(alpha_module.subprocess, "run", MagicMock(return_value=completed))

    probed = node._probe_video(VIDEO_URL)

    assert probed is not None
    assert probed.displayed_size == (1920, 1080)


@pytest.mark.parametrize("error", [OSError(7, "Argument list too long"), RuntimeError("ffmpeg is not installed")])
def test_a_probe_that_cannot_run_leaves_the_video_to_the_proxy(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    node = _node()
    monkeypatch.setattr(alpha_module.run, "get_or_fetch_platform_executables_else_raise", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(alpha_module.subprocess, "run", MagicMock(side_effect=error))

    assert node._probe_video(VIDEO_URL) is None


@pytest.mark.asyncio
async def test_close_masks_are_not_mapped_to_frames_but_a_repeated_time_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # On a variable-frame-rate clip two times 0.01 s apart can be distinct frames, and the average rate
    # can't say, so they are sent as given.
    node = _mask_node(monkeypatch, ["{outputs}/m0.png", "{outputs}/m1.png"])
    node.status_component = MagicMock()
    node.set_parameter_value("mask_times", [1.0, 1.01])
    _serve_masks(monkeypatch, _mask_uri(1920, 1080), _mask_uri(1920, 1080))

    payload = await node._build_payload()

    assert [keyframe["time"] for keyframe in payload["keyframes"]] == [1.0, 1.01]
    node.status_component.clear_execution_status.assert_not_called()

    node.set_parameter_value("mask_times", [2.0, 2.0])
    with pytest.raises(NodeError, match="same time"):
        await node._build_payload()


# --- transparency, colour profiles and the inline video probe -----------------------------------------


def _png_with_16_bit_rgb_colour_key(width: int, height: int, key: tuple[int, int, int]) -> str:
    """A 16-bit RGB PNG with a transparent colour, built by hand: Pillow can't write one."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    row = b"\x00" + b"\xff\xff\xff\xfe\xff\xff" * width
    return base64.b64encode(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0))
        + chunk(b"tRNS", struct.pack(">HHH", *key))
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    ).decode()


def test_a_16_bit_greyscale_transparent_value_becomes_black_at_source_precision() -> None:
    image = Image.new("I;16", (4, 1))
    image.putdata([0, 300, 301, 65535])

    # 300 is the transparent value: it is black, and 301 (the same level as 300 once scaled to 8 bits) is not.
    assert _greyscale(_encoded(image, transparency=300)) == [0, 0, 1, 255]


def test_a_16_bit_rgb_png_with_a_transparent_colour_is_refused() -> None:
    # Pillow reads it at 8 bits, where the transparent white and an opaque near-white are the same pixel.
    with pytest.raises(NodeError, match="16-bit PNG with a transparent colour"):
        LTXVideoAlphaGen._greyscale_png(_png_with_16_bit_rgb_colour_key(2, 1, (65535, 65535, 65535)), "mask")


def test_a_colour_profile_is_not_carried_into_the_greyscale_mask() -> None:
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    source = _encoded(Image.new("RGB", (2, 2), "white"), icc_profile=profile)
    assert Image.open(io.BytesIO(base64.b64decode(source))).info.get("icc_profile")

    result = LTXVideoAlphaGen._greyscale_png(source, "mask")

    with Image.open(io.BytesIO(base64.b64decode(result))) as mask:
        assert mask.mode == "L"
        assert "icc_profile" not in mask.info


def test_an_inline_video_is_probed_from_a_temporary_file_that_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    seen: dict[str, Any] = {}
    stream = {"width": 1280, "height": 720, "avg_frame_rate": "24/1", "nb_frames": "48"}

    def fake_run(cmd: list[str], **_kwargs: Any) -> MagicMock:
        location = cmd[-1]
        seen["location"] = location
        seen["existed"] = os.path.exists(location)
        seen["content"] = open(location, "rb").read() if seen["existed"] else b""  # noqa: SIM115, PTH123
        return MagicMock(stdout=json.dumps({"streams": [stream], "format": {"duration": "2.0"}}))

    monkeypatch.setattr(alpha_module.run, "get_or_fetch_platform_executables_else_raise", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(alpha_module.subprocess, "run", fake_run)
    # Far over the 128 KB a single argument can hold on Linux.
    data_uri = "data:video/mp4;base64," + base64.b64encode(b"v" * 400_000).decode()

    probed = node._probe_video(data_uri)

    assert probed is not None
    assert not seen["location"].startswith("data:")
    assert seen["existed"]
    assert seen["content"] == b"v" * 400_000
    assert not os.path.exists(seen["location"])


def test_an_inline_video_too_large_to_probe_is_left_to_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    monkeypatch.setattr(alpha_module.run, "get_or_fetch_platform_executables_else_raise", lambda: ("ffmpeg", "ffprobe"))
    runner = MagicMock()
    monkeypatch.setattr(alpha_module.subprocess, "run", runner)
    monkeypatch.setattr(inline_video_probe, "MAX_INLINE_PROBE_BYTES", 10)

    assert node._probe_video("data:video/mp4;base64," + "A" * 11) is None
    runner.assert_not_called()


def _hand_built_greyscale_png(depth: int, pixels: list[int], key: int) -> str:
    """A greyscale PNG with a transparent value, built by hand to get a bit depth Pillow won't write."""
    width = len(pixels)
    bits = "".join(f"{pixel:0{depth}b}" for pixel in pixels).ljust(-(-width * depth // 8) * 8, "0")
    row = b"\x00" + int(bits, 2).to_bytes(len(bits) // 8, "big")

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    return base64.b64encode(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, 1, depth, 0, 0, 0, 0))
        + chunk(b"tRNS", struct.pack(">H", key))
        + chunk(b"IDAT", zlib.compress(row))
        + chunk(b"IEND", b"")
    ).decode()


def test_a_2_bit_greyscale_transparent_value_becomes_black() -> None:
    # Pillow reads 2-bit samples as 0, 85, 170 and 255 but keeps the transparent value as 2, so 170 stayed grey.
    encoded = _hand_built_greyscale_png(2, [0, 1, 2, 3], key=2)

    assert _greyscale(encoded) == [0, 85, 0, 255]


def test_a_4_bit_greyscale_transparent_value_becomes_black() -> None:
    encoded = _hand_built_greyscale_png(4, [0, 5, 15, 7], key=5)

    assert _greyscale(encoded) == [0, 0, 255, 119]


def test_a_1_bit_greyscale_transparent_value_becomes_black() -> None:
    encoded = _hand_built_greyscale_png(1, [0, 1, 1, 0], key=1)

    assert _greyscale(encoded) == [0, 0, 0, 0]
