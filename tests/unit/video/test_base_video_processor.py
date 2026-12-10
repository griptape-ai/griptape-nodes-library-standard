from __future__ import annotations

import json
import subprocess

import pytest
from griptape_nodes.retained_mode.events.artifact_events import (
    CheckArtifactReadPermissionRequest,
    CheckArtifactReadPermissionResultFailure,
    CheckArtifactReadPermissionResultSuccess,
)
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from griptape_nodes.retained_mode.managers.authorization_checkpoint import CheckpointDenial, CheckpointFailure

from griptape_nodes_library.video.base_video_processor import BaseVideoProcessor


class _StubVideoProcessor(BaseVideoProcessor):
    """Minimal concrete subclass so the base class's read-permission gate can be tested without a real ffmpeg pipeline."""

    def _setup_custom_parameters(self) -> None:
        pass

    def _get_processing_description(self) -> str:
        return "stub processing"

    def _build_ffmpeg_command(self, input_url: str, output_path: str, input_frame_rate: float, **kwargs) -> list[str]:  # noqa: ARG002
        return []


def _stub_handle_request(monkeypatch: pytest.MonkeyPatch, result: object) -> list[CheckArtifactReadPermissionRequest]:
    """Replace ``GriptapeNodes.handle_request`` and capture the requests it was sent."""
    sent: list[CheckArtifactReadPermissionRequest] = []

    def fake_handle_request(request: CheckArtifactReadPermissionRequest) -> object:
        sent.append(request)
        return result

    monkeypatch.setattr(GriptapeNodes, "handle_request", staticmethod(fake_handle_request))
    return sent


def test_check_read_codec_permission_allows_when_no_denial(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _stub_handle_request(
        monkeypatch,
        CheckArtifactReadPermissionResultSuccess(denial=None, result_details="Read allowed for 'input.mp4'."),
    )
    node = _StubVideoProcessor(name="Stub")

    node._check_read_codec_permission("/tmp/input.mp4")

    assert sent == [CheckArtifactReadPermissionRequest(source_path="/tmp/input.mp4")]


def test_check_read_codec_permission_raises_on_denial(monkeypatch: pytest.MonkeyPatch) -> None:
    denial = CheckpointDenial(failures=(CheckpointFailure(detail="Codec not permitted by license policy."),))
    _stub_handle_request(
        monkeypatch,
        CheckArtifactReadPermissionResultSuccess(denial=denial, result_details="Read denied."),
    )
    node = _StubVideoProcessor(name="Stub")

    with pytest.raises(ValueError, match="Codec not permitted by license policy"):
        node._check_read_codec_permission("/tmp/input.mp4")


def test_check_read_codec_permission_raises_when_permission_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_handle_request(
        monkeypatch,
        CheckArtifactReadPermissionResultFailure(result_details="Attempted to check read permission. Failed."),
    )
    node = _StubVideoProcessor(name="Stub")

    with pytest.raises(ValueError, match="video codec permission check failed"):
        node._check_read_codec_permission("/tmp/input.mp4")


def _stub_ffprobe(monkeypatch: pytest.MonkeyPatch, stream: dict[str, object]) -> None:
    """Make ``subprocess.run`` return ffprobe JSON describing a single video stream."""
    stdout = json.dumps({"streams": [stream]})
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    )


_LANDSCAPE_STREAM = {"width": 640, "height": 360, "r_frame_rate": "30/1", "duration": "2.0"}


@pytest.mark.parametrize(
    ("rotation_fields", "expected_size"),
    [
        ({}, (640, 360)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": 90}]}, (360, 640)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}]}, (360, 640)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": 180}]}, (640, 360)),
        ({"tags": {"rotate": "270"}}, (360, 640)),
        ({"tags": {"rotate": "not-a-number"}}, (640, 360)),
    ],
)
def test_detect_video_properties_reports_the_displayed_size(
    monkeypatch: pytest.MonkeyPatch, rotation_fields: dict[str, object], expected_size: tuple[int, int]
) -> None:
    _stub_ffprobe(monkeypatch, {**_LANDSCAPE_STREAM, **rotation_fields})
    node = _StubVideoProcessor(name="Stub")

    _, size, _ = node._detect_video_properties("/tmp/input.mp4", "ffprobe")

    assert size == expected_size
