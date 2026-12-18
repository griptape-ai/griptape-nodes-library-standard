"""A private asset the provider rejects has to tell the user why, and what to do next."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from griptape_nodes.exe_types.core_types import NodeError

from griptape_nodes_library.video.seedance_2_5_video_generation import Seedance25VideoGeneration
from griptape_nodes_library.video.seedance_common import provider_asset_failure

ASSET_ID = "provider-asset-id"
LABEL = "reference image 2"
MODERATION_DETAIL = {
    "error": "invalid input",
    "details": {
        "Code": "InputImageSensitiveContentDetected.PolicyViolation",
        "Message": "The request failed because the input image may be related to copyright restrictions. "
        "Request ID: 2025abc",
    },
}


def test_a_moderation_rejection_says_to_use_a_different_input() -> None:
    msg, fields = provider_asset_failure(ASSET_ID, "FAILED", MODERATION_DETAIL, label=LABEL)

    assert msg == (
        "The provider's content moderation rejected reference image 2: The request failed because the "
        "input image may be related to copyright restrictions. Running again with the same image will fail "
        "the same way; use a different image."
    )
    assert fields == {
        "status": "FAILED",
        "error_code": "InputImageSensitiveContentDetected.PolicyViolation",
        "request_id": "2025abc",
    }


@pytest.mark.parametrize("spelling", ["Request ID", "Request id", "request id"])
def test_the_request_id_is_read_in_any_case(spelling: str) -> None:
    detail = {"details": {"Code": "InvalidParameter", "Message": f"Image is too small. {spelling}: 2025abc"}}

    msg, fields = provider_asset_failure(ASSET_ID, "FAILED", detail, label=LABEL)

    assert msg == f"The provider could not register {LABEL} (private asset {ASSET_ID}): Image is too small."
    assert fields["request_id"] == "2025abc"


def test_a_moderation_rejection_names_the_media_kind() -> None:
    detail = {"error": "invalid input", "details": {"Code": "InputVideoSensitiveContentDetected"}}

    msg, fields = provider_asset_failure(ASSET_ID, "FAILED", detail, label="reference video 1")

    assert msg == (
        "The provider's content moderation rejected reference video 1. "
        "Running again with the same video will fail the same way; use a different video."
    )
    assert fields["error_code"] == "InputVideoSensitiveContentDetected"


def test_another_provider_error_object_shows_its_message() -> None:
    detail = {"error": "invalid input", "details": {"Code": "InvalidParameter", "Message": "Image is too small."}}

    msg, fields = provider_asset_failure(ASSET_ID, "FAILED", detail, label=LABEL)

    assert msg == f"The provider could not register {LABEL} (private asset {ASSET_ID}): Image is too small."
    assert fields == {"status": "FAILED", "error_code": "InvalidParameter"}


def test_a_string_detail_is_shown_as_is() -> None:
    detail = {"error": "invalid input", "details": "Pixel count must be between 409600 and 2086876."}

    msg, fields = provider_asset_failure(ASSET_ID, "FAILED", detail, label=LABEL)

    assert msg == (
        f"The provider could not register {LABEL} (private asset {ASSET_ID}): "
        "Pixel count must be between 409600 and 2086876."
    )
    assert fields == {"status": "FAILED"}


def test_a_withheld_detail_falls_back_to_the_error_label() -> None:
    msg, _ = provider_asset_failure(ASSET_ID, "FAILED", {"error": "provider processing failed"}, label=LABEL)

    assert msg == f"The provider could not register {LABEL} (private asset {ASSET_ID}): provider processing failed."


def test_no_detail_says_the_provider_gave_no_reason() -> None:
    msg, fields = provider_asset_failure(ASSET_ID, "DELETED", None, label=LABEL)

    assert msg == f"Private asset {ASSET_ID} for {LABEL} ended as DELETED and the provider gave no reason."
    assert fields == {"status": "DELETED"}


class FailedAssetResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {"provider_asset_id": ASSET_ID, "status": "FAILED", "status_detail": MODERATION_DETAIL}


class FailedAssetClient:
    async def __aenter__(self) -> FailedAssetClient:
        return self

    async def __aexit__(self, *_exc_info: Any) -> None:
        return None

    async def get(self, url: str, headers: dict[str, str], timeout: int) -> FailedAssetResponse:  # noqa: ARG002
        return FailedAssetResponse()


@pytest.mark.asyncio
async def test_the_poll_raises_the_moderation_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "AsyncClient", FailedAssetClient)
    node = Seedance25VideoGeneration(name="Seedance25")

    with pytest.raises(NodeError) as raised:
        await node._poll_provider_asset(ASSET_ID, {"Authorization": "Bearer key"}, label=LABEL)

    assert str(raised.value).startswith("The provider's content moderation rejected reference image 2")
    assert raised.value.fields["error_code"] == "InputImageSensitiveContentDetected.PolicyViolation"
    assert raised.value.fields["request_id"] == "2025abc"
