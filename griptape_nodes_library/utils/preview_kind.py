"""Decides which viewer shows a value, shared by Display and the grid so both agree on every artifact type.

An artifact is classified by its class, or by the `type` of the dict it travels as. A path is classified by its
extension, using the formats the engine's artifact providers register, so a provider another library adds
(OpenEXR, for one) is picked up without an entry here. Image, Video and Audio are the engine's own providers.
A provider that makes previews and is not one of those three is shown as an image of its preview.
"""

import pathlib
from enum import StrEnum
from typing import Any, NamedTuple

from griptape.artifacts import AudioArtifact, ImageArtifact, ImageUrlArtifact
from griptape_nodes.retained_mode.events.artifact_events import (
    GetArtifactProviderDetailsRequest,
    GetArtifactProviderDetailsResultSuccess,
    ListArtifactProvidersRequest,
    ListArtifactProvidersResultSuccess,
)
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

from griptape_nodes_library.splat.splat_artifact import SplatUrlArtifact
from griptape_nodes_library.three_d.three_d_artifact import ThreeDArtifact, ThreeDUrlArtifact
from griptape_nodes_library.utils.audio_utils import is_audio_url_artifact
from griptape_nodes_library.utils.video_utils import is_video_url_artifact


class PreviewKind(StrEnum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    THREE_D = "3d"
    SPLAT = "splat"


class ProviderFormat(NamedTuple):
    provider: str
    kind: PreviewKind


# Used until the engine answers, and when it never does (a unit test, or a worker that can't be asked).
_FALLBACK_EXTENSIONS: dict[str, PreviewKind] = {
    **dict.fromkeys((".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"), PreviewKind.IMAGE),
    **dict.fromkeys((".mp4", ".webm", ".mov", ".avi", ".mkv"), PreviewKind.VIDEO),
    **dict.fromkeys((".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a"), PreviewKind.AUDIO),
}
# Formats no engine provider handles. These pick a viewer but have no preview to make.
_FILE_KINDS: dict[str, PreviewKind] = {
    **dict.fromkeys((".glb", ".gltf", ".obj", ".fbx", ".stl"), PreviewKind.THREE_D),
    **dict.fromkeys((".spz", ".splat", ".ksplat", ".ply"), PreviewKind.SPLAT),
}
_PROVIDER_KINDS = {"image": PreviewKind.IMAGE, "video": PreviewKind.VIDEO, "audio": PreviewKind.AUDIO}

# Artifacts that travel as a dict name their class in `type`.
_KINDS_BY_TYPE_NAME: dict[str, PreviewKind] = {
    "imageurlartifact": PreviewKind.IMAGE,
    "imageartifact": PreviewKind.IMAGE,
    "videourlartifact": PreviewKind.VIDEO,
    "videoartifact": PreviewKind.VIDEO,
    "audiourlartifact": PreviewKind.AUDIO,
    "audioartifact": PreviewKind.AUDIO,
    "threedurlartifact": PreviewKind.THREE_D,
    "threedartifact": PreviewKind.THREE_D,
    "gltfurlartifact": PreviewKind.THREE_D,
    "gltfartifact": PreviewKind.THREE_D,
    "splaturlartifact": PreviewKind.SPLAT,
    "splatartifact": PreviewKind.SPLAT,
}

# Extension to provider and kind, read from the engine once a read succeeds. Providers register at startup.
_provider_formats: dict[str, ProviderFormat] | None = None


def _load_provider_formats() -> dict[str, ProviderFormat]:
    global _provider_formats  # noqa: PLW0603
    if _provider_formats is not None:
        return _provider_formats
    listed = GriptapeNodes.handle_request(ListArtifactProvidersRequest())
    if not isinstance(listed, ListArtifactProvidersResultSuccess):
        return {}
    formats: dict[str, ProviderFormat] = {}
    for name in listed.friendly_names:
        details = GriptapeNodes.handle_request(GetArtifactProviderDetailsRequest(friendly_name=name))
        if not isinstance(details, GetArtifactProviderDetailsResultSuccess):
            continue
        kind = _PROVIDER_KINDS.get(name.lower())
        if kind is None:
            if not details.preview_formats:
                continue
            kind = PreviewKind.IMAGE
        for extension in details.supported_formats:
            formats.setdefault(f".{extension.lstrip('.').lower()}", ProviderFormat(name, kind))
    # An empty answer means the providers weren't registered yet, so ask again next time.
    if formats:
        _provider_formats = formats
    return formats


def provider_for_path(path: str) -> ProviderFormat | None:
    """The engine provider that handles the file at `path`, by extension, or None."""
    extension = pathlib.Path(path.split("?", 1)[0]).suffix.lower()
    if not extension:
        return None
    try:
        found = _load_provider_formats().get(extension)
    except Exception:  # noqa: BLE001
        # No engine to ask. The fallback table still knows the common formats.
        found = None
    if found is not None:
        return found
    kind = _FALLBACK_EXTENSIONS.get(extension)
    return ProviderFormat(kind.value.capitalize(), kind) if kind else None


def preview_kind(value: Any) -> PreviewKind | None:
    """The viewer for `value`: an artifact, the dict an artifact travels as, or a path. None means text or data."""
    if isinstance(value, dict):
        return _KINDS_BY_TYPE_NAME.get(str(value.get("type", "")).lower())
    if isinstance(value, (ImageUrlArtifact, ImageArtifact)):
        return PreviewKind.IMAGE
    if is_video_url_artifact(value):
        return PreviewKind.VIDEO
    if is_audio_url_artifact(value) or isinstance(value, AudioArtifact):
        return PreviewKind.AUDIO
    if isinstance(value, (ThreeDUrlArtifact, ThreeDArtifact)):
        return PreviewKind.THREE_D
    if isinstance(value, SplatUrlArtifact):
        return PreviewKind.SPLAT
    if isinstance(value, str):
        found = provider_for_path(value)
        if found:
            return found.kind
        return _FILE_KINDS.get(pathlib.Path(value.split("?", 1)[0]).suffix.lower())
    return None
