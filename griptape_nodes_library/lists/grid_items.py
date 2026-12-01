"""Turns list items into the entries the SelectFromGrid widget draws, shared by every node that shows a grid."""

import json
import pathlib
from collections.abc import Callable
from typing import Any

from griptape.artifacts import AudioArtifact, ImageArtifact, ImageUrlArtifact
from griptape_nodes.common.macro_parser import MacroSyntaxError, ParsedMacro
from griptape_nodes.files.file import File
from griptape_nodes.retained_mode.events.artifact_events import (
    GetPreviewForArtifactRequest,
    GetPreviewForArtifactResultSuccess,
)
from griptape_nodes.retained_mode.events.project_events import MacroPath
from griptape_nodes.retained_mode.events.static_file_events import (
    CreateStaticFileDownloadUrlFromPathRequest,
    CreateStaticFileDownloadUrlFromPathResultSuccess,
)
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

from griptape_nodes_library.utils.audio_utils import is_audio_url_artifact
from griptape_nodes_library.utils.macro_path_utils import resolve_to_macro_path
from griptape_nodes_library.utils.video_utils import is_video_url_artifact

# Used only when list items are plain strings — artifacts are detected by type, not extension.
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"})
_VIDEO_EXTENSIONS = frozenset({".mp4", ".webm", ".mov", ".avi", ".mkv"})
_AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a"})
_MEDIA_ITEM_TYPES = frozenset({"image", "video", "audio"})
# Browser URLs name this machine's engine port and preview cache, so they are kept out of saved state.
_URL_KEYS = frozenset({"url", "thumbnail", "full_url"})

# Thumbnails are resolved in chunks so the browser receives incremental updates
# rather than waiting for all items to be processed in one silent blocking pass.
_RESOLVE_CHUNK_SIZE = 100


def compact_text(item: Any) -> str:
    """Return `item` as one line of JSON, with each artifact shown as its path or URL instead of its repr."""

    def plain(node: Any) -> Any:
        if isinstance(node, list):
            return [plain(child) for child in node]
        if isinstance(node, dict):
            return {key: plain(child) for key, child in node.items()}
        value = getattr(node, "value", None)
        return value if isinstance(value, str) else node

    return json.dumps(plain(item), default=str)


class GridItemSerializer:
    """Mixin with the item serialization and URL resolution for the grid widget."""

    @staticmethod
    def _with_source(entry: dict[str, Any], item: Any) -> dict[str, Any]:
        """Tag a media grid entry with the input item's path in macro form, so saves stay portable.

        Upstream nodes often hand over absolute paths, so an in-project path is mapped
        back to its macro form (see _macro_source).
        """
        if entry.get("type") not in _MEDIA_ITEM_TYPES:
            return entry
        if isinstance(item, dict) and "value" in item:
            item = item["value"]
        source = item if isinstance(item, str) else getattr(item, "value", "")
        if not isinstance(source, str) or not source:
            return entry
        return {**entry, "source": GridItemSerializer._macro_source(source)}

    @staticmethod
    def _macro_source(path: str) -> str:
        """Return an in-project absolute path in macro form, and any other path as given."""
        if not path:
            return path
        try:
            return resolve_to_macro_path(path).resolved_path
        except Exception:
            return path

    async def _resolve_media_items_async(
        self,
        list_values: list[Any],
        widget_items: list[dict[str, Any]],
        publish: Callable[[list[dict[str, Any]]], None],
    ) -> None:
        """Replace image and video entries in `widget_items` with engine previews, in chunks.

        `publish` gets a copy of the entries after each chunk that changed, so the browser
        receives thumbnails incrementally.
        """
        for chunk_start in range(0, len(list_values), _RESOLVE_CHUNK_SIZE):
            chunk_end = min(chunk_start + _RESOLVE_CHUNK_SIZE, len(list_values))
            changed = False
            for i in range(chunk_start, chunk_end):
                item = list_values[i]
                if self._is_image_item(item):
                    widget_items[i] = self._with_source(await self._serialize_image_item_async(item), item)
                    changed = True
                elif self._is_video_item(item):
                    widget_items[i] = self._with_source(await self._serialize_video_item_async(item), item)
                    changed = True
            if changed:
                publish(list(widget_items))

    @staticmethod
    def _is_video_item(item: Any) -> bool:
        """Return True if the item will be rendered as a video cell."""
        if isinstance(item, dict) and "value" in item:
            return GridItemSerializer._is_video_item(item["value"])
        if is_video_url_artifact(item):
            return True
        if isinstance(item, str):
            return pathlib.Path(item).suffix.lower() in _VIDEO_EXTENSIONS
        return False

    @staticmethod
    def _is_image_item(item: Any) -> bool:
        """Return True if the item will be rendered as an image cell."""
        if isinstance(item, dict) and "value" in item:
            return GridItemSerializer._is_image_item(item["value"])
        if isinstance(item, (ImageUrlArtifact, ImageArtifact)):
            return True
        if isinstance(item, str):
            return pathlib.Path(item).suffix.lower() in _IMAGE_EXTENSIONS
        return False

    @staticmethod
    def _extract_media_label(item: Any) -> str:
        """Return the filename component of a media item's path or URL, or empty string."""
        if isinstance(item, str):
            return pathlib.Path(item).name
        # artifact.name is a generated hash by default — use value (the file path/URL) instead
        value = getattr(item, "value", "") or ""
        return pathlib.Path(str(value)).name if isinstance(value, str) and value else ""

    def _serialize_item_placeholder(self, item: Any) -> dict[str, Any]:
        """Return a lightweight placeholder for an item with no resolved URL.

        The JS widget renders a loading spinner for any image/video item whose
        url is absent, allowing the grid to appear immediately while Phase 2
        resolves thumbnails.
        """
        if isinstance(item, dict) and "value" in item:
            result = self._serialize_item_placeholder(item["value"])
            if "label" in item:
                result["label"] = str(item["label"])
            return result
        if isinstance(item, (ImageUrlArtifact, ImageArtifact)):
            label = self._extract_media_label(item)
            return {"type": "image", "url": "", **({"label": label} if label else {})}
        if is_video_url_artifact(item):
            label = self._extract_media_label(item)
            return {"type": "video", "url": "", **({"label": label} if label else {})}
        if is_audio_url_artifact(item) or isinstance(item, AudioArtifact):
            label = self._extract_media_label(item)
            return {"type": "audio", "url": "", **({"label": label} if label else {})}
        if isinstance(item, str):
            lower = item.lower()
            dot = lower.rfind(".")
            ext = lower[dot:] if dot != -1 else ""
            label = pathlib.Path(item).name if ext else ""
            if ext in _IMAGE_EXTENSIONS:
                return {"type": "image", "url": "", **({"label": label} if label else {})}
            if ext in _VIDEO_EXTENSIONS:
                return {"type": "video", "url": "", **({"label": label} if label else {})}
            if ext in _AUDIO_EXTENSIONS:
                return {"type": "audio", "url": "", **({"label": label} if label else {})}
            return {"type": "text", "value": item}
        if isinstance(item, dict):
            return {"type": "dict", "value": ""}
        if isinstance(item, list):
            return {"type": "text", "value": compact_text(item)}
        return {"type": "text", "value": str(item)}

    def _serialize_item(self, item: Any) -> dict[str, Any]:
        """Convert a non-image item to a JSON-serializable dict for the grid widget.

        Image items are handled asynchronously in aprocess via _serialize_image_item_async.
        """
        if isinstance(item, dict) and "value" in item:
            result = self._serialize_item(item["value"])
            if "label" in item:
                result["label"] = str(item["label"])
            return result

        if is_video_url_artifact(item):
            url = self._resolve_url_string(getattr(item, "value", ""))
            label = self._extract_media_label(item)
            return {"type": "video", "url": url, **({"label": label} if label else {})}

        if is_audio_url_artifact(item) or isinstance(item, AudioArtifact):
            url = self._resolve_url_string(getattr(item, "value", ""))
            label = self._extract_media_label(item)
            return {"type": "audio", "url": url, **({"label": label} if label else {})}

        if isinstance(item, str):
            lower = item.lower()
            dot = lower.rfind(".")
            ext = lower[dot:] if dot != -1 else ""
            label = pathlib.Path(item).name if ext else ""
            if ext in _VIDEO_EXTENSIONS:
                return {"type": "video", "url": self._resolve_url_string(item), **({"label": label} if label else {})}
            if ext in _AUDIO_EXTENSIONS:
                return {"type": "audio", "url": self._resolve_url_string(item), **({"label": label} if label else {})}
            if ext not in _IMAGE_EXTENSIONS:
                return {"type": "text", "value": item}

        if isinstance(item, dict):
            return {"type": "dict", "value": json.dumps(item, indent=2, default=str)}

        if isinstance(item, list):
            return {"type": "text", "value": compact_text(item)}

        return {"type": "text", "value": str(item)}

    def _serialize_item_sync(self, item: Any) -> dict[str, Any]:
        """Like _serialize_item but resolves image paths to a direct URL without preview generation.

        Gives instant feedback in Phase 1; aprocess replaces these with proper engine previews.
        """
        if isinstance(item, dict) and "value" in item:
            result = self._serialize_item_sync(item["value"])
            if "label" in item:
                result["label"] = str(item["label"])
            return result
        if isinstance(item, (ImageUrlArtifact, ImageArtifact)):
            path = getattr(item, "value", "")
            url = self._resolve_url_string(str(path))
            label = self._extract_media_label(item)
            return {"type": "image", "url": url, **({"label": label} if label else {})}
        if isinstance(item, str):
            ext = pathlib.Path(item).suffix.lower()
            label = pathlib.Path(item).name if ext else ""
            if ext in _IMAGE_EXTENSIONS:
                url = self._resolve_url_string(item)
                return {"type": "image", "url": url, **({"label": label} if label else {})}
        return self._serialize_item(item)

    async def _serialize_image_item_async(self, item: Any) -> dict[str, Any]:
        """Resolve an image item to a grid dict, generating a preview via the engine."""
        if isinstance(item, dict) and "value" in item:
            result = await self._serialize_image_item_async(item["value"])
            if "label" in item:
                result["label"] = str(item["label"])
            return result
        label = self._extract_media_label(item)
        path = item if isinstance(item, str) else getattr(item, "value", "")
        url = await self._resolve_image_url_async(str(path))
        # The grid shows the engine preview; the fullscreen viewer loads the original.
        full_url = self._resolve_url_string(str(path))
        return {
            "type": "image",
            "url": url,
            **({"full_url": full_url} if full_url.startswith(("http://", "https://")) and full_url != url else {}),
            **({"label": label} if label else {}),
        }

    async def _serialize_video_item_async(self, item: Any) -> dict[str, Any]:
        """Resolve a video item, adding an engine-generated thumbnail as the poster frame."""
        if isinstance(item, dict) and "value" in item:
            result = await self._serialize_video_item_async(item["value"])
            if "label" in item:
                result["label"] = str(item["label"])
            return result
        label = self._extract_media_label(item)
        path = item if isinstance(item, str) else getattr(item, "value", "")
        url = self._resolve_url_string(str(path))
        thumbnail = await self._resolve_preview_url_async(str(path), "Video")
        return {
            "type": "video",
            "url": url,
            **({"thumbnail": thumbnail} if thumbnail else {}),
            **({"label": label} if label else {}),
        }

    async def _resolve_preview_url_async(self, path: str, provider: str) -> str:
        """Ask the engine to generate (or load cached) preview for any artifact type, return a browser URL."""
        if not path or path.startswith(("http://", "https://")):
            return ""
        # Preview metadata records the request's macro template as its source path, so
        # hand the engine the original macro form when there is one. Resolving first
        # would bake this machine's absolute path into the project's preview sidecar,
        # making it non-portable. The engine resolves the macro itself.
        macro_path = None
        try:
            parsed = ParsedMacro(path)
        except MacroSyntaxError:
            parsed = None
        if parsed is not None and parsed.get_variables():
            macro_path = MacroPath(parsed, {})
        if macro_path is None:
            try:
                resolved = File(path).resolve()
            except Exception:
                resolved = path
            try:
                macro_path = MacroPath(ParsedMacro(resolved), {})
            except MacroSyntaxError:
                # A legal filename can carry an unbalanced brace ("photo{1.png"),
                # which fails macro parsing before AND after resolution. No
                # preview then; the caller falls back to a direct file URL.
                return ""
        try:
            result = await GriptapeNodes.ahandle_request(
                GetPreviewForArtifactRequest(
                    macro_path=macro_path,
                    artifact_provider_name=provider,
                )
            )
            if isinstance(result, GetPreviewForArtifactResultSuccess):
                preview_path = (
                    result.paths_to_preview
                    if isinstance(result.paths_to_preview, str)
                    else next(iter(result.paths_to_preview.values()))
                )
                url_result = GriptapeNodes.handle_request(
                    CreateStaticFileDownloadUrlFromPathRequest(file_path=preview_path)
                )
                if isinstance(url_result, CreateStaticFileDownloadUrlFromPathResultSuccess):
                    return url_result.url
        except Exception:
            pass
        return ""

    async def _resolve_image_url_async(self, path: str) -> str:
        """Resolve an image path to a browser URL via the engine's preview generator."""
        if not path:
            return ""
        if path.startswith(("http://", "https://")):
            return path
        url = await self._resolve_preview_url_async(path, "Image")
        if url:
            return url
        # Fallback: serve the original file directly without preview generation
        try:
            resolved = File(path).resolve()
        except Exception:
            resolved = path
        try:
            url_result = GriptapeNodes.handle_request(CreateStaticFileDownloadUrlFromPathRequest(file_path=resolved))
            if isinstance(url_result, CreateStaticFileDownloadUrlFromPathResultSuccess):
                return url_result.url
        except Exception:
            pass
        return path

    def _resolve_url_string(self, path: str) -> str:
        """Resolve a file path or macro:// URL to a browser-accessible HTTP URL."""
        if not path:
            return ""
        if path.startswith(("http://", "https://")):
            return path
        try:
            resolved = File(path).resolve()
        except Exception:
            resolved = path
        try:
            result = GriptapeNodes.handle_request(CreateStaticFileDownloadUrlFromPathRequest(file_path=resolved))
            if isinstance(result, CreateStaticFileDownloadUrlFromPathResultSuccess):
                return result.url
        except Exception:
            pass
        return path
