from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import Any, ClassVar

from griptape.artifacts import ImageArtifact
from griptape.artifacts.image_url_artifact import ImageUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterGroup, ParameterList, ParameterMode
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.traits.options import Options
from griptape_nodes.utils.artifact_normalization import normalize_artifact_input, normalize_artifact_list

from griptape_nodes_library.media import prepare_media_data_uri
from griptape_nodes_library.proxy import ArtifactKind, GriptapeProxyNode
from griptape_nodes_library.utils.image_utils import shrink_image_to_size

logger = logging.getLogger("griptape_nodes")

__all__ = ["GoogleImageGeneration"]

# Maximum image counts for reference images
MAX_INPUT_IMAGES = 14
# Deprecated constants - kept for backwards compatibility
MAX_OBJECT_IMAGES = 6
MAX_HUMAN_IMAGES = 5

# Maximum image size in bytes (7MB)
MAX_IMAGE_SIZE_BYTES = 7 * 1024 * 1024

# Aspect ratios of the Flash image models, which add the 1:4, 4:1, 1:8 and 8:1 extremes.
EXTENDED_ASPECT_RATIOS = [
    "1:1",
    "1:4",
    "1:8",
    "2:3",
    "3:2",
    "3:4",
    "4:1",
    "4:3",
    "4:5",
    "5:4",
    "8:1",
    "9:16",
    "16:9",
    "21:9",
]

NANO_BANANA_3 = "gemini-nano-banana-3"
# The only levels Google documents for Nano Banana 3. It refuses "low".
THINKING_LEVELS = ["minimal", "medium", "high"]


class ImageTask(StrEnum):
    """What a Nano Banana 3 request asks for. Google takes layer decomposition and
    segmentation as prompts, not request fields."""

    GENERATE = "Generate"
    LAYERS = "Decompose into Layers"
    SEGMENT = "Segment Objects"


TASK_INSTRUCTIONS: dict[ImageTask, str] = {
    ImageTask.LAYERS: (
        "Decompose each input image into separate layers, one image per layer, ordered from "
        "back to front. With several input images, take them in the order given and finish one "
        "before starting the next. Name each layer in text, in the same order, and with several "
        "input images say which one it came from."
    ),
    ImageTask.SEGMENT: (
        "Segment the objects in each input image, returning each object as its own image. "
        "With several input images, take them in the order given and finish one before starting "
        "the next. Name each object in text, in the same order, and with several input images "
        "say which one it came from."
    ),
}


@dataclass
class _SavedImages:
    """The images saved from a generation, and why any are missing."""

    artifacts: list[ImageUrlArtifact] = field(default_factory=list)
    # Set when the artifact list itself could not be read, which is a different cause
    # from a generation that hosted no images.
    listing_error: str | None = None
    unretrieved: int = 0


class GoogleImageGeneration(GriptapeProxyNode):
    """Generate images using Google Gemini models via Griptape Cloud model proxy."""

    SERVICE_NAME = "Griptape"
    API_KEY_NAME = "GT_CLOUD_API_KEY"
    DEFAULT_MODEL: ClassVar[str] = "gemini-3-pro-image"
    MODEL_OPTIONS: ClassVar[list[str]] = [
        NANO_BANANA_3,
        "gemini-3-pro-image",
        "gemini-nano-banana-2.1",
        "gemini-3.1-flash-image",
    ]
    # Models served by Google's Interactions API rather than generateContent, which
    # also take a task, a transparent background and a thinking level.
    INTERACTIONS_MODELS: ClassVar[frozenset[str]] = frozenset({NANO_BANANA_3})
    # Models that can ground on Google Image Search as well as web search.
    IMAGE_SEARCH_MODELS: ClassVar[frozenset[str]] = frozenset({"gemini-nano-banana-2.1", "gemini-3.1-flash-image"})
    # Migrates values saved before this dropdown stored the provider's own model id
    # (friendly labels and catalog keys alike).
    LEGACY_MODEL_VALUES: ClassVar[dict[str, str]] = {
        "Nano Banana 2": "gemini-3.1-flash-image",
        "Nano Banana Pro": "gemini-3-pro-image",
        "gtc_gemini_3_1_flash_image": "gemini-3.1-flash-image",
        "gtc_gemini_3_pro_image": "gemini-3-pro-image",
        # Folded in from this node's own retired DEPRECATED_MODELS_TO_API_MODELS dict.
        "nano-banana-3-pro": "gemini-3-pro-image",
    }
    IMAGE_SIZE_OPTIONS: ClassVar[dict[str, list[str]]] = {
        NANO_BANANA_3: ["1K", "2K", "4K", "8K"],
        "gemini-3-pro-image": ["1K", "2K", "4K"],
        "gemini-nano-banana-2.1": ["1K", "2K", "4K"],
        "gemini-3.1-flash-image": ["512", "1K", "2K", "4K"],
    }
    ASPECT_RATIO_OPTIONS: ClassVar[dict[str, list[str]]] = {
        NANO_BANANA_3: EXTENDED_ASPECT_RATIOS,
        "gemini-3-pro-image": ["1:1", "3:2", "2:3", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"],
        "gemini-nano-banana-2.1": EXTENDED_ASPECT_RATIOS,
        "gemini-3.1-flash-image": EXTENDED_ASPECT_RATIOS,
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category = "API Nodes"
        self.description = "Generate images using Google Gemini models via Griptape Cloud model proxy"

        # Model ID
        model_param = ParameterString(
            name="model",
            default_value=self.DEFAULT_MODEL,
            tooltip="Model id to call via proxy. Nano Banana 3 adds 8K, transparent backgrounds, and tasks that split an image into layers or objects.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            ui_options={
                "display_name": "Model",
            },
        )
        self.add_parameter(model_param)
        # License-policy dropdown: the component adds Options + refresh Button traits and
        # marks the models the license denies; the proxy base refuses a denied selection.
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=model_param,
            model_choices=self.MODEL_OPTIONS,
            default_model=self.DEFAULT_MODEL,
            deprecated_values=self.LEGACY_MODEL_VALUES,
        )

        # Prompt
        self.add_parameter(
            ParameterString(
                name="prompt",
                default_value="",
                tooltip="Text prompt for image generation",
                multiline=True,
                placeholder_text="Enter prompt...",
                allow_output=False,
            )
        )

        self.add_parameter(
            ParameterString(
                name="task",
                default_value=ImageTask.GENERATE,
                tooltip=(
                    "Nano Banana 3 only. Generate or edit an image, split each input image into "
                    "layers, or return each of its objects as a separate image. Layers and objects "
                    "need an image in 'Input Images' and come back on a transparent background, "
                    "in 'All Images', named in 'Result Details'."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(ImageTask))},
                hide=True,
            )
        )

        # Input images (optional, max 14)
        self.add_parameter(
            ParameterList(
                name="input_images",
                item_converters=[
                    partial(normalize_artifact_input, artifact_type=ImageUrlArtifact, accepted_types=(ImageArtifact,))
                ],
                input_types=[
                    "ImageUrlArtifact",
                    "ImageArtifact",
                    "str",
                    "list",
                    "list[ImageArtifact]",
                    "list[ImageUrlArtifact]",
                ],
                default_value=[],
                tooltip="Reference images to edit or combine. Required for 'Decompose into Layers' and 'Segment Objects'.",
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Input Images", "expander": True, "hide_property": True},
                max_items=MAX_INPUT_IMAGES,
            )
        )

        # Object images (deprecated, hidden - use input_images instead)
        self.add_parameter(
            ParameterList(
                name="object_images",
                input_types=["ImageUrlArtifact", "ImageArtifact"],
                default_value=[],
                tooltip="Deprecated: Use input_images instead",
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Object Images", "expander": True},
                max_items=MAX_OBJECT_IMAGES,
                hide=True,
            )
        )

        # Human images (deprecated, hidden - use input_images instead)
        self.add_parameter(
            ParameterList(
                name="human_images",
                input_types=["ImageUrlArtifact", "ImageArtifact"],
                default_value=[],
                tooltip="Deprecated: Use input_images instead",
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Human Images", "expander": True},
                max_items=MAX_HUMAN_IMAGES,
                hide=True,
            )
        )

        # Aspect ratio
        self.add_parameter(
            ParameterString(
                name="aspect_ratio",
                default_value="16:9",
                tooltip="Aspect ratio for generated images",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=self.ASPECT_RATIO_OPTIONS[self.DEFAULT_MODEL])},
            )
        )
        # Image size (resolution)
        self.add_parameter(
            ParameterString(
                name="image_size",
                default_value="1K",
                tooltip="Image size/resolution for generated images",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=self.IMAGE_SIZE_OPTIONS[self.DEFAULT_MODEL])},
            )
        )
        self.add_parameter(
            ParameterBool(
                name="transparent_background",
                default_value=False,
                tooltip="Generate PNG images with a transparent background (Nano Banana 3 only)",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                hide=True,
            )
        )

        with ParameterGroup(name="Generation Settings", ui_options={"collapsed": True}) as generation_settings_group:
            ParameterBool(
                name="auto_image_resize",
                default_value=True,
                tooltip=f"If disabled, raises an error when input images exceed the {MAX_IMAGE_SIZE_BYTES / (1024 * 1024)}MB limit. If enabled, oversized images are best-effort scaled to fit within the {MAX_IMAGE_SIZE_BYTES / (1024 * 1024)}MB limit.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

            ParameterFloat(
                name="temperature",
                tooltip="Temperature for controlling generation randomness (0.0-2.0)",
                default_value=1.0,
                slider=True,
                min_val=0.0,
                max_val=2.0,
                step=0.1,
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

            ParameterFloat(
                name="top_p",
                tooltip="Top-p nucleus sampling (0.0-1.0)",
                default_value=0.95,
                slider=True,
                min_val=0.0,
                max_val=1.0,
                step=0.05,
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

            ParameterString(
                name="thinking_level",
                default_value="medium",
                tooltip="How much the model reasons before generating. Higher levels take longer (Nano Banana 3 only).",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=THINKING_LEVELS)},
                hide=True,
            )

            ParameterBool(
                name="use_google_search",
                default_value=False,
                tooltip="Enable Google Search to ground the model's responses",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

            ParameterBool(
                name="use_google_image_search",
                default_value=False,
                tooltip="Enable grounding with Google Image Search (Nano Banana 2.1 and Nano Banana 2 only)",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                hide=True,
            )

        self.add_node_element(generation_settings_group)
        # OUTPUTS
        self.add_parameter(
            ParameterDict(
                name="provider_response",
                tooltip="Verbatim response from API (final result)",
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterImage(
                name="image",
                tooltip="First generated image as artifact",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                ui_options={"pulse_on_run": True},
            )
        )

        self.add_parameter(
            Parameter(
                name="all_images",
                output_type="list[ImageUrlArtifact]",
                type="list[ImageUrlArtifact]",
                tooltip="All generated images",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                hide=True,
                ui_options={"pulse_on_run": True},
            )
        )

        self.add_parameter(
            ParameterString(
                name="text",
                tooltip="Text output from the model response",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                multiline=True,
                placeholder_text="Text output will appear here.",
                settable=False,
                hide=True,
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename="google_image.jpeg",
        )
        self._output_file.add_parameter()

        # Create status parameters for success/failure tracking
        self._create_status_parameters(
            result_details_tooltip="Details about the image generation result or any errors",
            result_details_placeholder="Generation status and details will appear here.",
            parameter_group_initially_collapsed=True,
        )

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)

        if parameter.name == "model" and value in self.IMAGE_SIZE_OPTIONS:
            # Update image_size choices for the selected model
            new_sizes = self.IMAGE_SIZE_OPTIONS[value]
            current_size = self.get_parameter_value("image_size")
            # A size the new model lacks moves to 1K, not the list's first entry, which is 512
            # on Nano Banana 2 and would turn an 8K request into the smallest one.
            fallback_size = "1K" if "1K" in new_sizes else new_sizes[0]
            default_size = current_size if current_size in new_sizes else fallback_size
            self._update_option_choices("image_size", new_sizes, default_size)

            # Update aspect_ratio choices for the selected model
            new_ratios = self.ASPECT_RATIO_OPTIONS[value]
            current_ratio = self.get_parameter_value("aspect_ratio")
            default_ratio = current_ratio if current_ratio in new_ratios else "16:9"
            self._update_option_choices("aspect_ratio", new_ratios, default_ratio)

            if value in self.IMAGE_SEARCH_MODELS:
                self.show_parameter_by_name("use_google_image_search")
            else:
                self.hide_parameter_by_name("use_google_image_search")

            interactions_parameters = ["task", "transparent_background", "thinking_level"]
            if value in self.INTERACTIONS_MODELS:
                self.show_parameter_by_name(interactions_parameters)
            else:
                self.hide_parameter_by_name(interactions_parameters)

        # Layers and objects come back as several images, so show 'all_images'. It isn't hidden
        # again on Generate, so a connected output doesn't vanish.
        if parameter.name in ("model", "task") and self._selected_task() != ImageTask.GENERATE:
            self.show_parameter_by_name("all_images")

    def validate_before_node_run(self) -> list[Exception] | None:
        exceptions = super().validate_before_node_run() or []
        task = self._selected_task()
        prompt = self.get_parameter_value("prompt")
        if not prompt and task == ImageTask.GENERATE:
            exceptions.append(ValueError("'Prompt' is empty. Describe the image you want."))

        # Get all image lists
        input_images = self.get_parameter_list_value("input_images") or []
        object_images = self.get_parameter_list_value("object_images") or []
        human_images = self.get_parameter_list_value("human_images") or []

        # Validate combined image count does not exceed maximum
        total_images = len(input_images) + len(object_images) + len(human_images)
        if not total_images and task != ImageTask.GENERATE:
            exceptions.append(ValueError(f"'{task}' needs an image. Connect one to 'Input Images'."))
        if total_images > MAX_INPUT_IMAGES:
            msg = (
                f"{total_images} input images are connected and the limit is {MAX_INPUT_IMAGES}. "
                "Remove some from 'Input Images'."
            )
            exceptions.append(ValueError(msg))

        return exceptions or None

    async def _process_generation(self) -> None:
        await super()._process_generation()

    def _selected_task(self) -> ImageTask:
        """The task to run: always Generate on a model that takes no task."""
        if self._get_selected_model_id() not in self.INTERACTIONS_MODELS:
            return ImageTask.GENERATE
        return ImageTask(self.get_parameter_value("task") or ImageTask.GENERATE)

    async def _get_parameters(self) -> dict[str, Any]:
        """Build the request payload matching Gemini API structure."""
        prompt = self.get_parameter_value("prompt")
        aspect_ratio = self.get_parameter_value("aspect_ratio")
        image_size = self.get_parameter_value("image_size")
        temperature = self.get_parameter_value("temperature")
        top_p = self.get_parameter_value("top_p")
        use_google_search = self.get_parameter_value("use_google_search")
        use_google_image_search = self.get_parameter_value("use_google_image_search")
        auto_image_resize = self.get_parameter_value("auto_image_resize")

        # Get all image lists and combine them
        input_images = self.get_parameter_list_value("input_images") or []
        object_images = self.get_parameter_list_value("object_images") or []
        human_images = self.get_parameter_list_value("human_images") or []

        # Normalize string paths to ImageUrlArtifact during processing
        # (handles cases where values come from connections and bypass after_value_set)
        input_images = normalize_artifact_list(input_images, ImageUrlArtifact, accepted_types=(ImageArtifact,))
        object_images = normalize_artifact_list(object_images, ImageUrlArtifact, accepted_types=(ImageArtifact,))
        human_images = normalize_artifact_list(human_images, ImageUrlArtifact, accepted_types=(ImageArtifact,))

        all_images = input_images + object_images + human_images

        encoded_images = []
        for img in all_images:
            try:
                result = await self._process_input_image(img, auto_image_resize=auto_image_resize)
            except ValueError as e:
                self._set_safe_defaults()
                self._set_status_results(was_successful=False, result_details=str(e))
                raise
            if result:
                encoded_images.append(result)

        if self._get_selected_model_id() in self.INTERACTIONS_MODELS:
            return self._interactions_payload(prompt, encoded_images)

        # Build contents array with prompt and optional images
        parts = []

        # Add prompt first
        if prompt:
            # Explicitly instruct the model to return generated images.
            parts.append({"text": f"Generate the following image(s): {prompt}"})

        for mime_type, image_data in encoded_images:
            parts.append({"inlineData": {"mimeType": mime_type, "data": image_data}})

        payload = {
            "model": self._get_selected_model_id(),
            "contents": [{"parts": parts}],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"],
                "temperature": temperature,
                "topP": top_p,
                "imageConfig": {"aspectRatio": aspect_ratio, "imageSize": image_size},
            },
        }

        # Add Google Search / Google Image Search tools if enabled. Image search is hidden, not
        # cleared, on a model without it, so a value left on from another model is ignored.
        if use_google_image_search and self._get_selected_model_id() in self.IMAGE_SEARCH_MODELS:
            search_types: dict[str, Any] = {"imageSearch": {}}
            if use_google_search:
                search_types["webSearch"] = {}
            payload["tools"] = [{"google_search": {"searchTypes": search_types}}]
        elif use_google_search:
            payload["tools"] = [{"google_search": {}}]

        return payload

    def _interactions_payload(self, prompt: str, encoded_images: list[tuple[str, str]]) -> dict[str, Any]:
        """Build the request for a model served by Google's Interactions API."""
        task = self._selected_task()
        match task:
            case ImageTask.GENERATE:
                instruction = f"Generate the following image(s): {prompt}"
            case ImageTask.LAYERS | ImageTask.SEGMENT:
                instruction = TASK_INSTRUCTIONS[task]
                if prompt:
                    instruction += f" {prompt}"
            case _:
                msg = f"Unknown task: {task!r}"
                raise ValueError(msg)

        model_input: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
        model_input.extend(
            {"type": "image", "mime_type": mime_type, "data": image_data} for mime_type, image_data in encoded_images
        )

        image_format: dict[str, Any] = {"type": "image", "image_size": self.get_parameter_value("image_size")}
        # Layers and objects keep the input image's aspect ratio so they stack back over it.
        if task == ImageTask.GENERATE:
            image_format["aspect_ratio"] = self.get_parameter_value("aspect_ratio")
        if self.get_parameter_value("transparent_background") or task != ImageTask.GENERATE:
            image_format["mime_type"] = "image/png"
            image_format["background"] = "transparent"

        payload: dict[str, Any] = {
            "model": self._get_selected_model_id(),
            "input": model_input,
            # Text alongside the images carries the model's commentary, and the layer or object names.
            "response_format": [{"type": "text"}, image_format],
            "generation_config": {
                "temperature": self.get_parameter_value("temperature"),
                "top_p": self.get_parameter_value("top_p"),
                "thinking_level": self.get_parameter_value("thinking_level"),
            },
        }
        if self.get_parameter_value("use_google_search"):
            payload["tools"] = [{"type": "google_search"}]
        return payload

    async def _build_payload(self) -> dict[str, Any]:
        return await self._get_parameters()

    async def _parse_result(self, result_json: dict[str, Any], generation_id: str) -> None:
        await self._handle_response(result_json, generation_id)

    async def _handle_response(self, response_json: dict[str, Any] | None, generation_id: str) -> None:
        """Parse Gemini API response structure for text; images come from hosted artifacts."""
        if not response_json:
            self._set_safe_defaults()
            self._set_status_results(
                was_successful=False,
                result_details="The provider returned an empty response.",
            )
            return

        if "steps" in response_json:
            text_outputs = self._interaction_text(response_json)
            saved = await self._save_images(generation_id)
            self._store_results(saved, text_outputs)
            return

        candidates = response_json.get("candidates", [])
        if not candidates:
            # An Interactions response with no steps lands here too, so name what it lacked.
            expected = "steps" if self._get_selected_model_id() in self.INTERACTIONS_MODELS else "candidates"
            self._set_safe_defaults()
            self._set_status_results(
                was_successful=False,
                result_details=f"The provider's response contained no {expected}.",
            )
            return

        text_outputs = []
        for candidate in candidates:
            self._process_candidate(candidate, text_outputs)

        saved = await self._save_images(generation_id)
        self._store_results(saved, text_outputs)

    def _interaction_text(self, response_json: dict[str, Any]) -> list[str]:
        """Collect the text in an Interactions response's model output. Thought steps are skipped."""
        text_outputs = []
        for step in response_json.get("steps") or []:
            if not isinstance(step, dict) or step.get("type") != "model_output":
                continue
            for item in step.get("content") or []:
                if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                    text_outputs.append(item["text"])
        return text_outputs

    def _process_candidate(self, candidate: dict[str, Any], text_outputs: list[str]) -> None:
        """Collect a candidate's text parts. Image parts are read from hosted artifacts."""
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            if "text" in part:
                text_outputs.append(part["text"])

    async def _save_images(self, generation_id: str) -> _SavedImages:
        """Save every hosted image, in provider order.

        Keeps the three ways this can come back short apart, since they are three
        different causes for a user to chase: the list could not be read, the
        generation hosted nothing, or the bytes could not be downloaded.
        """
        try:
            hosted = [a for a in await self._hosted_artifacts(generation_id) if a.kind == ArtifactKind.IMAGE]
        except Exception as e:
            logger.warning("%s hosted images could not be listed: %s", self.name, e)
            return _SavedImages(artifacts=[], listing_error=str(e))

        image_artifacts = []
        unretrieved = 0
        for position in range(len(hosted)):
            try:
                image_bytes = await self._load_generated_media(
                    generation_id, kind=ArtifactKind.IMAGE, position=position
                )
                dest = self._output_file.build_file()
                saved = await dest.awrite_bytes(image_bytes)
            except Exception as e:
                logger.warning("%s failed to save image %s: %s", self.name, position, e)
                unretrieved += 1
                continue
            image_artifacts.append(ImageUrlArtifact(value=saved.location, name=saved.name))
            logger.info("%s saved image %s", self.name, saved.name)

        return _SavedImages(artifacts=image_artifacts, unretrieved=unretrieved)

    def _store_results(self, saved: _SavedImages, text_outputs: list[str]) -> None:
        """Store image and text results and set status."""
        self.parameter_output_values["text"] = "\n".join(text_outputs) if text_outputs else ""

        if saved.artifacts:
            self.parameter_output_values["all_images"] = saved.artifacts
            self.parameter_output_values["image"] = saved.artifacts[0]
            count = len(saved.artifacts)
            details = f"{self.name} generated {count} image{'s' if count > 1 else ''} successfully."
            if saved.unretrieved:
                details += f" {saved.unretrieved} image(s) could not be retrieved."
            if text_outputs:
                details += "\n\nModel commentary:\n" + "\n".join(text_outputs)
            self._set_status_results(was_successful=True, result_details=details)
        else:
            self.parameter_output_values["image"] = None
            self.parameter_output_values["all_images"] = []
            if saved.listing_error:
                details = f"The generation finished, but its images could not be listed: {saved.listing_error}"
            elif saved.unretrieved:
                details = "The generation finished, but the image(s) could not be retrieved."
            else:
                details = "The generation finished, but no images were hosted."
            if text_outputs:
                details += "\n\nModel text output:\n" + "\n".join(text_outputs)
            self._set_status_results(was_successful=False, result_details=details)

    def _extract_error_message(self, response_json: dict[str, Any] | None) -> str:
        if not response_json:
            return ""

        parsed_provider_response = self._parse_provider_response(response_json.get("provider_response"))
        provider_error_msg = self._format_provider_error(parsed_provider_response)
        if provider_error_msg:
            return provider_error_msg

        top_level_error = response_json.get("error")
        if top_level_error:
            return self._format_top_level_error(top_level_error)

        return super()._extract_error_message(response_json)

    def _parse_provider_response(self, provider_response: Any) -> dict[str, Any] | None:
        """Parse provider_response if it's a JSON string."""
        if isinstance(provider_response, str):
            try:
                return json.loads(provider_response)
            except Exception:
                return None
        if isinstance(provider_response, dict):
            return provider_response
        return None

    def _format_provider_error(self, parsed_provider_response: dict[str, Any] | None) -> str:
        """The provider's own error message from its parsed response, or "" if there is none."""
        if not parsed_provider_response:
            return ""

        provider_error = parsed_provider_response.get("error")
        if not provider_error:
            return ""

        if isinstance(provider_error, dict):
            return str(provider_error.get("message") or "")
        return str(provider_error)

    def _format_top_level_error(self, top_level_error: Any) -> str:
        """The message from the top-level error field, or "" if it has none."""
        if isinstance(top_level_error, dict):
            return str(top_level_error.get("message") or top_level_error.get("error") or "")
        return str(top_level_error)

    def _set_safe_defaults(self) -> None:
        self.parameter_output_values["image"] = None
        self.parameter_output_values["all_images"] = []
        self.parameter_output_values["text"] = ""

    def _handle_payload_build_error(self, e: Exception) -> None:
        if isinstance(e, ValueError):
            self._set_safe_defaults()
            self._set_status_results(was_successful=False, result_details=str(e))
            self._handle_failure_exception(e)
            return

        super()._handle_payload_build_error(e)

    def _handle_api_key_validation_error(self, e: ValueError) -> None:
        self._set_safe_defaults()
        self._set_status_results(was_successful=False, result_details=str(e))
        self._handle_failure_exception(e)

    async def _process_input_image(self, image_input: Any, *, auto_image_resize: bool = True) -> tuple[str, str] | None:
        """Process input image and convert to base64 with mime type.

        Args:
            image_input: The image input to process
            auto_image_resize: If False, raises ValueError for oversized images instead of auto-resizing

        Returns:
            Tuple of (mime_type, base64_data) or None if processing fails

        Raises:
            ValueError: If auto_image_resize is False and the image exceeds the size limit
        """
        data_uri = await prepare_media_data_uri(image_input, kind="image", node_name=self.name)
        if not data_uri:
            return None

        # Run CPU-bound base64 decode + PIL image resizing in a thread pool
        # to avoid blocking the event loop for large images.
        return await asyncio.to_thread(
            self._extract_mime_and_base64_from_data_uri, data_uri, auto_image_resize=auto_image_resize
        )

    def _extract_mime_and_base64_from_data_uri(
        self, data_uri: str, *, auto_image_resize: bool = True
    ) -> tuple[str, str] | None:
        """Extract mime type and base64 data from data URI.

        Args:
            data_uri: The data URI string to extract from
            auto_image_resize: If False, raises ValueError for oversized images instead of auto-resizing

        Returns:
            Tuple of (mime_type, base64_data) or None if extraction fails

        Raises:
            ValueError: If auto_image_resize is False and the image exceeds the size limit
        """
        if not data_uri.startswith("data:image/"):
            return None

        parts = data_uri.split(",", 1)
        if len(parts) < 1:
            return None

        mime_part = parts[0]
        if "image/" not in mime_part:
            return None

        mime_type = self._parse_mime_type_from_header(mime_part)
        if not mime_type:
            return None

        base64_data = parts[1] if len(parts) > 1 else ""
        if not base64_data:
            return None

        return self._validate_image_size(base64_data, mime_type, auto_image_resize=auto_image_resize)

    def _parse_mime_type_from_header(self, mime_part: str) -> str | None:
        """Parse mime type from data URI header.

        Args:
            mime_part: Header part of data URI (e.g., "data:image/png;base64")

        Returns:
            Mime type string or None if parsing fails
        """
        try:
            return mime_part.split(":")[1].split(";")[0]
        except IndexError:
            return None

    def _validate_image_size(
        self, base64_data: str, mime_type: str, *, auto_image_resize: bool = True
    ) -> tuple[str, str] | None:
        """Validate image size and optionally shrink if too large.

        Args:
            base64_data: Base64 encoded image data
            mime_type: Original MIME type of the image
            auto_image_resize: If False, raises ValueError for oversized images instead of auto-resizing

        Returns:
            Tuple of (mime_type, base64_data) - possibly shrunk, or None if decode fails

        Raises:
            ValueError: If auto_image_resize is False and the image exceeds the size limit
        """
        try:
            image_bytes = base64.b64decode(base64_data)
        except Exception as e:
            msg = f"{self.name} failed to decode image: {e}"
            logger.warning(msg)
            return None

        image_size = len(image_bytes)
        if image_size <= MAX_IMAGE_SIZE_BYTES:
            return (mime_type, base64_data)

        size_mb = image_size / (1024 * 1024)
        max_mb = MAX_IMAGE_SIZE_BYTES / (1024 * 1024)

        if not auto_image_resize:
            msg = (
                f"An input image is {size_mb:.2f}MB and the limit is {max_mb:.0f}MB. "
                "Turn on 'Auto Image Resize' or use a smaller image."
            )
            raise ValueError(msg)

        # Try to shrink the image
        logger.info("%s image is %.2fMB, attempting to shrink...", self.name, size_mb)
        shrunk_bytes = shrink_image_to_size(image_bytes, MAX_IMAGE_SIZE_BYTES, self.name)

        if len(shrunk_bytes) <= MAX_IMAGE_SIZE_BYTES:
            # Successfully shrunk - encode back to base64 with new WEBP mime type
            new_base64 = base64.b64encode(shrunk_bytes).decode("utf-8")
            return ("image/webp", new_base64)

        # Couldn't shrink enough, return original
        logger.warning("%s could not shrink image below %.0fMB limit, using original", self.name, max_mb)
        return (mime_type, base64_data)
