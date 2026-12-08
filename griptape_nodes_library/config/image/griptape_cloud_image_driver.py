from griptape_nodes.exe_types.core_types import Parameter
from griptape_nodes.traits.options import Options

from griptape_nodes_library.config.image.base_image_driver import BaseImageDriver
from griptape_nodes_library.llm.image_generation import ImageGenerationConfig, ImageProvider
from griptape_nodes_library.utils.cloud_credential_utils import (
    missing_credential_message,
    resolve_cloud_api_key,
)

# --- Constants ---

SERVICE = "Griptape"
API_KEY_URL = "https://cloud.griptape.ai/configuration/api-keys"
API_KEY_ENV_VAR = "GT_CLOUD_API_KEY"
MODEL_CHOICES = ["gpt-image-2"]
DEFAULT_MODEL = MODEL_CHOICES[0]
AVAILABLE_SIZES = ["1024x1024", "1536x1024", "1024x1536"]
DEFAULT_SIZE = AVAILABLE_SIZES[0]

# Migrates values saved before the dropdown stored the provider's own model id. DALL-E 3 and
# GPT Image 1 Mini and 1.5 are retired, so saved workflows that used them land on GPT Image 2.
LEGACY_MODEL_VALUES = {
    "GPT Image 1 Mini": "gpt-image-2",
    "GPT Image 1.5": "gpt-image-2",
    "gtc_gpt_image_1_5": "gpt-image-2",
    "gtc_gpt_image_1_mini": "gpt-image-2",
    "gpt-image-1-mini": "gpt-image-2",
    "gpt-image-1.5": "gpt-image-2",
    "dall-e-3": "gpt-image-2",
}


class GriptapeCloudImage(BaseImageDriver):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self._install_model_access(
            model_choices=MODEL_CHOICES, default_model=DEFAULT_MODEL, deprecated_values=LEGACY_MODEL_VALUES
        )

        self._update_option_choices(param="image_size", choices=AVAILABLE_SIZES, default=str(DEFAULT_SIZE))

        self.add_parameter(
            Parameter(
                name="quality",
                type="str",
                default_value="medium",
                tooltip="Select the quality for image generation.",
                traits={Options(choices=["low", "medium", "high"])},
            )
        )

    def process(self) -> None:
        # A model the license denies must not reach a downstream node as a driver.
        self._raise_if_model_denied()

        self.parameter_output_values["image_model_config"] = ImageGenerationConfig(
            provider=ImageProvider.GRIPTAPE_CLOUD,
            model=self._get_selected_model_id(),
            image_size=self.get_parameter_value("image_size"),
            quality=self.get_parameter_value("quality"),
        )

    def validate_before_workflow_run(self) -> list[Exception] | None:
        return self._validate_api_key(
            service_name=SERVICE,
            api_key_env_var=API_KEY_ENV_VAR,
            api_key_url=API_KEY_URL,
            # Griptape Cloud accepts a License as well as an API key; a license-only
            # user has no GT_CLOUD_API_KEY, so resolve both before deciding.
            resolved_credential=resolve_cloud_api_key(),
            missing_credential_msg=missing_credential_message("configure the Griptape Cloud image driver"),
        )
