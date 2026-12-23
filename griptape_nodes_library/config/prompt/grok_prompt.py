from griptape_nodes_library.config.prompt.base_prompt import TOP_P_TOOLTIP, BasePrompt
from griptape_nodes_library.llm.model_config import ModelProvider

# --- Constants ---

SERVICE = "Grok"
API_KEY_URL = "https://console.x.ai"
API_KEY_ENV_VAR = "GROK_API_KEY"
MODEL_CHOICES = [
    "grok-4.7",
    "grok-4.6",
    "grok-4.5",
    "grok-4.3",
    "grok-4.20-0309-reasoning",
    "grok-4.20-0309-non-reasoning",
]
DEFAULT_MODEL = MODEL_CHOICES[0]

# Migrates saved display labels, catalog keys, and ids of models the provider has shut down.
LEGACY_MODEL_VALUES = {
    "Grok 2 Vision": "grok-4.3",
    "Grok 3 Beta": "grok-4.3",
    "Grok 3 Fast Beta": "grok-4.3",
    "Grok 3 Mini Beta": "grok-4.3",
    "Grok 3 Mini Fast Beta": "grok-4.3",
    "xai_grok_2_vision_1212": "grok-4.3",
    "xai_grok_3_beta": "grok-4.3",
    "xai_grok_3_fast_beta": "grok-4.3",
    "xai_grok_3_mini_beta": "grok-4.3",
    "xai_grok_3_mini_fast_beta": "grok-4.3",
    # Retired models, mapped to the one xAI redirects Grok 3 to
    "grok-3-beta": "grok-4.3",
    "grok-3-fast-beta": "grok-4.3",
    "grok-3-mini-beta": "grok-4.3",
    "grok-3-mini-fast-beta": "grok-4.3",
    "grok-2-vision-1212": "grok-4.3",
}


class GrokPrompt(BasePrompt):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self._install_model_access(
            model_choices=MODEL_CHOICES,
            default_model=DEFAULT_MODEL,
            deprecated_values=LEGACY_MODEL_VALUES,
            allow_custom_values=True,
        )

        # Remove `top_k` parameter as it's not used by Grok.
        self.remove_parameter_element_by_name("seed")
        self.remove_parameter_element_by_name("top_k")

        self._replace_param_by_name(
            param_name="min_p", new_param_name="top_p", tooltip=TOP_P_TOOLTIP, default_value=0.9
        )

    def process(self) -> None:
        self._raise_if_model_denied()

        config = self._build_model_config(
            ModelProvider.GROK,
            self._get_selected_model_id(),
            api_key_secret=API_KEY_ENV_VAR,
        )
        self.parameter_output_values["prompt_model_config"] = config

    def validate_before_workflow_run(self) -> list[Exception] | None:
        return self._validate_api_key(
            service_name=SERVICE,
            api_key_env_var=API_KEY_ENV_VAR,
            api_key_url=API_KEY_URL,
        )
