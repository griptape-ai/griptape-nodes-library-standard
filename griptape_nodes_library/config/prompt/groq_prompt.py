from griptape_nodes_library.config.prompt.base_prompt import TOP_P_TOOLTIP, BasePrompt
from griptape_nodes_library.llm.model_config import ModelProvider

# --- Constants ---

SERVICE = "Groq"
BASE_URL = "https://api.groq.com/openai/v1"
API_KEY_URL = "https://console.groq.com/keys"
API_KEY_ENV_VAR = "GROQ_API_KEY"
MODEL_CHOICES = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-safeguard-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
DEFAULT_MODEL = MODEL_CHOICES[0]

# Migrates saved display labels, catalog keys, and ids of models the provider has shut down.
LEGACY_MODEL_VALUES = {
    "Allam 2 7B": "openai/gpt-oss-20b",
    "DeepSeek R1 Distill Llama 70B": "openai/gpt-oss-120b",
    "Gemma 2 9B IT": "openai/gpt-oss-20b",
    "Llama 3 70B 8192": "openai/gpt-oss-120b",
    "Llama 3 8B 8192": "openai/gpt-oss-20b",
    "Llama 3.1 8B Instant": "llama-3.1-8b-instant",
    "Llama 3.3 70B Versatile": "llama-3.3-70b-versatile",
    "Llama 4 Maverick 17B 128E Instruct": "qwen/qwen3.8-27b",
    "Llama 4 Scout 17B 16E Instruct": "qwen/qwen3.8-27b",
    "Llama Guard 4 12B": "openai/gpt-oss-safeguard-20b",
    "groq_allam_2_7b": "openai/gpt-oss-20b",
    "groq_deepseek_r1_distill_llama_70b": "openai/gpt-oss-120b",
    "groq_gemma2_9b_it": "openai/gpt-oss-20b",
    "groq_llama3_70b_8192": "openai/gpt-oss-120b",
    "groq_llama3_8b_8192": "openai/gpt-oss-20b",
    "groq_llama_3_1_8b_instant": "llama-3.1-8b-instant",
    "groq_llama_3_3_70b_versatile": "llama-3.3-70b-versatile",
    "groq_llama_4_maverick_17b_128e_instruct": "qwen/qwen3.8-27b",
    "groq_llama_4_scout_17b_16e_instruct": "qwen/qwen3.8-27b",
    "groq_llama_guard_4_12b": "openai/gpt-oss-safeguard-20b",
    # Models Groq shut down. Llama 4 read images, so it moves to the listed model that does.
    "allam-2-7b": "openai/gpt-oss-20b",
    "deepseek-r1-distill-llama-70b": "openai/gpt-oss-120b",
    "gemma2-9b-it": "openai/gpt-oss-20b",
    "llama3-70b-8192": "openai/gpt-oss-120b",
    "llama3-8b-8192": "openai/gpt-oss-20b",
    "meta-llama/llama-4-maverick-17b-128e-instruct": "qwen/qwen3.8-27b",
    "meta-llama/llama-4-scout-17b-16e-instruct": "qwen/qwen3.8-27b",
    "meta-llama/llama-guard-4-12b": "openai/gpt-oss-safeguard-20b",
}


class GroqPrompt(BasePrompt):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self._install_model_access(
            model_choices=MODEL_CHOICES,
            default_model=DEFAULT_MODEL,
            deprecated_values=LEGACY_MODEL_VALUES,
            allow_custom_values=True,
        )

        self.remove_parameter_element_by_name("seed")

        self.remove_parameter_element_by_name("top_k")

        self._replace_param_by_name(
            param_name="min_p", new_param_name="top_p", tooltip=TOP_P_TOOLTIP, default_value=0.9
        )

    def process(self) -> None:
        self._raise_if_model_denied()

        config = self._build_model_config(
            ModelProvider.GROQ,
            self._get_selected_model_id(),
            api_key_secret=API_KEY_ENV_VAR,
            base_url=BASE_URL,
        )
        self.parameter_output_values["prompt_model_config"] = config

    def validate_before_workflow_run(self) -> list[Exception] | None:
        return self._validate_api_key(
            service_name=SERVICE,
            api_key_env_var=API_KEY_ENV_VAR,
            api_key_url=API_KEY_URL,
        )
