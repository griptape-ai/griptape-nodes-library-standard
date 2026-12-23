from griptape_nodes_library.config.prompt.base_prompt import TOP_P_TOOLTIP, BasePrompt
from griptape_nodes_library.llm.model_config import ModelProvider

# --- Constants ---

SERVICE = "Nvidia"
BASE_URL = "https://integrate.api.nvidia.com/v1"
API_KEY_URL = "https://build.nvidia.com/settings/api-keys"
API_KEY_ENV_VAR = "NVIDIA_API_KEY"
MODEL_CHOICES = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "moonshotai/kimi-k3.1-pro",
    "minimaxai/minimax-m3.1-flash",
    "z-ai/glm-5.3-flash",
    "qwen/qwen4-35b-a3b",
    "stepfun-ai/step-5-preview",
    "google/gemma-3-12b-it",
    "google/gemma-3-4b-it",
]
DEFAULT_MODEL = MODEL_CHOICES[0]

# Migrates saved display labels, catalog keys, and ids of models the provider has shut down.
LEGACY_MODEL_VALUES = {
    "DeepSeek V3.1": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "GPT-OSS 120B": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "GPT-OSS 20B": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "Gemma 3 1B IT": "google/gemma-3-4b-it",
    "Kimi K2 Instruct": "moonshotai/kimi-k3.1-pro",
    "Llama 3 8B Instruct": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "Llama 3.1 Nemotron Nano VL 8B v1": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "Llama 3.2 11B Vision Instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "Llama 3.2 90B Vision Instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "Llama 3.3 Nemotron Super 49B v1.5": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "Llama 4 Maverick 17B 128E Instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "Llama 4 Scout 17B 16E Instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "Magistral Small 2506": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "Nemotron Nano 9B v2": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "Teuken 7B Instruct Commercial v0.4": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nim_deepseek_v3_1": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nim_gemma_3_1b_it": "google/gemma-3-4b-it",
    "nim_gpt_oss_120b": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nim_gpt_oss_20b": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nim_kimi_k2_instruct": "moonshotai/kimi-k3.1-pro",
    "nim_llama3_8b_instruct": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nim_llama_3_1_nemotron_nano_vl_8b_v1": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nim_llama_3_2_11b_vision_instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nim_llama_3_2_90b_vision_instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nim_llama_3_3_nemotron_super_49b_v1_5": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nim_llama_4_maverick_17b_128e_instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nim_llama_4_scout_17b_16e_instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nim_magistral_small_2506": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nim_nemotron_nano_9b_v2": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nim_teuken_7b_instruct_commercial_v0_4": "nvidia/nemotron-3.5-lightning-30b-a3b",
    # Models NVIDIA no longer serves
    "deepseek-ai/deepseek-v3.1": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "google/gemma-3-1b-it": "google/gemma-3-4b-it",
    "meta/llama-4-maverick-17b-128e-instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "meta/llama-4-scout-17b-16e-instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "meta/llama-3.2-11b-vision-instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "meta/llama-3.2-90b-vision-instruct": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "meta/llama3-8b-instruct": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/llama-3.3-nemotron-super-49b-v1.5": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/llama-3.1-nemotron-nano-vl-8b-v1": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nvidia-nemotron-nano-9b-v2": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "openai/gpt-oss-20b": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "openai/gpt-oss-120b": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "opengpt-x/teuken-7b-instruct-commercial-v0.4": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "moonshotai/kimi-k2-instruct": "moonshotai/kimi-k3.1-pro",
    "mistralai/magistral-small-2506": "nvidia/nemotron-3.5-lightning-30b-a3b",
}


class NimPrompt(BasePrompt):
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
            ModelProvider.NIM,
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
