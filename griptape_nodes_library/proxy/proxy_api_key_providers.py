from __future__ import annotations

import json
from dataclasses import dataclass

__all__ = [
    "BYTEPLUS_MODELARK_ASSETS",
    "ProxyApiKeyProviderConfig",
    "ProxyAuthConfig",
    "ProxyKeyPairProviderConfig",
    "get_proxy_api_key_provider_config",
]


@dataclass(frozen=True)
class ProxyApiKeyProviderConfig:
    # `provider_id` is the canonical, stable key a permission policy gates on,
    # and the identifier the model catalog uses for this provider. Keep it
    # lowercase/snake_case and in sync with the catalog's provider keys.
    provider_id: str
    api_key_name: str
    provider_name: str
    api_key_url: str
    secret_label: str = "API key"
    parameter_display_name: str = "API Key Provider"

    @property
    def secret_names(self) -> tuple[str, ...]:
        return (self.api_key_name,)

    def auth_info(self, values: dict[str, str]) -> str:
        """The X-GTC-PROXY-AUTH-INFO header value: the API key itself."""
        return values[self.api_key_name]


@dataclass(frozen=True)
class ProxyKeyPairProviderConfig:
    """A BYOK provider authenticated with an access/secret key pair instead of one API key."""

    provider_id: str
    access_key_name: str
    secret_key_name: str
    provider_name: str
    api_key_url: str
    secret_label: str = "access key and secret key"
    parameter_display_name: str = "API Key Provider"

    @property
    def secret_names(self) -> tuple[str, ...]:
        return (self.access_key_name, self.secret_key_name)

    def auth_info(self, values: dict[str, str]) -> str:
        """The X-GTC-PROXY-AUTH-INFO header value: the pair as JSON, per the asset API contract."""
        return json.dumps({"access_key": values[self.access_key_name], "secret_key": values[self.secret_key_name]})


ProxyAuthConfig = ProxyApiKeyProviderConfig | ProxyKeyPairProviderConfig


BLACK_FOREST_LABS = ProxyApiKeyProviderConfig(
    provider_id="black_forest_labs",
    api_key_name="BFL_API_KEY",
    provider_name="BlackForest Labs",
    api_key_url="https://dashboard.bfl.ai/api/keys",
)
ELEVENLABS = ProxyApiKeyProviderConfig(
    provider_id="elevenlabs",
    api_key_name="ELEVENLABS_API_KEY",
    provider_name="ElevenLabs",
    api_key_url="https://elevenlabs.io/app/settings/api-keys",
)
GOOGLE = ProxyApiKeyProviderConfig(
    provider_id="google",
    api_key_name="GOOGLE_SERVICE_ACCOUNT_JSON",
    provider_name="Google Cloud",
    api_key_url="https://console.cloud.google.com/iam-admin/serviceaccounts",
    secret_label="service account JSON",
    parameter_display_name="Credentials Provider",
)
GROK = ProxyApiKeyProviderConfig(
    provider_id="xai",
    api_key_name="GROK_API_KEY",
    provider_name="xAI",
    api_key_url="https://console.x.ai",
)
DASHSCOPE = ProxyApiKeyProviderConfig(
    provider_id="dashscope",
    api_key_name="DASHSCOPE_API_KEY",
    provider_name="Alibaba Cloud Model Studio",
    api_key_url="https://bailian.console.aliyun.com/",
)
SEED = ProxyApiKeyProviderConfig(
    provider_id="bytedance_seed",
    api_key_name="SEED_API_KEY",
    provider_name="BytePlus ModelArk",
    api_key_url="https://console.byteplus.com/ark/region:ark+ap-southeast-1/apiKey",
)
# ModelArk private-asset routes (groups/library/create) are AK/SK-signed, not API-key
# authenticated, so BYOK asset access needs its own credential pair. provider_id has no
# catalog/policy entry today -- this config is not registered in _NODE_PROVIDER_CONFIGS,
# since the asset node isn't a GriptapeProxyNode / model-catalog node.
BYTEPLUS_MODELARK_ASSETS = ProxyKeyPairProviderConfig(
    provider_id="byteplus_ark_asset",
    access_key_name="BYTEPLUS_ACCESS_KEY",
    secret_key_name="BYTEPLUS_SECRET_KEY",
    provider_name="BytePlus ModelArk",
    # Unconfirmed: no documented BytePlus console path for an IAM AK/SK pair was found during
    # Phase 0. Flagged as an open item for the PR.
    api_key_url="https://console.byteplus.com/iam/keymanage/",
)
TOPAZ = ProxyApiKeyProviderConfig(
    provider_id="topaz",
    api_key_name="TOPAZ_API_KEY",
    provider_name="Topaz Labs",
    api_key_url="https://developer.topazlabs.com/",
)
RODIN = ProxyApiKeyProviderConfig(
    provider_id="hyper3d",
    api_key_name="RODIN_API_KEY",
    provider_name="Hyper3D Rodin",
    api_key_url="https://hyper3d.ai/",
)
LTX = ProxyApiKeyProviderConfig(
    provider_id="ltx",
    api_key_name="LTX_API_KEY",
    provider_name="LTX Studio",
    api_key_url="https://docs.ltx.video/welcome",
)
KLING = ProxyApiKeyProviderConfig(
    provider_id="kling",
    api_key_name="KLING_API_KEY",
    provider_name="Kling AI",
    api_key_url="https://app.klingai.com/global/dev",
)
MINIMAX = ProxyApiKeyProviderConfig(
    provider_id="minimax",
    api_key_name="MINIMAX_API_KEY",
    provider_name="MiniMax",
    api_key_url="https://minimax.io/",
)
OPENAI = ProxyApiKeyProviderConfig(
    provider_id="openai",
    api_key_name="OPENAI_API_KEY",
    provider_name="OpenAI",
    api_key_url="https://platform.openai.com/api-keys",
)
TYPESAFE = ProxyApiKeyProviderConfig(
    provider_id="typesafe",
    api_key_name="TYPESAFE_API_KEY",
    provider_name="TypeSafe",
    api_key_url="https://console.typesafe.ai/keys",
)
WORLD_LABS = ProxyApiKeyProviderConfig(
    provider_id="world_labs",
    api_key_name="WORLD_LABS_API_KEY",
    provider_name="World Labs",
    api_key_url="https://platform.worldlabs.ai/api-keys",
)
TRIPO = ProxyApiKeyProviderConfig(
    provider_id="tripo",
    api_key_name="TRIPO_API_KEY",
    provider_name="Tripo 3D",
    api_key_url="https://platform.tripo3d.ai/api-keys",
)

_NODE_PROVIDER_CONFIGS = {
    "ElevenLabsMusicGeneration": ELEVENLABS,
    "ElevenLabsSoundEffectGeneration": ELEVENLABS,
    "ElevenLabsTextToSpeechGeneration": ELEVENLABS,
    "Flux2ImageGeneration": BLACK_FOREST_LABS,
    "Flux3ImageGeneration": BLACK_FOREST_LABS,
    "Flux3VideoEdit": BLACK_FOREST_LABS,
    "Flux3VideoGeneration": BLACK_FOREST_LABS,
    "Flux3VideoUpscale": BLACK_FOREST_LABS,
    "FluxImageGeneration": BLACK_FOREST_LABS,
    "GeminiOmniFlashGeneration": GOOGLE,
    "GoogleImageGeneration": GOOGLE,
    "GrokImageEdit": GROK,
    "GrokImageGeneration": GROK,
    "GrokVideoEdit": GROK,
    "GrokVideoGeneration": GROK,
    "KlingImageToVideoGeneration": KLING,
    "KlingMotionControl": KLING,
    "KlingOmniVideoGeneration": KLING,
    "KlingTextToVideoGeneration": KLING,
    "KlingVideoExtension": KLING,
    "LTXAudioToVideoGeneration": LTX,
    "LTXImageToVideoGeneration": LTX,
    "LTXTextToVideoGeneration": LTX,
    "LTXVideoAlphaGen": LTX,
    "LTXVideoCompositing": LTX,
    "LTXVideoExtend": LTX,
    "LTXVideoReframe": LTX,
    "LTXVideoRetake": LTX,
    "LTXVideoShotEdit": LTX,
    "LTXVideoToVideoHDR": LTX,
    "LTXVideoUpscale": LTX,
    "MinimaxHailuoVideoGeneration": MINIMAX,
    "OmnihumanSubjectDetection": SEED,
    "OmnihumanSubjectRecognition": SEED,
    "OmnihumanVideoGeneration": SEED,
    "OpenAiImageGeneration": OPENAI,
    "QwenImageEdit": DASHSCOPE,
    "QwenImageGeneration": DASHSCOPE,
    "Rodin23DGeneration": RODIN,
    "SeedanceVideoGeneration": SEED,
    "Seedance20VideoGeneration": SEED,
    "Seedance25VideoGeneration": SEED,
    "SeedreamImageGeneration": SEED,
    "TopazImageEnhance": TOPAZ,
    "TopazVideoUpscale": TOPAZ,
    "JevAskYesNo": TYPESAFE,
    "JevPickOne": TYPESAFE,
    "JevRate": TYPESAFE,
    "JevAsk": TYPESAFE,
    "TranscribeAudio": OPENAI,
    "TripoImageTo3DGeneration": TRIPO,
    "TripoMultiviewTo3DGeneration": TRIPO,
    "TripoTextTo3DGeneration": TRIPO,
    "Veo3VideoGeneration": GOOGLE,
    "WanAnimateGeneration": DASHSCOPE,
    "WanImageGeneration": DASHSCOPE,
    "WanImageToVideoGeneration": DASHSCOPE,
    "WanReferenceToVideoGeneration": DASHSCOPE,
    "WanTextToVideoGeneration": DASHSCOPE,
    "WorldLabsWorldGeneration": WORLD_LABS,
}


def get_proxy_api_key_provider_config(node_class_name: str) -> ProxyApiKeyProviderConfig | None:
    return _NODE_PROVIDER_CONFIGS.get(node_class_name)
