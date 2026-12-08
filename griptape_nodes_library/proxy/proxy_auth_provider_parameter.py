from __future__ import annotations

from typing import Any

from griptape_nodes.exe_types.core_types import Parameter, ParameterMessage
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.traits.button import Button

from griptape_nodes_library.proxy.proxy_api_key_providers import ProxyAuthConfig
from griptape_nodes_library.utils.node_error_utils import missing_secret_error, missing_secret_message
from griptape_nodes_library.utils.secret_utils import get_secret

__all__ = ["ProxyAuthProviderParameter", "resolve_auth_info"]


def resolve_auth_info(config: ProxyAuthConfig, *, off_label: str = "Griptape") -> str:
    """Read every secret `config` needs and return its X-GTC-PROXY-AUTH-INFO header value.

    The one place that reads a BYOK provider's secrets and raises on a missing one, so the
    parameter's own resolution and a caller resolving the same config directly (e.g. Seedance's
    asset registration, which has no toggle of its own) share one error path.

    Raises:
        MissingSecretError: naming the first unset secret, with a link to Settings and to
            `config.api_key_url`.
    """
    values: dict[str, str] = {}
    for secret_name in config.secret_names:
        secret_value = get_secret(secret_name)
        if not secret_value:
            msg = (
                f"{missing_secret_message(secret_name)} Or switch "
                f"{config.parameter_display_name} to {off_label} to use Griptape's key."
            )
            raise missing_secret_error(
                secret_name,
                message=msg,
                key_url=config.api_key_url,
                key_url_label=f"Get a {config.provider_name} {config.secret_label}",
            )
        values[secret_name] = secret_value
    return config.auth_info(values)


class ProxyAuthProviderParameter:
    def __init__(
        self,
        *,
        node: Any,
        provider_config: ProxyAuthConfig,
        parameter_name: str = "api_key_provider",
        on_label: str = "Customer",
        off_label: str = "Griptape",
    ) -> None:
        self._node = node
        self._provider_config = provider_config
        self.parameter_name = parameter_name
        self.on_label = on_label
        self.off_label = off_label
        self.message_name = f"{parameter_name}_message"

    @property
    def provider_id(self) -> str:
        return self._provider_config.provider_id

    def add_parameters(self) -> None:
        settings_link = f"#settings-secrets?filter={self._provider_config.secret_names[0]}"
        secret_names = " and ".join(self._provider_config.secret_names)
        self._node.add_parameter(
            ParameterBool(
                name=self.parameter_name,
                default_value=False,
                tooltip=f"Use your own {self._provider_config.secret_label.lower()} instead of the default one",
                allow_input=False,
                allow_output=False,
                on_label=self.on_label,
                off_label=self.off_label,
                ui_options={"display_name": self._provider_config.parameter_display_name},
                traits={
                    Button(
                        icon="key",
                        tooltip="Open secrets settings",
                        button_link=settings_link,
                    )
                },
            )
        )
        self._node.add_node_element(
            ParameterMessage(
                name=self.message_name,
                variant="info",
                title=f"{self._provider_config.provider_name} {self._provider_config.secret_label}",
                value=(
                    f"To use your own {self._provider_config.provider_name} "
                    f"{self._provider_config.secret_label}, visit:\n{self._provider_config.api_key_url}\n"
                    f"to obtain a valid credential.\n\n"
                    f"Then set {secret_names} in "
                    f"[Settings → Secrets]({settings_link})."
                ),
                button_link=settings_link,
                button_text="Open Secrets",
                button_icon="key",
                markdown=True,
                hide=True,
            )
        )

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        if parameter.name != self.parameter_name:
            return

        if value:
            if not self._all_secrets_set():
                self._node.show_message_by_name(self.message_name)
        else:
            self._node.hide_message_by_name(self.message_name)

    def is_user_auth_enabled(self) -> bool:
        return bool(self._node.get_parameter_value(self.parameter_name) or False)

    def is_user_api_enabled(self) -> bool:
        return self.is_user_auth_enabled()

    def get_user_auth_info(self) -> str | None:
        if not self.is_user_auth_enabled():
            return None
        return resolve_auth_info(self._provider_config, off_label=self.off_label)

    def _all_secrets_set(self) -> bool:
        return all(self._check_secret_set(secret_name) for secret_name in self._provider_config.secret_names)

    def _check_secret_set(self, secret_name: str) -> bool:
        secret_value = get_secret(secret_name, error_on_missing=False)
        if secret_value is None:
            return False
        if isinstance(secret_value, str):
            return bool(secret_value.strip())
        return bool(secret_value)
