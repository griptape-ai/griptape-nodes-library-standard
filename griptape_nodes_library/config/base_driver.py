from abc import abstractmethod
from collections.abc import Callable
from typing import Any

from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import DataNode
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.retained_mode.events.parameter_events import (
    GetConnectionsForParameterRequest,
    GetConnectionsForParameterResultSuccess,
)
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

from griptape_nodes_library.utils.node_error_utils import missing_secret_error
from griptape_nodes_library.utils.secret_utils import get_secret

NO_MODEL_MESSAGE = "No model is set. Pick one from the list or type a model id."


class BaseDriver(DataNode):
    """Base class for driver nodes that need to manage parameters and validate configuration.

    This class provides a foundation for driver nodes by offering utility methods
    for managing parameters, updating traits, and validating API keys.
    """

    # -----------------------------------------------------------------------------
    # Initialization
    # -----------------------------------------------------------------------------

    def __init__(self, **kwargs) -> None:
        """Initialize a BaseDriver instance.

        Args:
            kwargs (Any): Additional keyword arguments to initialize the base DataNode class.

        Example:
            driver = BaseDriver(name="ExampleDriver")
        """
        super().__init__(**kwargs)

        # Set by `_install_model_access` on subclasses whose model parameter is a
        # license-filtered dropdown; stays None on the ones offering free text or a
        # dynamically fetched list.
        self._model_access: ModelAccessComponent | None = None

        self.add_parameter(
            Parameter(
                name="driver",
                output_type="Any",
                default_value=None,
                tooltip="",
                allowed_modes={ParameterMode.OUTPUT},
                ui_options={"display_name": "model config"},
                # This will be a complex object that cannot serialize and could contain private keys; it needs to be assigned at runtime.
                serializable=False,
            )
        )

    # -----------------------------------------------------------------------------
    # Abstract Methods
    # -----------------------------------------------------------------------------
    # @abstractmethod TODO: https://github.com/griptape-ai/griptape-nodes/issues/872
    def _get_common_driver_args(self, params: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        """Gets common driver arguments from parameters.

        Subclasses should implement this method to extract and process
        arguments that are needed to instantiate their specific driver.

        Args:
            self: The instance of the driver class.
            params: Dictionary of parameter values.

        Returns:
            A dictionary of arguments to be passed to the driver constructor.
        """
        return {}

    @abstractmethod
    def process(self) -> None:
        """Abstract method to process the node's data and set output values.

        Subclasses must override this method to define how the driver is created
        and how outputs are populated.

        Example:
            def process(self):
                driver = MyRealDriver()
                self.parameter_output_values["driver"] = driver
        """
        msg = "Subclasses must implement the 'process' method."
        raise NotImplementedError(msg)

    # -----------------------------------------------------------------------------
    # Public API Methods
    # -----------------------------------------------------------------------------

    def params_to_sparse_dict(
        self,
        params: dict,
        kwargs: dict,
        param_name: str,
        target_name: str | None = None,
        transform: Callable | None = None,
    ) -> dict:
        """Add a parameter to kwargs if it exists in params, with optional transformation.

        Args:
            params (dict): Dictionary containing parameters
            kwargs (dict): Dictionary to add parameter to if it exists
            param_name (str): Name of the parameter to look for in params
            target_name (str, optional): Name to use in kwargs. If None, uses param_name
            transform (callable, optional): Function to transform the value

        Returns:
            dict: The updated kwargs dictionary
        """
        value = params.get(param_name)
        if value is not None:
            transformed_value = transform(value) if transform else value
            kwargs[target_name or param_name] = transformed_value
        return kwargs

    # -----------------------------------------------------------------------------
    # Internal Helper Methods
    # -----------------------------------------------------------------------------

    def _install_model_access(
        self,
        *,
        model_choices: list[str],
        default_model: str,
        param: str = "model",
        deprecated_values: dict[str, str] | None = None,
        allow_custom_values: bool = False,
    ) -> None:
        """Turn the named model parameter into a license-filtered dropdown.

        Stands in for `_update_option_choices` on driver nodes: the component owns
        the `Options` trait (so the parameter must not already carry one), adds an
        inline refresh button, marks the models the caller's license denies, and
        moves the stored value off a denied default. The declared default is still
        applied here, so the parameter reads the same as it did before adoption.

        Args:
            model_choices: The provider model ids the node offers, in dropdown order.
            default_model: The choice to select by default; must be in `model_choices`.
            param: Name of the parameter to decorate.
            deprecated_values: Legacy value -> canonical `model_choices` entry map,
                needed only when the parameter used to store something other than
                the provider's model id (an old display label, a catalog key).
            allow_custom_values: Offer `model_choices` as suggestions and accept any
                other model id the user types, checked against the license too.
                `deprecated_values` still replaces its keys, so map only ids the
                provider no longer serves.
        """
        if default_model not in model_choices:
            msg = f"Default model '{default_model}' is not one of the offered choices."
            raise ValueError(msg)
        parameter = self.get_parameter_by_name(param)
        if parameter is None:
            msg = f"Cannot install model access on '{type(self).__name__}': no '{param}' parameter."
            raise ValueError(msg)

        parameter.default_value = default_model
        self.set_parameter_value(param, default_model)
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=parameter,
            model_choices=model_choices,
            default_model=default_model,
            deprecated_values=deprecated_values,
            allow_custom_values=allow_custom_values,
        )

    def _get_selected_model_id(self) -> str:
        """The provider model id the model dropdown currently stores.

        The dropdown stores the provider's own id for the model, so a driver
        built from this node's parameters passes the stored value upstream as-is.
        Reading it through here keeps the parameter's name in one place.
        """
        if self._model_access is None:
            return ""
        return self._model_access.selected_value or ""

    def _is_model_blank(self) -> bool:
        """Whether the model dropdown stores no usable id, such as `None` from an upstream node."""
        model = None if self._model_access is None else self._model_access.selected_value
        return model is None or (isinstance(model, str) and not model.strip())

    def _is_model_connected(self) -> bool:
        """Whether something is connected to the model, so a blank one is still waiting on its value."""
        result = GriptapeNodes.handle_request(
            GetConnectionsForParameterRequest(parameter_name="model", node_name=self.name, broadcast_result=False)
        )
        return isinstance(result, GetConnectionsForParameterResultSuccess) and result.has_incoming_connections()

    def _raise_if_model_denied(self) -> None:
        """Fail closed rather than hand a downstream node a driver the license denies.

        Called at the top of `process` on nodes with a license-filtered dropdown;
        no-ops on the nodes that never installed one.
        """
        if self._model_access is not None:
            if self._is_model_blank():
                raise ValueError(NO_MODEL_MESSAGE)
            self._model_access.raise_if_selection_denied()

    def _validate_model_selection(self) -> list[Exception] | None:
        """The denial for the stored model selection, or its absence, as a validation failure.

        Returns `None` when the node never installed a license-filtered dropdown,
        or when its current selection is permitted. Asks the component for the
        denial rather than catching the one `raise_if_selection_denied` throws, so
        an unrelated `RuntimeError` from inside the component surfaces as the bug
        it is instead of being reported as a license denial.
        """
        if self._model_access is None:
            return None
        if self._is_model_blank():
            # `process` checks again, once a connected model has its value.
            return None if self._is_model_connected() else [ValueError(NO_MODEL_MESSAGE)]
        message = self._model_access.selection_denial_message()
        if message is None:
            return None
        return [RuntimeError(message)]

    def validate_before_workflow_run(self) -> list[Exception] | None:
        """Refuse a model the caller's license denies before the workflow starts.

        Covers the driver nodes that validate nothing else. Nodes that check their
        own credentials override this and reach the same denial through
        `_validate_api_key`, which reports it in place of any key error.
        """
        return self._validate_model_selection()

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        """Keep the model dropdown's denial badge in step with the selection."""
        if self._model_access is not None:
            self._model_access.on_value_set(parameter, value)
        return super().after_value_set(parameter, value)

    @staticmethod
    def _get_secret(api_key_env_var: str) -> str | None:
        return get_secret(api_key_env_var)

    def _display_api_key_message(
        self,
        service_name: str,
        api_key_env_var: str,
        api_key_url: str | None,
        *,
        credential_present: bool | None = None,
    ) -> None:
        """Checks if the API key exists in the node configuration, displays a message if not.

        This method checks if the API key for a specific service is present
        in the node's configuration. It returns True if the key exists and
        is not empty, otherwise returns False.

        Args:
            service_name: The name of the service in the node configuration.
            api_key_env_var: The name of the key variable within the service config.
            api_key_url: An optional URL for users to visit to obtain the key,
                         included in the error message if provided.
            credential_present: Overrides the `api_key_env_var` lookup when the
                service accepts a credential other than that secret. Griptape Cloud
                nodes pass the License-aware result so a license-only user is not
                shown a "requires an API key" warning for a node that works.

        Returns:
            bool: True if the API key exists and is not empty, False otherwise.
        """
        message_param = self.get_parameter_by_name("message")
        if message_param is not None:
            if credential_present is None:
                api_key = self._get_secret(api_key_env_var)
            else:
                api_key = credential_present
            msg = f"⚠️ This node requires an API key from {service_name}\nPlease visit {api_key_url} to obtain a valid key and update your settings."
            message_param.default_value = msg
            ui_options = message_param.ui_options
            if not api_key:
                ui_options["hide"] = False
            else:
                ui_options["hide"] = True
            message_param.ui_options = ui_options

    def _validate_api_key(
        self,
        service_name: str,
        api_key_env_var: str,
        api_key_url: str | None,
        *,
        resolved_credential: str | None = None,
        missing_credential_msg: str | None = None,
    ) -> list[Exception] | None:
        """Validates the presence and non-emptiness of a specific API key in config.

        Checks the node's configuration for the given key within the specified
        service. Returns a list containing an error if the key is missing or empty.

        Args:
            service_name: The name of the service in the node configuration.
            api_key_env_var: The name of the key variable within the service config.
            api_key_url: An optional URL for users to visit to obtain the key,
                     included in the error message if provided.
            resolved_credential: The already-resolved credential, for services that
                accept something other than the `api_key_env_var` secret. Griptape
                Cloud nodes pass the License-aware result, since a license-only user
                has no `GT_CLOUD_API_KEY` and must not be blocked. When omitted, the
                `api_key_env_var` secret is looked up as before.
            missing_credential_msg: Replaces the default "API Key (...) is missing"
                wording. Pass this whenever `resolved_credential` is supplied, so the
                message names the credentials the service actually accepts rather
                than pointing at one secret the user may not be meant to set.

        Returns:
            A list of exceptions if validation fails, otherwise None. A missing key is
            a NodeError linking to the secret in Settings and to `api_key_url`. A model the caller's license denies is reported on its
            own, in place of any key error.
        """
        # A denied model is a more fundamental blocker than a missing key: sending
        # someone off to obtain a key for a model they are not licensed to run wastes
        # their time. Report the denial and skip the key check entirely.
        model_denial = self._validate_model_selection()
        if model_denial is not None:
            return model_denial

        exceptions = []

        if resolved_credential is None:
            api_key = self._get_secret(api_key_env_var)
        else:
            api_key = resolved_credential
        if not api_key:
            exceptions.append(
                missing_secret_error(
                    api_key_env_var,
                    message=missing_credential_msg,
                    key_url=api_key_url,
                    key_url_label=f"Get a {service_name} API key",
                )
            )

        # Display a message to the user if the API key is missing or empty.
        self._display_api_key_message(
            service_name=service_name,
            api_key_env_var=api_key_env_var,
            api_key_url=api_key_url,
            credential_present=None if resolved_credential is None else bool(api_key),
        )

        return exceptions if exceptions else None
