import math
import random
import re
from typing import Any

from asteval import Interpreter  # type: ignore[reportMissingImports]
from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import ControlNode
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.traits.options import Options

from griptape_nodes_library.utils.connection_utils import remove_incompatible_outgoing_connections

# All 26 letters of the alphabet for variable names
ALPHABET = "abcdefghijklmnopqrstuvwxyz"

# Constants for variable count limits
DEFAULT_NUM_VARIABLES = 2
MIN_NUM_VARIABLES = 1
MAX_NUM_VARIABLES = 26

# Private Use Area code points stand in for function and constant names during preprocessing.
# They are neither letters nor digits, so the implicit multiplication rules can't split them.
PLACEHOLDER_BASE = 0xE000

# Constants for precision limits
DEFAULT_PRECISION = 6
MIN_PRECISION = 0
MAX_PRECISION = 15


class MathExpression(ControlNode):
    """MathExpression Node that evaluates mathematical expressions with variable inputs.

    Extends ControlNode to support control flow, enabling use in For loops
    and other control flow constructs.
    """

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)

        # Add expression input parameter
        self.add_parameter(
            ParameterString(
                name="expression",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                default_value="a + b",
                tooltip="Mathematical expression to evaluate (e.g., 'a + b * c', 'sin(a) + cos(b)')",
                multiline=False,
                placeholder_text="Enter expression (e.g., a + b * c)",
            )
        )

        # Add number of variables parameter with slider
        self.add_parameter(
            ParameterInt(
                name="num_variables",
                tooltip=f"Number of variables available ({MIN_NUM_VARIABLES}-{MAX_NUM_VARIABLES}, one for each letter a-z)",
                default_value=DEFAULT_NUM_VARIABLES,
                allowed_modes={ParameterMode.PROPERTY},
                slider=True,
                min_val=MIN_NUM_VARIABLES,
                max_val=MAX_NUM_VARIABLES,
            )
        )

        # Add all 26 variable parameters (initially hidden based on num_variables)
        for letter in ALPHABET:
            self.add_parameter(
                ParameterFloat(
                    name=letter,
                    tooltip=f"Variable {letter.upper()} value",
                    default_value=0,
                    allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                    hide=True,  # Initially hidden, will be shown based on num_variables
                )
            )

        # Update visibility based on default num_variables
        self._update_variable_visibility()

        # Add output type parameter
        output_type_choices = ["float", "int", "bool"]
        self.add_parameter(
            Parameter(
                name="output_type",
                tooltip="Output type: float, int, or bool. bool is true for a true comparison or a non-zero result",
                type="str",
                default_value="float",
                allowed_modes={ParameterMode.PROPERTY},
                traits={Options(choices=output_type_choices)},
            )
        )

        # Add precision parameter (for float output)
        self.add_parameter(
            ParameterInt(
                name="precision",
                tooltip=f"Number of decimal places for float output ({MIN_PRECISION}-{MAX_PRECISION})",
                default_value=DEFAULT_PRECISION,
                allowed_modes={ParameterMode.PROPERTY},
            )
        )

        # Add output parameter (type will be determined by output_type setting)
        self.add_parameter(
            ParameterFloat(
                name="result",
                tooltip="Result of the evaluated expression",
                allowed_modes={ParameterMode.OUTPUT},
                default_value=0.0,
            )
        )

    def _update_variable_visibility(self) -> None:
        """Update visibility of variable parameters based on num_variables setting."""
        num_variables = self._get_num_variables()

        # Show/hide variable parameters based on count
        for i, letter in enumerate(ALPHABET):
            param = self.get_parameter_by_name(letter)
            if param is None:
                continue

            if i < num_variables:
                param.hide = False
            else:
                param.hide = True

    def _get_num_variables(self) -> int:
        """Get and validate the number of variables."""
        num_variables = self.get_parameter_value("num_variables")
        if num_variables is None:
            return DEFAULT_NUM_VARIABLES
        return max(MIN_NUM_VARIABLES, min(MAX_NUM_VARIABLES, int(num_variables)))  # Clamp between MIN and MAX

    def _add_variables_to_interpreter(self, interpreter: Interpreter, num_variables: int) -> None:
        """Add variable values from parameters to the interpreter."""
        for i in range(num_variables):
            letter = ALPHABET[i]
            value = self.get_parameter_value(letter)
            # Handle None, convert to float
            if value is None:
                interpreter.symtable[letter] = 0.0
                continue

            try:
                interpreter.symtable[letter] = float(value)
            except (ValueError, TypeError):
                interpreter.symtable[letter] = 0.0

    def _create_helper_functions(self) -> dict[str, Any]:  # noqa: C901
        """Create helper functions for the interpreter."""

        # Helper function for sum that accepts multiple arguments (unlike Python's built-in sum)
        def sum_multiple_args(*args: float) -> float:
            """Sum function that accepts multiple arguments."""
            if not args:
                return 0.0
            try:
                # Convert all arguments to floats and sum them
                total = 0.0
                for arg in args:
                    total += float(arg)
            except (TypeError, ValueError):
                return 0.0
            else:
                return total

        # Helper function for random number generation with flexible arguments
        def rand_flexible(*args: float) -> float:
            """Random number function: rand() returns 0-1, rand(max) returns 0-max, rand(min, max) returns min-max."""
            max_rand_args = 2
            try:
                if not args:
                    # rand() - return random float between 0 and 1
                    return random.random()  # noqa: S311
                if len(args) == 1:
                    # rand(max) - return random float between 0 and max
                    max_val = float(args[0])
                    return random.uniform(0.0, max_val)  # noqa: S311
                if len(args) == max_rand_args:
                    # rand(min, max) - return random float between min and max
                    min_val = float(args[0])
                    max_val = float(args[1])
                    if min_val > max_val:
                        # Swap if min > max
                        min_val, max_val = max_val, min_val
                    return random.uniform(min_val, max_val)  # noqa: S311
                # Too many arguments, return 0.0
                return 0.0  # noqa: TRY300
            except (TypeError, ValueError):
                return 0.0

        return {"sum": sum_multiple_args, "rand": rand_flexible}

    def _get_math_functions_and_constants(self) -> dict[str, Any]:
        """Get dictionary of math functions and constants."""
        return {
            # Math functions
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "pow": pow,
            "sqrt": math.sqrt,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "asin": math.asin,
            "acos": math.acos,
            "atan": math.atan,
            "atan2": math.atan2,
            "sinh": math.sinh,
            "cosh": math.cosh,
            "tanh": math.tanh,
            "exp": math.exp,
            "log": math.log,
            "log10": math.log10,
            "log2": math.log2,
            "ceil": math.ceil,
            "floor": math.floor,
            "fabs": math.fabs,
            "fmod": math.fmod,
            "degrees": math.degrees,
            "radians": math.radians,
            # Math constants
            "pi": math.pi,
            "e": math.e,
            "tau": math.tau,
            "inf": float("inf"),
            "nan": float("nan"),
        }

    def _create_interpreter(self) -> Interpreter:
        """Create an asteval interpreter with variables and math functions."""
        # An explicit symtable keeps asteval's builtins (including open) out of reach, and
        # minimal=True rejects loops, function definitions, and comprehensions so an
        # expression cannot hang the engine.
        interpreter = Interpreter(symtable={}, minimal=True, use_numpy=False)

        helper_functions = self._create_helper_functions()
        math_functions = self._get_math_functions_and_constants()

        interpreter.symtable.update(helper_functions)
        interpreter.symtable.update(math_functions)

        # Variables load last so a variable named like a constant (e) keeps the user's value.
        num_variables = self._get_num_variables()
        self._add_variables_to_interpreter(interpreter, num_variables)

        return interpreter

    def _preprocess_expression(self, expression: str) -> str:
        """Preprocess expression to handle implicit multiplication (e.g., a(b+c) -> a*(b+c)).

        This function inserts explicit * operators where implicit multiplication is expected.
        Handles these cases:
        - Number before parentheses: 2(a+b) -> 2*(a+b)
        - Variable before parentheses: a(b+c) -> a*(b+c)
        - Closing paren before number/variable: (a+b)2 -> (a+b)*2, (a+b)c -> (a+b)*c
        - Number before variable: 2a -> 2*a
        - Variable before number: a2 -> a*2
        - Adjacent variables: ab -> a*b

        Function and constant names longer than one letter (log2, atan2, pi) are left intact, and take
        part in implicit multiplication: 2pi -> 2*pi, a pi -> a*pi, 3log(e) -> 3*log(e).
        """
        if not expression:
            return expression

        # Swap known names for placeholders so the rules below can't split them, e.g. log2( -> log2*(
        # or pi -> p*i. Longest first so log10 isn't matched as log.
        known_values = {**self._create_helper_functions(), **self._get_math_functions_and_constants()}
        known_names = sorted((name for name in known_values if len(name) > 1), key=len, reverse=True)
        placeholders = {chr(PLACEHOLDER_BASE + i): name for i, name in enumerate(known_names)}
        name_to_placeholder = {name: placeholder for placeholder, name in placeholders.items()}
        # A digit may precede a name (2pi) but a letter may not (api stays a*p*i).
        names_pattern = rf"(?<![A-Za-z_])({'|'.join(map(re.escape, known_names))})(?![A-Za-z_])"
        expression = re.sub(names_pattern, lambda match: name_to_placeholder[match.group(1)], expression)
        constant_placeholders = "".join(
            placeholder for placeholder, name in placeholders.items() if not callable(known_values[name])
        )
        all_placeholders = "".join(placeholders)

        # Regex patterns - defined once for clarity
        # Matches numbers: 2, 2.5, -2, -2.5, .5, -.5
        number_pattern = r"-?(?:\d+\.?\d*|\.\d+)"
        # Matches single variable letter (a-z)
        var_pattern = r"[a-z]"
        # Matches either number or variable
        number_or_var = f"({number_pattern}|{var_pattern})"

        # Apply transformations in order of specificity

        # 1. Number before opening parenthesis: 2( -> 2*(, 2.5( -> 2.5*(
        expression = re.sub(rf"({number_pattern})\s*\(", r"\1*(", expression)

        # 2. Variable before opening parenthesis: a( -> a*(
        expression = re.sub(rf"\b({var_pattern})\s*\(", r"\1*(", expression)

        # 3. Closing parenthesis before number or variable: )2 -> )*2, )a -> )*a
        expression = re.sub(rf"\)\s*({number_or_var})\b", r")*\1", expression)
        expression = re.sub(rf"\)({number_or_var})\b", r")*\1", expression)

        # 4. Number before variable: 2a -> 2*a, 2.5a -> 2.5*a
        expression = re.sub(rf"({number_pattern})\s*({var_pattern})\b", r"\1*\2", expression)
        expression = re.sub(rf"({number_pattern})({var_pattern})\b", r"\1*\2", expression)

        # 5. Variable before number: a2 -> a*2, a2.5 -> a*2.5
        expression = re.sub(rf"\b({var_pattern})\s*({number_pattern})\b", r"\1*\2", expression)
        expression = re.sub(rf"\b({var_pattern})({number_pattern})\b", r"\1*\2", expression)

        # 6. Adjacent variables: ab -> a*b, abc -> a*b*c (iterative for chains)
        for _ in range(10):  # Max 10 iterations handles long chains
            new_expr = re.sub(rf"\b({var_pattern})\s*({var_pattern})\b", r"\1*\2", expression)
            new_expr = re.sub(rf"\b({var_pattern})({var_pattern})\b", r"\1*\2", new_expr)
            if new_expr == expression:
                break
            expression = new_expr

        # 7. Protected names next to operands: 2pi -> 2*pi, (a+b)pi -> (a+b)*pi, pi a -> pi*a,
        # a sin(b) -> a*sin(b). A constant can be followed by an operand; a function can't, so sin(b) stays.
        # Only single letters count as variables, so keywords stay apart: pi and a.
        if all_placeholders:
            expression = re.sub(
                rf"((?<![A-Za-z_])[a-z]|[\d.){constant_placeholders}])\s*(?=[{all_placeholders}])",
                r"\1*",
                expression,
            )
            if constant_placeholders:
                expression = re.sub(
                    rf"(?<=[{constant_placeholders}])\s*(?=[\d.({all_placeholders}]|[a-z](?![A-Za-z_]))",
                    "*",
                    expression,
                )

        # 8. Cleanup: normalize multiple asterisks and spaces
        expression = re.sub(r"\*\*\*+", "*", expression)  # Multiple * -> single *
        expression = re.sub(r"\s*\*\s*", "*", expression)  # Normalize spaces around *

        # 9. Restore the protected names
        return expression.translate({ord(placeholder): name for placeholder, name in placeholders.items()})

    def _evaluate_number(self, expression: str) -> float | None:  # noqa: PLR0911
        """Safely evaluate the mathematical expression using asteval.

        Returns None when the expression can't be evaluated.
        """
        if not expression or not expression.strip():
            return None

        try:
            # Preprocess to handle implicit multiplication
            processed_expr = self._preprocess_expression(expression.strip())
        except (TypeError, ValueError, AttributeError):
            return None

        try:
            # Create interpreter with variables and math functions
            interpreter = self._create_interpreter()
        except (TypeError, ValueError, AttributeError):
            return None

        try:
            # Evaluate expression using asteval
            result = interpreter(processed_expr)
        except (TypeError, ValueError, ZeroDivisionError, AttributeError, NameError, SyntaxError):
            return None

        # Handle None result (asteval returns None for invalid expressions)
        if result is None:
            return None

        # Check if result is numeric (int, float, or a comparison's bool) before converting to float
        # Exclude complex as it cannot be converted to float
        if not isinstance(result, (int, float)):
            return None

        try:
            return float(result)
        except (TypeError, ValueError):
            return None

    def _evaluate_expression(self, expression: str) -> float | int | bool:
        """Evaluate the expression and format the result for the selected output type.

        An expression that can't be evaluated gives 0.0 (or False for bool output) instead of raising,
        on purpose: a typo or a division by zero gives 0 rather than stopping the run. Don't change this
        into a raise to fail the node.
        """
        output_type = self.get_parameter_value("output_type") or "float"
        result = self._evaluate_number(expression)

        if output_type == "bool":
            return result is not None and result != 0 and not math.isnan(result)

        if result is None:
            return 0.0

        if output_type == "int":
            # Convert to int (rounds towards zero)
            return int(result)

        precision = self.get_parameter_value("precision")

        # Handle precision (ensure it's a valid integer between MIN and MAX)
        try:
            precision = int(precision) if precision is not None else DEFAULT_PRECISION
            precision = max(MIN_PRECISION, min(MAX_PRECISION, precision))  # Clamp between MIN and MAX
        except (ValueError, TypeError):
            precision = DEFAULT_PRECISION

        return round(result, precision)

    def _update_output_type(self) -> None:
        """Match the result's type to output_type and show precision only for float output."""
        output_type = self.get_parameter_value("output_type") or "float"
        result_param = self.get_parameter_by_name("result")
        if result_param is not None:
            result_type = "bool" if output_type == "bool" else "float"
            result_param.type = result_type
            result_param.output_type = result_type
            remove_incompatible_outgoing_connections(self, "result", result_type)

        precision_param = self.get_parameter_by_name("precision")
        if precision_param is not None:
            precision_param.hide = output_type != "float"

    def after_value_set(
        self,
        parameter: Parameter,
        value: Any,
    ) -> None:
        # Handle num_variables change - update visibility of variable parameters
        if parameter.name == "num_variables":
            self._update_variable_visibility()

        if parameter.name == "output_type":
            self._update_output_type()

        # Update result when expression, variables, output_type, or precision changes
        num_variables = self._get_num_variables()

        active_variables = set(ALPHABET[:num_variables])
        if (
            parameter.name in ["expression", "output_type", "precision", "num_variables"]
            or parameter.name in active_variables
        ):
            expression = self.get_parameter_value("expression") or ""
            result = self._evaluate_expression(expression)
            self.parameter_output_values["result"] = result
            self.publish_update_to_parameter("result", result)

        return super().after_value_set(parameter, value)

    def process(self) -> None:
        # Get expression and evaluate
        expression = self.get_parameter_value("expression") or ""
        result = self._evaluate_expression(expression)
        self.parameter_output_values["result"] = result
