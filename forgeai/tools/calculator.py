"""Safe arithmetic evaluation using a restricted Python AST."""

import ast
import math
import operator

from pydantic import Field

from forgeai.tools.base import Tool, ToolArgs

MAX_EXPRESSION_LENGTH = 1000
MAX_EXPONENT = 1000
MAX_RESULT_BITS = 4096


class CalculatorArgs(ToolArgs):
    """A single arithmetic expression."""

    expression: str = Field(min_length=1, max_length=MAX_EXPRESSION_LENGTH)


class CalculatorTool(Tool[CalculatorArgs]):
    """Evaluate basic arithmetic without executing arbitrary Python code."""

    name = "calculator"
    description = "Evaluate a basic arithmetic expression."
    requires = "Use when a question requires exact arithmetic."
    args_schema = CalculatorArgs

    def _run(self, args: CalculatorArgs) -> str:
        """Parse and safely evaluate the supplied arithmetic expression."""
        try:
            parsed = ast.parse(args.expression, mode="eval")
        except SyntaxError as error:
            raise ValueError("invalid arithmetic expression") from error
        result = _evaluate(parsed.body)
        return str(result)


def _evaluate(node: ast.expr) -> int | float:
    """Evaluate only numeric constants and explicitly supported operators."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numeric constants are allowed")
        return _bounded(node.value)

    if isinstance(node, ast.UnaryOp):
        value = _evaluate(node.operand)
        if isinstance(node.op, ast.UAdd):
            return _bounded(+value)
        if isinstance(node.op, ast.USub):
            return _bounded(-value)
        raise ValueError("unsupported unary operator")

    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            result = operator.add(left, right)
        elif isinstance(node.op, ast.Sub):
            result = operator.sub(left, right)
        elif isinstance(node.op, ast.Mult):
            result = operator.mul(left, right)
        elif isinstance(node.op, ast.Div):
            result = operator.truediv(left, right)
        elif isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError(f"exponent must not exceed {MAX_EXPONENT} in magnitude")
            result = operator.pow(left, right)
        elif isinstance(node.op, ast.Mod):
            result = operator.mod(left, right)
        elif isinstance(node.op, ast.FloorDiv):
            result = operator.floordiv(left, right)
        else:
            raise ValueError("unsupported arithmetic operator")
        return _bounded(result)

    raise ValueError("only arithmetic expressions with numbers are allowed")


def _bounded(value: int | float) -> int | float:
    """Reject non-finite floats and oversized integer results."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("arithmetic result must be a real number")
    if isinstance(value, int) and value.bit_length() > MAX_RESULT_BITS:
        raise ValueError("arithmetic result is too large")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("arithmetic result is not finite")
    return value
