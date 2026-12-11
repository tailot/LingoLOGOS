"""The built-in default gateway: what /ask answers when no topology is declared.

A session started without ``--topology-config`` has no gateway bundle to discover,
and the honest answer used to be a plain refusal. This module is the fallback the
REPL resorts to in exactly that case: a small gateway that serves the session with
the deterministic engines the repository already owns, and refuses everything else.

What it serves
    * exact arithmetic: any arithmetic expression carried by the question is
      evaluated exactly over ``fractions.Fraction`` (integers, decimals, fractions,
      ``+ - * / ^``, parentheses, ``sqrt``, percents). A square root that is not a
      perfect square, or a power with a non integer exponent, comes back as a float
      marked ``(approximate)`` and never as a silent rounding;
    * SMT-LIB 2 satisfiability: a question that carries SMT-LIB declarations or
      assertions is checked by the very ``Z3Verifier`` of section 5.3 of the
      technical documentation, imported lazily, so a plain arithmetic question
      never pays the solver import;
    * everything else: ``NOT_UNDERSTOOD``. The gateway never invents an answer for
      a question it cannot serve, exactly like a bundle that does not know the
      domain.

What it is not
    It is not a bundle: it names no dataset, carries no adapter table and is not
    found by the capability walk of :mod:`lingologos_orchestrator.gateway_bridge`.
    It is the REPL own fallback, selected by one resolution rule (no topology
    declared), and a declared topology with its own gateway always takes over.
    The engines are symbolic, so the ``lang`` of a question is accepted for shape
    compatibility and never changes what is computed.
"""

import math
import re
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

#: The states the default gateway speaks: two of the verdict vocabulary a bundle
#: uses (ANSWERED, NOT_UNDERSTOOD) plus one honest refusal of its own for a
#: question that was understood but has no value (division by zero, a square root
#: of a negative number, a broken SMT-LIB program).
STATE_ANSWERED = "ANSWERED"
STATE_NOT_UNDERSTOOD = "NOT_UNDERSTOOD"
STATE_NOT_ANSWERABLE = "NOT_ANSWERABLE"

#: The assurance ceiling of the gateway: one deterministic engine, so the ceiling
#: is the same 2 a bundle direct path carries with a single reader and engine.
CEILING = 2

#: The language a question keeps when the line carries no prefix: the same default
#: the gateway bridge uses, so an unprefixed /ask behaves the same everywhere.
DEFAULT_LANG = "it"

#: Spoken forms rewritten to their symbolic shape before the expression is looked
#: for. Hand-written phrases, a handful on purpose: the extraction reads symbols,
#: not words, so only the two forms that carry meaning no symbol can show need a
#: name -- "square root of" and "percent of", in the two languages the session
#: defaults to. Every other language is served when the question is symbolic.
_SQRT_PHRASES = (
    re.compile(r"square\s+root\s+of\s+(\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"radice\s+quadrata\s+di\s+(\d+(?:\.\d+)?)", re.IGNORECASE),
)
_PERCENT_OF = (
    re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s+(\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"(\d+(?:\.\d+)?)\s*%\s*di\s+(\d+(?:\.\d+)?)", re.IGNORECASE),
)

#: A number, an optional percent sign, the sqrt word, or one operator/paren token.
_MATH_TOKEN = re.compile(r"\d+(?:\.\d+)?%?|sqrt|[()+\-*/^%]")

#: Any scan step: a math token, a word (breaks a run), or any other single
#: character (punctuation breaks a run too, a space is skipped).
_SCAN_TOKEN = re.compile(r"sqrt|\d+(?:\.\d+)?%?|[()+\-*/^%]|[A-Za-z]+|[^\sA-Za-z0-9()+\-*/^%]")


class _ExpressionError(Exception):
    """A candidate token run that is not a well formed expression."""


class _NotAnswerable(Exception):
    """An expression that parses well but has no value over the reals."""


def _rewrite_spoken_forms(text: str) -> str:
    """Turns "square root of 625" and "50% of 200" into their symbolic shape."""
    for pattern in _SQRT_PHRASES:
        text = pattern.sub(lambda match: "sqrt(%s)" % match.group(1), text)
    for pattern in _PERCENT_OF:
        text = pattern.sub(lambda match: "(%s/100)*%s" % (match.group(1), match.group(2)), text)
    return text


def _candidate_runs(text: str) -> List[List[str]]:
    """The maximal runs of math tokens of the text, in order of appearance.

    A run is broken by any word and by any punctuation; spaces are skipped, so a
    run keeps the spacing of the expression it came from.
    """
    runs: List[List[str]] = []
    current: List[str] = []
    for match in _SCAN_TOKEN.finditer(text):
        token = match.group(0)
        if _MATH_TOKEN.fullmatch(token):
            current.append(token)
        else:
            if current:
                runs.append(current)
                current = []
    if current:
        runs.append(current)
    return runs


def candidates(text: str) -> List[str]:
    """The arithmetic expressions a question carries, as plain strings.

    A run qualifies only when it holds a number and at least one operator or the
    sqrt word: a bare number in an unrelated sentence ("HTTP 404") is never an
    answer, and neither is a parenthesised fragment without an operation.
    """
    rewritten = _rewrite_spoken_forms(text)
    found: List[str] = []
    for run in _candidate_runs(rewritten):
        joined = "".join(run)
        holds_number = any(character.isdigit() for character in joined)
        holds_operator = any(token in ("sqrt", "+", "-", "*", "/", "^", "%") for token in run)
        if holds_number and holds_operator:
            found.append(joined)
    return found


def _s_expressions(text: str) -> List[str]:
    """The balanced top level SMT-LIB s-expressions of the text, prose ignored."""
    found: List[str] = []
    depth = 0
    current: List[str] = []
    for character in text:
        if character == "(":
            depth += 1
            current.append(character)
        elif character == ")":
            if depth == 0:
                continue
            depth -= 1
            current.append(character)
            if depth == 0:
                found.append("".join(current))
                current = []
        elif depth > 0:
            current.append(character)
    return found


def _head_of(expression: str) -> str:
    """The head symbol of one s-expression, without its parentheses."""
    body = expression.strip()
    if body.startswith("("):
        body = body[1:]
    return body.split()[0] if body.split() else ""


def find_smt(text: str) -> Optional[Tuple[List[str], List[str]]]:
    """The (declarations, assertions) a question carries as SMT-LIB, or None.

    Only the declaration and assertion commands are kept: check-sat and the other
    solver commands are the verifier own business, and the prose around the block
    is ignored by the balanced scan.
    """
    declarations: List[str] = []
    assertions: List[str] = []
    for expression in _s_expressions(text):
        head = _head_of(expression).lower()
        if head.startswith("declare"):
            declarations.append(expression)
        elif head == "assert":
            assertions.append(expression)
    if declarations or assertions:
        return declarations, assertions
    return None


def _number(token: str) -> Any:
    """One numeric token as an exact Fraction; a trailing percent divides by 100."""
    if token.endswith("%"):
        return Fraction(token[:-1]) / 100
    return Fraction(token)


def _sqrt(value: Any) -> Any:
    """sqrt of an exact Fraction when both parts are perfect squares, else a float."""
    if isinstance(value, float):
        if value < 0:
            raise _NotAnswerable("a square root of a negative number is not a real number")
        return math.sqrt(value)
    if value < 0:
        raise _NotAnswerable("a square root of a negative number is not a real number")
    root_numerator = math.isqrt(value.numerator)
    root_denominator = math.isqrt(value.denominator)
    if root_numerator * root_numerator == value.numerator and \
            root_denominator * root_denominator == value.denominator:
        return Fraction(root_numerator, root_denominator)
    return math.sqrt(float(value))


def _power(base: Any, exponent: Any) -> Any:
    """Exact power for an integer exponent, a marked float otherwise."""
    if isinstance(exponent, Fraction) and exponent.denominator == 1:
        return base ** int(exponent)
    base_float = float(base)
    if base_float < 0:
        raise _NotAnswerable("a negative base with a fractional exponent has no real value")
    return base_float ** float(exponent)


class _Parser:
    """Recursive descent over one candidate: expr := term, term := factor, and so on.

    Exact over Fractions whenever the operands are: a float appears only through
    an approximate sqrt or a fractional power, and then every following operation
    keeps it approximate.
    """

    def __init__(self, tokens: List[str]):
        self.tokens = tokens
        self.position = 0

    def parse(self) -> Any:
        value = self.expression()
        if self.position != len(self.tokens):
            raise _ExpressionError("trailing tokens")
        return value

    def peek(self) -> Optional[str]:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise _ExpressionError("unexpected end of expression")
        self.position += 1
        return token

    def expression(self) -> Any:
        value = self.term()
        while self.peek() in ("+", "-"):
            operator = self.take()
            right = self.term()
            value = value + right if operator == "+" else value - right
        return value

    def term(self) -> Any:
        value = self.unary()
        while self.peek() in ("*", "/"):
            operator = self.take()
            right = self.unary()
            if operator == "/":
                if right == 0:
                    raise _NotAnswerable("division by zero")
                value = value / right
            else:
                value = value * right
        return value

    def unary(self) -> Any:
        if self.peek() in ("+", "-"):
            operator = self.take()
            value = self.unary()
            return -value if operator == "-" else value
        return self.power()

    def power(self) -> Any:
        base = self.primary()
        if self.peek() == "^":
            self.take()
            return _power(base, self.unary())
        return base

    def primary(self) -> Any:
        token = self.take()
        if token == "(":
            value = self.expression()
            if self.take() != ")":
                raise _ExpressionError("missing closing parenthesis")
            return value
        if token == "sqrt":
            if self.take() != "(":
                raise _ExpressionError("sqrt needs its parenthesis")
            value = self.expression()
            if self.take() != ")":
                raise _ExpressionError("missing closing parenthesis")
            return _sqrt(value)
        if _MATH_TOKEN.fullmatch(token) and token[0].isdigit():
            return _number(token)
        raise _ExpressionError("unexpected token: %s" % token)


def format_value(value: Any) -> str:
    """The answer string of one value: exact forms stay exact, floats say so."""
    if isinstance(value, float):
        return "%s (approximate)" % format(value, ".12g")
    if value.denominator == 1:
        return str(value.numerator)
    return "%d/%d (= %s)" % (value.numerator, value.denominator, format(float(value), ".12f"))


def evaluate(expression: str) -> Any:
    """Evaluates one candidate exactly; raises when it does not parse or has no value."""
    tokens = _MATH_TOKEN.findall(expression)
    if "".join(tokens) != re.sub(r"\s+", "", expression):
        # A character the tokenizer does not know survived: not a candidate after all.
        raise _ExpressionError("unknown character")
    return _Parser(tokens).parse()


class DefaultGateway:
    """The gateway a session without a topology falls back to.

    The surface is the one the REPL uses for any gateway: ``run(question, lang)``
    returns the outcome dict the answer printer consumes (question, path, reply,
    final, detected), ``package_name`` and ``report`` feed the session lines and
    ``inlined`` says the engines served the question in-process.
    """

    def __init__(self) -> None:
        self.report: List[str] = [
            "default gateway: no topology declared, the built-in engines serve /ask",
        ]
        self.inlined: Dict[Tuple[str, str], str] = {
            ("default", "direct"): "the built-in evaluator",
        }
        self._verifier: Optional[Any] = None

    @property
    def package_name(self) -> str:
        return "the built-in default gateway"

    def run(self, question: str, lang: str = DEFAULT_LANG) -> Dict[str, Any]:
        """Answers one question: SMT-LIB first, then arithmetic, then honest refusal."""
        smt = find_smt(question)
        if smt is not None:
            outcome = self._answer_smt(question, smt)
        else:
            outcome = self._answer_arithmetic(question)
        self.report.append(outcome.pop("note"))
        return outcome

    def _verdict(self, question: str, state: str, answer: str, answer_text: str,
                 domain: Optional[str], engine_status: str, assurance: int,
                 reply: str, note: str) -> Dict[str, Any]:
        return {
            "question": question,
            "path": "direct",
            "reply": reply,
            "detected": state == STATE_ANSWERED,
            "final": {
                "state": state,
                "engine_status": engine_status,
                "assurance": assurance,
                "ceiling": CEILING if state == STATE_ANSWERED else 0,
                "engine_assurance": assurance,
                "domain": domain,
                "answer": answer,
                "answer_text": answer_text,
            },
            "note": note,
        }

    def _answer_arithmetic(self, question: str) -> Dict[str, Any]:
        for candidate in candidates(question):
            try:
                value = evaluate(candidate)
            except _ExpressionError:
                continue
            except _NotAnswerable as error:
                return self._verdict(
                    question, STATE_NOT_ANSWERABLE, "", "", "math", "UNKNOWN", 0,
                    "the expression has no value: %s" % error,
                    "default gateway: the expression %r has no value (%s)" % (candidate, error),
                )
            formatted = format_value(value)
            approximate = isinstance(value, float)
            return self._verdict(
                question, STATE_ANSWERED, formatted, formatted, "math",
                "PARTIAL" if approximate else "VERIFIED",
                1 if approximate else 2,
                "the engine answered: %s" % formatted,
                "default gateway: %s expression served %s" % (
                    "an approximate" if approximate else "an exact", candidate),
            )
        return self._verdict(
            question, STATE_NOT_UNDERSTOOD, "", "", None, "UNKNOWN", 0,
            "no arithmetic expression or SMT-LIB block was found in the question",
            "default gateway: NOT_UNDERSTOOD, the question carries no expression",
        )

    def _answer_smt(self, question: str, found: Tuple[List[str], List[str]]) -> Dict[str, Any]:
        declarations, assertions = found
        try:
            from .schema import SMTConstraints
            from .verifier import Z3Verifier
            if self._verifier is None:
                self._verifier = Z3Verifier()
            result = self._verifier.verify_constraints(
                SMTConstraints(declarations=declarations, assertions=assertions))
        except ImportError:
            return self._verdict(
                question, STATE_NOT_ANSWERABLE, "", "", "logic", "UNKNOWN", 0,
                "the SMT-LIB question needs the solver, which is not importable here",
                "default gateway: the solver is not importable, the question is refused",
            )
        if result.status == "sat":
            return self._verdict(
                question, STATE_ANSWERED, "SAT", result.model_str or "", "logic",
                "VERIFIED", 2,
                "the constraints are satisfiable (SAT)",
                "default gateway: the SMT-LIB block is SAT, checked by the built-in verifier",
            )
        if result.status == "unsat":
            return self._verdict(
                question, STATE_ANSWERED, "UNSAT", result.model_str or "", "logic",
                "VERIFIED", 2,
                "the constraints are unsatisfiable (UNSAT)",
                "default gateway: the SMT-LIB block is UNSAT, checked by the built-in verifier",
            )
        detail = result.error_message or result.status
        return self._verdict(
            question, STATE_NOT_ANSWERABLE, "", "", "logic", "UNKNOWN", 0,
            "the SMT-LIB block could not be checked: %s" % detail,
            "default gateway: the SMT-LIB block could not be checked (%s)" % detail,
        )