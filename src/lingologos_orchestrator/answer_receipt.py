"""The answer receipt: the shareable record of one gateway answer.

Every /ask answer carries, right below the answer, a fixed block that names
what was asked, in which language, what was answered, by which gateway, with
which state and assurance, and how long it took. The block is built here and
nowhere else, so every answer prints the same shape and a user can copy the
whole block into a report as it is.

The receipt is a record, not a verdict: it restates the fields the answer
printer already computed, never recomputes them, and it prints for refused
questions too -- an honest NOT_UNDERSTOOD is exactly the kind of answer a
session log should keep.
"""

from typing import Any, Dict, List

#: The keys of one receipt, in the order they print.
RECEIPT_KEYS = (
    "question",
    "lang",
    "answer",
    "state",
    "engine",
    "assurance",
    "seconds",
    "gateway",
)

#: The dashed rules around the block. The top rule carries the label, the
#: bottom one closes the block so a copy-paste keeps it intact.
RULE_WIDTH = 51


def build_receipt(outcome: Dict[str, Any], gateway_name: str,
                  seconds: float, lang: str, question: str = "") -> Dict[str, Any]:
    """The receipt fields of one outcome, restated in the stable key order.

    The answer is the verdict's own answer field when it carries one. Some
    verdicts fold the answer into the reply instead and leave no separate
    field; then the first line of the reply is the answer, so a copied receipt
    is self-contained. The question is the outcome's own when it carries one,
    and the question the session asked otherwise: a bundle whose pipeline
    answers without engine asks carries no question of its own in the outcome.
    The engine state falls back to the verdict's own status for the same
    reason: a verdict that IS the engine state carries its status there. A
    refused question keeps the empty answer and the state that says so: the
    receipt shows what came back, never a fabricated answer.
    """
    final = outcome.get("final")
    if not isinstance(final, dict):
        final = {}
    answer = final.get("answer_text") or final.get("answer") or ""
    if not answer:
        reply_lines = str(outcome.get("reply") or "").splitlines()
        answer = reply_lines[0] if reply_lines else ""
    assurance = final.get("assurance")
    return {
        "question": str(outcome.get("question") or question or ""),
        "lang": lang,
        "answer": answer,
        "state": final.get("state") or final.get("status") or "NONE",
        "engine": final.get("engine_status") or final.get("status") or "UNKNOWN",
        "assurance": assurance if assurance is not None else 0,
        "seconds": seconds,
        "gateway": gateway_name,
    }


def render_receipt(receipt: Dict[str, Any]) -> List[str]:
    """The receipt as the lines it prints: two dashed rules and one key per line."""
    label = "answer receipt"
    top = "--- " + label + " " + "-" * (RULE_WIDTH - len("--- " + label + " "))
    lines = [top]
    for key in RECEIPT_KEYS:
        lines.append("  " + (key + ":").ljust(11) + str(receipt.get(key, "")))
    lines.append("-" * RULE_WIDTH)
    return lines