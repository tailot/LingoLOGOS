"""Central constants of the LingoLOGOS orchestrator package.

The budgets and fixed vocabularies that used to be scattered across the modules are
collected here, so one review covers every numeric decision of the orchestrator. The
values are identical to the ones each module used before this consolidation; only the
place where they live changed.

Adheres to English-only, ASCII-only rules and avoids apostrophes.
"""

#: Default verification budget for one Z3 satisfiability check, in milliseconds. Without a
#: budget a pathological set of assertions can hold a turn of the session forever, because
#: the node process timeout only protects nodes that run as separate processes.
DEFAULT_SMT_TIMEOUT_MS: int = 10_000

#: Grace given to a resident node process to announce the serve protocol handshake, in
#: seconds. The wrapper emits its handshake as soon as the interpreter is up, so the grace
#: only has to cover the start-up of a compatible node, never the work of a turn.
NODE_HANDSHAKE_GRACE_SECONDS: float = 5.0

#: Budget for one git synchronisation of a remote federated node, in seconds. Without it a
#: hung repository endpoint would block the session before the first turn is dispatched.
GIT_SYNC_TIMEOUT_SECONDS: int = 120

#: Default cap on the number of turns of a consolidated session, used when the caller does
#: not pass an explicit budget to the consolidated topology.
CONSOLIDATION_MAX_TURNS: int = 15

#: Words that make the optional modifier branch of the built-in AST alphabet fire. The set
#: is matched against the ASCII folded sentence of a node by the text router.
MODIFIER_WORDS = {
    "urgent",
    "urgently",
    "urgente",
    "urgentemente",
    "urgentement",
    "urgenza",
    "dringend",
    "immediately",
    "immediatamente",
    "subito",
}