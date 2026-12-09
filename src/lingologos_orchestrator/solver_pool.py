"""Centralized SMT Solver Pool for distributed verification offloading.

Allows lightweight grammar nodes to stream assertions and formulas to
a pooled cluster of dedicated Z3 SMT solver instances.

Adheres to English-only, ASCII-only rules and avoids apostrophes.
"""

from typing import List, Dict
import concurrent.futures
import threading
from dataclasses import dataclass

import z3

from .config import DEFAULT_SMT_TIMEOUT_MS
from .schema import SMTConstraints
from .verifier import Z3Verifier, SMTVerificationResult


@dataclass
class SolverTask:
    """A task representing formal constraints to verify against an ontology."""
    task_id: str
    constraints: SMTConstraints
    ontology_smt2: str = ""
    timeout_ms: int = DEFAULT_SMT_TIMEOUT_MS


class SMTSolverPool:
    """Pool of worker threads executing Z3 constraint satisfiability checks concurrently."""

    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self._released = False
        # One Z3 context per worker thread, created on the first task the thread runs and
        # reused by every later task on the same thread. The Z3 Python API forbids sharing a
        # context between threads, and a context has no close method: it releases its
        # resources when the last object referring to it is collected. Reusing one context per
        # thread therefore bounds the number of live contexts to the worker count instead of
        # creating one per task and leaving their release to the collector.
        self._thread_contexts = threading.local()

    def _worker_context(self) -> "z3.Context":
        """Returns the Z3 context of the calling worker thread, creating it on first use."""
        context = getattr(self._thread_contexts, "context", None)
        if context is None:
            context = z3.Context()
            self._thread_contexts.context = context
        return context

    def verify_single(self, task: SolverTask) -> SMTVerificationResult:
        """Executes a single SMT verification task inside the context of its worker thread.

        Each worker thread parses the ontology of one node into its own solver context, so the
        verifications of concurrent tasks never touch the shared Z3 main context. The context
        outlives the tasks on the same thread, which keeps the number of live Z3 contexts
        bounded by the worker count. The budget declared on the task is handed to the solver,
        so a pathological assertion set reports unknown instead of occupying a worker (and a
        session turn) indefinitely.
        """
        verifier = Z3Verifier(smt_context=self._worker_context(), timeout_ms=task.timeout_ms)
        return verifier.verify_constraints(
            constraints=task.constraints,
            ontology_smt2=task.ontology_smt2,
        )

    def verify_batch(self, tasks: List[SolverTask]) -> Dict[str, SMTVerificationResult]:
        """Dispatches a list of verification tasks across the worker pool concurrently."""
        futures = {
            self.executor.submit(self.verify_single, task): task.task_id
            for task in tasks
        }
        results: Dict[str, SMTVerificationResult] = {}
        for future in concurrent.futures.as_completed(futures):
            task_id = futures[future]
            try:
                results[task_id] = future.result()
            except Exception as exc:
                results[task_id] = SMTVerificationResult(
                    status="error",
                    is_sat=False,
                    is_unsat=False,
                    error_message=str(exc),
                )
        return results

    def shutdown(self, wait: bool = True) -> None:
        """Shuts down the thread pool executor."""
        self.executor.shutdown(wait=wait)
        self._released = True

    def is_shutdown(self) -> bool:
        """Reports whether the executor was released and no longer accepts verification tasks."""
        return self._released

