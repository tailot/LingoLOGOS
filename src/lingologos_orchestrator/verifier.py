"""SMT-LIB 2 constraint verification and ontology integration with Z3 SMT Solver.

Part of RFC LingoLOGOS-MULTI-ORCH-v1.
"""

import re
import threading
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set, Tuple
import z3

from .config import DEFAULT_SMT_TIMEOUT_MS
from .schema import SMTConstraints


@dataclass
class SMTVerificationResult:
    """Outcome of SMT satisfiability check performed by the orchestrator."""
    status: str
    is_sat: bool
    is_unsat: bool
    error_message: Optional[str] = None
    model_str: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "is_sat": self.is_sat,
            "is_unsat": self.is_unsat,
            "error_message": self.error_message,
            "model_str": self.model_str,
            "details": self.details,
        }


class _ReusableSMTSession:
    """One Z3 solver holding the ontology and the declarations of a verification session.

    The expensive part of a verification is not the satisfiability search of a small ontology but
    the parsing of the declaration block that precedes the assertions. A session declares that block
    once. Every further check of the same ontology and the same declarations opens one solver frame
    above it, adds only its assertions inside that frame, and unwinds the frame right after the
    verdict, so the reusable part of the solver is never rebuilt and never polluted.
    """

    def __init__(self, smt_context: Optional["z3.Context"] = None):
        self.solver = z3.Solver(ctx=smt_context) if smt_context is not None else z3.Solver()
        self.frame_depth = 0


class Z3Verifier:
    """Verifies SMT-LIB 2 constraints against ontology declarations using Z3."""

    SORT_PATTERN = re.compile(r"^\s*\(\s*declare-sort\s+([A-Za-z0-9_!@$%^&*+=<>.?-]+)", re.IGNORECASE)
    CONST_PATTERN = re.compile(r"^\s*\(\s*declare-const\s+([A-Za-z0-9_!@$%^&*+=<>.?-]+)", re.IGNORECASE)
    FUN_PATTERN = re.compile(r"^\s*\(\s*declare-fun\s+([A-Za-z0-9_!@$%^&*+=<>.?-]+)", re.IGNORECASE)
    DECLARATION_PATTERNS = (SORT_PATTERN, CONST_PATTERN, FUN_PATTERN)

    #: Default verification budget in milliseconds; None leaves Z3 unconstrained. The value
    #: lives in the central configuration module so one review covers every budget.
    DEFAULT_TIMEOUT_MS: Optional[int] = DEFAULT_SMT_TIMEOUT_MS

    def __init__(self, smt_context: Optional["z3.Context"] = None, timeout_ms: Optional[int] = None,
                 reuse_sessions: bool = True):
        """Creates a verifier, optionally bound to a dedicated Z3 context.

        The implicit Z3 main context is shared process wide and is not safe to parse into from
        several threads at the same time. A pooled verification worker therefore gets its own
        context, which keeps concurrent ontology checks of different nodes fully isolated.

        `timeout_ms` bounds the satisfiability search: without a budget a pathological set of
        assertions can hold a turn of the session forever, because the node process timeout only
        protects nodes that run as separate processes.

        `reuse_sessions` keeps one solver per distinct ontology and declaration block, so that the
        repeated checks of a turn loop do not parse the same declarations again. Passing False
        restores the from scratch behaviour of every single check.
        """
        self.smt_context = smt_context
        self.timeout_ms = self.DEFAULT_TIMEOUT_MS if timeout_ms is None else timeout_ms
        self.reuse_sessions = bool(reuse_sessions)
        self._sessions: Dict[str, _ReusableSMTSession] = {}
        self._sessions_lock = threading.Lock()

    def reset_sessions(self) -> None:
        """Drops every cached solver, releasing the declarations a session kept parsed."""
        with self._sessions_lock:
            self._sessions.clear()

    def session_count(self) -> int:
        """Number of distinct ontology and declaration blocks held by this verifier."""
        with self._sessions_lock:
            return len(self._sessions)

    def close(self) -> None:
        """Releases the resources of the verifier; identical to reset_sessions."""
        self.reset_sessions()

    @classmethod
    def _declared_name(cls, line: str) -> Optional[str]:
        """Symbol declared by a line, or None when the line is not a known declaration form."""
        for pattern in cls.DECLARATION_PATTERNS:
            match = pattern.search(line)
            if match:
                return match.group(1)
        return None

    @classmethod
    def extract_declared_identifiers(cls, smt_text: str) -> Set[str]:
        """Extracts declared sort, constant, and function names from SMT-LIB 2 text."""
        declared: Set[str] = set()
        for line in smt_text.splitlines():
            clean = line.strip()
            if not clean or clean.startswith(";"):
                continue
            name = cls._declared_name(clean)
            if name is not None:
                declared.add(name)
        return declared

    @classmethod
    def filter_duplicate_declarations(
        cls,
        declarations: List[str],
        already_declared: Set[str],
    ) -> Tuple[List[str], Set[str]]:
        """Filters out declarations for symbols that have already been declared."""
        filtered: List[str] = []
        current_declared = set(already_declared)

        for decl in declarations:
            clean = decl.strip()
            if not clean or clean.startswith(";"):
                continue

            name = cls._declared_name(clean)
            if name is not None:
                if name in current_declared:
                    continue
                current_declared.add(name)

            # Anything that is not a known declaration form is kept untouched
            filtered.append(decl)

        return filtered, current_declared

    @staticmethod
    def _result(
        status: str,
        is_sat: bool = False,
        is_unsat: bool = False,
        error_message: Optional[str] = None,
        model_str: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> SMTVerificationResult:
        """Single construction point of the verification verdicts."""
        return SMTVerificationResult(
            status=status,
            is_sat=is_sat,
            is_unsat=is_unsat,
            error_message=error_message,
            model_str=model_str,
            details={} if details is None else details,
        )

    def verify_constraints(
        self,
        constraints: SMTConstraints,
        ontology_smt2: Optional[str] = None,
        timeout_ms: Optional[int] = None,
    ) -> SMTVerificationResult:
        """Verifies SMT constraints combined with optional ontology declarations."""
        budget_ms = self.timeout_ms if timeout_ms is None else timeout_ms
        smt_segments: List[str] = []

        ontology_symbols: Set[str] = set()
        if ontology_smt2 and ontology_smt2.strip():
            smt_segments.append(ontology_smt2)
            ontology_symbols = self.extract_declared_identifiers(ontology_smt2)

        # Filter payload declarations to avoid duplicate declaration errors in Z3
        filtered_decls, _ = self.filter_duplicate_declarations(
            constraints.declarations,
            ontology_symbols,
        )

        # The declaration block of a node is stable across the turns of a session while the
        # assertions change, so the block is kept as the reusable base of a solver and only the
        # assertions travel through the per turn frame.
        base_segments = list(smt_segments)
        base_segments.extend(filtered_decls)
        base_program = "\n".join(base_segments)
        assertions_program = "\n".join(constraints.assertions)

        smt_segments.extend(filtered_decls)
        smt_segments.extend(constraints.assertions)

        full_smt_program = "\n".join(smt_segments)
        verdict_details = {"assertions_count": len(constraints.assertions)}
        if budget_ms:
            verdict_details["timeout_ms"] = int(budget_ms)

        if self.reuse_sessions:
            reused = self._verify_on_reusable_session(
                base_program=base_program,
                assertions_program=assertions_program,
                full_smt_program=full_smt_program,
                budget_ms=budget_ms,
                verdict_details=verdict_details,
            )
            if reused is not None:
                return reused

        return self._verify_from_scratch(full_smt_program, budget_ms, verdict_details)

    def _verify_on_reusable_session(
        self,
        base_program: str,
        assertions_program: str,
        full_smt_program: str,
        budget_ms: Optional[int],
        verdict_details: Dict[str, Any],
    ) -> Optional[SMTVerificationResult]:
        """Checks the assertions above a cached declaration block, or returns None to fall back.

        Falling back keeps the verdicts identical to the from scratch path: a session whose solver
        consumed its cumulative search budget is discarded and the check is repeated from scratch,
        and a parsing problem in the assertions is reported with the wording of a single parse of
        the whole program.
        """
        with self._sessions_lock:
            session = self._sessions.get(base_program)
            created = False
            if session is None:
                session = _ReusableSMTSession(self.smt_context)
                if budget_ms:
                    session.solver.set("timeout", int(budget_ms))
                try:
                    session.solver.from_string(base_program)
                except z3.Z3Exception as exc:
                    # A broken ontology or declaration block is reported exactly as the from
                    # scratch path reports it, and nothing of it is kept around.
                    return self._result(
                        status="error",
                        error_message=str(exc),
                        details=dict(verdict_details, smt_code=full_smt_program),
                    )
                self._sessions[base_program] = session
                created = True

            # One balanced frame per check: the assertions of a turn live inside the frame and the
            # frame is unwound right after the verdict, so the declaration block below it is never
            # polluted and the next check starts from exactly the same solver state.
            try:
                session.solver.push()
                session.frame_depth = 1
                session.solver.from_string(assertions_program)
                check_status = session.solver.check()
                model_str: Optional[str] = None
                if check_status == z3.sat:
                    try:
                        model_str = str(session.solver.model())
                    except z3.Z3Exception:
                        model_str = None
                session.solver.pop()
                session.frame_depth = 0
            except z3.Z3Exception:
                # The assertions are the part that changes: a syntax problem inside them has to be
                # worded as the single parse of the whole program would word it, and a solver left
                # in an uncertain frame is not reused.
                self._sessions.pop(base_program, None)
                return None
            except Exception as exc:
                self._sessions.pop(base_program, None)
                return self._result(
                    status="error",
                    error_message=str(exc),
                    details=dict(verdict_details, smt_code=full_smt_program),
                )

            if check_status == z3.unknown and budget_ms and not created:
                # The budget of a solver is measured from the moment it is created, so a session
                # that already spent it would report unknown where a fresh solver would answer.
                self._sessions.pop(base_program, None)
                return None

            if check_status == z3.sat:
                return self._result(
                    status="sat",
                    is_sat=True,
                    model_str=model_str,
                    details=verdict_details,
                )
            if check_status == z3.unsat:
                return self._result(status="unsat", is_unsat=True, details=verdict_details)
            return self._result(
                status="unknown",
                details=dict(verdict_details, solver_reason=session.solver.reason_unknown()),
            )

    def _verify_from_scratch(
        self,
        full_smt_program: str,
        budget_ms: Optional[int],
        verdict_details: Dict[str, Any],
    ) -> SMTVerificationResult:
        """Parses the whole SMT program into a fresh solver and checks it once."""
        solver = z3.Solver(ctx=self.smt_context) if self.smt_context is not None else z3.Solver()
        if budget_ms:
            solver.set("timeout", int(budget_ms))

        try:
            solver.from_string(full_smt_program)
            check_status = solver.check()

            if check_status == z3.sat:
                try:
                    model_str: Optional[str] = str(solver.model())
                except z3.Z3Exception:
                    model_str = None
                return self._result(
                    status="sat",
                    is_sat=True,
                    model_str=model_str,
                    details=verdict_details,
                )
            if check_status == z3.unsat:
                return self._result(status="unsat", is_unsat=True, details=verdict_details)
            return self._result(
                status="unknown",
                details=dict(verdict_details, solver_reason=solver.reason_unknown()),
            )
        except Exception as exc:
            return self._result(
                status="error",
                error_message=str(exc),
                details=dict(verdict_details, smt_code=full_smt_program),
            )
