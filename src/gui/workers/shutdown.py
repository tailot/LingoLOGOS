"""Thread shutdown: one rule for every worker the workbench starts.

A QThread that is still running when its owner goes away is destroyed from mid air, and
Qt answers with a hard abort that takes the whole workbench down. So a panel, and the
shell above it, never simply drop a worker: they ask the worker to interrupt what it is
doing, ask the thread to leave its loop, wait for it with a timeout, and only as a last
resort terminate it. Every close path goes through the helpers below, so the rule is
written once instead of once per panel.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from PyQt6.QtCore import QThread

# How long a worker may take to come back on its own before the interface gives up
# waiting for it. Long enough for a tool that is finishing a line of output, short
# enough that closing a window never feels stuck.
DEFAULT_WAIT_MS = 3000


def shutdown_thread(worker: Any, wait_ms: int = DEFAULT_WAIT_MS) -> bool:
    """Bring one worker back and report whether it stopped.

    Works for a QThread and for the QObjects that own one: anything with a ``stop``
    method gets asked to stop, anything that is a thread additionally gets its
    interruption flag set, its event loop quit and its return waited for.
    """
    if worker is None:
        return True
    request = getattr(worker, "requestInterruption", None)
    if callable(request):
        request()
    release = getattr(worker, "stop", None)
    if callable(release):
        release()
    if not isinstance(worker, QThread) or not worker.isRunning():
        return True
    worker.quit()
    if worker.wait(int(wait_ms)):
        return True
    worker.terminate()
    return worker.wait(int(wait_ms))


def _worker_name(worker: Any, index: int) -> str:
    """The name to report for a worker that did not come back.

    ``objectName`` is a method, so it is called: reading the attribute itself always
    yields a bound method, which is truthy and useless in a log line. A worker whose
    name was never set falls back to its class, and the class of a plain object can
    never be empty, so the index fallback is only there for shape.
    """
    name_getter = getattr(worker, "objectName", None)
    name = ""
    if callable(name_getter):
        try:
            name = str(name_getter() or "")
        except RuntimeError:
            # The C++ side of a deleted object refuses to answer; the class still can.
            name = ""
    return name or type(worker).__name__ or f"worker {index}"


def shutdown_threads(workers: Iterable[Any], wait_ms: int = DEFAULT_WAIT_MS) -> Optional[str]:
    """Bring a group of workers back, returning the name of the first one that did not.

    None means every worker came back, which is what a close path wants to hear; the
    caller can report the returned name instead of pretending the thread is gone.
    """
    for index, worker in enumerate(workers):
        if not shutdown_thread(worker, wait_ms):
            return _worker_name(worker, index)
    return None


__all__ = ["DEFAULT_WAIT_MS", "shutdown_thread", "shutdown_threads"]
