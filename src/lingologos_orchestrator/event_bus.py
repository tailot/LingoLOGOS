"""Event-driven message bus for multi-agent turn streaming.

Supports decoupled publish/subscribe on arbitrary topics, with a wildcard topic for
subscribers that want every turn. The bus is the public streaming API of the package:
the orchestrator publishes every turn envelope on it, and documented consumers may
subscribe to observe a session as it runs (section 5.6 of the technical documentation).

Subscriber isolation: a handler that raises is reported on stderr and delivery continues
with the next subscriber, so one faulty listener can neither stop the others nor take the
session down with it.

A generative node factory (DynamicNodeSpawner) used to live in this module but was never
wired into the orchestrator: it moved to the federation test suite, which is the only
place that exercised it. Keeping unused scaffolding in production code only invites the
reader to believe a feature exists.

Adheres to English-only, ASCII-only rules and avoids apostrophes.
"""

import sys
from typing import Dict, List, Callable
import threading

from .schema import Envelope


class EventBus:
    """Decoupled topic-based event bus for multi-agent streaming."""

    def __init__(self):
        self._subscribers: Dict[str, List[Callable[[Envelope], None]]] = {}
        self._message_history: List[Envelope] = []
        self._lock = threading.RLock()

    def subscribe(self, topic: str, handler: Callable[[Envelope], None]) -> None:
        """Registers a handler callback for a specific topic."""
        with self._lock:
            if topic not in self._subscribers:
                self._subscribers[topic] = []
            self._subscribers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: Callable[[Envelope], None]) -> None:
        """Removes a handler callback from a topic."""
        with self._lock:
            if topic in self._subscribers and handler in self._subscribers[topic]:
                self._subscribers[topic].remove(handler)

    def publish(self, topic: str, envelope: Envelope) -> None:
        """Publishes an envelope to all subscribers of a topic.

        Every handler is isolated: the handler list is snapshotted under the lock, then each
        handler is called outside of it, so a slow or faulty subscriber can never deadlock the
        publisher nor skip the remaining subscribers.
        """
        with self._lock:
            self._message_history.append(envelope)
            handlers = list(self._subscribers.get(topic, []))
            # Also notify wildcard subscribers if present
            wildcard_handlers = list(self._subscribers.get("*", []))

        for h in handlers:
            self._deliver(h, envelope)
        for h in wildcard_handlers:
            self._deliver(h, envelope)

    @staticmethod
    def _deliver(handler: Callable[[Envelope], None], envelope: Envelope) -> None:
        """Runs one handler, reporting its failure without disturbing the delivery."""
        try:
            handler(envelope)
        except Exception as exc:  # noqa: BLE001 - isolation is the whole point of the bus
            print(
                "[event_bus] Subscriber raised while handling a turn envelope: "
                + str(exc),
                file=sys.stderr,
            )

    def get_history(self) -> List[Envelope]:
        """Returns recorded envelopes published through this bus."""
        with self._lock:
            return list(self._message_history)

    def clear(self) -> None:
        """Clears subscribers and message history."""
        with self._lock:
            self._subscribers.clear()
            self._message_history.clear()