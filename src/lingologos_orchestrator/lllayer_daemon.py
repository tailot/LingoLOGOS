"""Daemon mode for lllayer: one listener, many clients, one JSON line per request.

The REPL is the interactive face of lllayer and ``--serve`` is the resident face
the orchestrator talks to over standard streams. The daemon is the network face:
``lllayer --daemon`` binds a socket (loopback by default) and stays up, answering
every connected client with the same router, the same gateway and the same honest
refusals the REPL uses. It is a shell around the router, never a second router.

The protocol is line delimited JSON in both directions and it is client first: a
client connects and opens the session with a handshake line naming the protocol
version (and the shared token when the daemon requires one), the daemon answers
with a hello line describing what the session serves, and every later line is one
request answered by one response line. A client that names another protocol is
refused and dropped; a malformed request comes back as an error line and the
connection stays usable. The daemon speaks nothing before the client speaks.

Capabilities are decided once at start-up and never at run time: ``route`` is
always served, ``ask`` and ``reply`` are exposed unless ``--allow`` narrows them,
and a request for a capability the daemon does not expose comes back as an honest
error naming the flag that would enable it. The daemon never configures itself
from inside a session.

Security is two independent closures. A token, set with ``--token``, is required
in the handshake whenever the daemon listens on a non loopback address, and the
comparison is constant time. Requests are served one at a time in a single
thread, so the reused Z3 solver is never observed by two clients at once. Idle
connections are swept and closed, and Ctrl+C or a shutdown request ends the
daemon deterministically.

The module depends on the standard library only, like the rest of the wrapper.
"""

import hmac
import ipaddress
import json
import selectors
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .schema import Envelope, OrchestratorError, Payload, SMTConstraints, VolatileState
from .lllayer_text import load_topology_binding, route_text
from .lllayer_repl import DEFAULT_ASK_LANG, node_name_suggestions
from .node_reply import NO_ASSERTIONS_STATUS, generate_node_response
from .gateway_bridge import GatewayBridge, GatewayBridgeError
from .default_gateway import DefaultGateway

#: Protocol version of the daemon. It is its own line: the resident ``--serve``
#: protocol (``lllayer-serve-v1``) stays untouched, and a client that offers any
#: other version is refused at the handshake instead of being answered wrongly.
DAEMON_PROTOCOL_VERSION = "lllayer-daemon-v1"

#: Where the daemon listens when ``--listen`` is not given: loopback only, so a
#: plain ``lllayer --daemon`` never reaches the network without an explicit choice.
DAEMON_DEFAULT_LISTEN = "127.0.0.1:8765"

#: The capabilities the daemon can expose, in the order the hello line lists them.
#: ``route`` is always served; ``--allow`` narrows the other two.
DAEMON_CAPABILITIES = ("route", "ask", "reply")

#: A connection that sends nothing for this long is swept and closed, so a client
#: that disappears without a goodbye never holds a slot forever.
DAEMON_IDLE_TIMEOUT_SECONDS = 300.0

#: How often the loop wakes up to sweep idle connections.
DAEMON_SWEEP_INTERVAL_SECONDS = 1.0

#: Hard cap on one request line: a client that never sends a newline cannot grow
#: the buffer of the daemon without bound.
DAEMON_MAX_LINE_BYTES = 1024 * 1024


class DaemonError(Exception):
    """An honest daemon failure: the message is what the client gets to read."""


@dataclass
class DaemonConfig:
    """Everything the daemon needs, gathered once at start-up."""

    host: str
    port: int
    token: Optional[str]
    capabilities: Tuple[str, ...]
    topology_config: Optional[Path]
    grammar: str
    model_package: Optional[Path]
    dataset_root: Optional[Path]
    node_dir: Optional[Path]
    device: str
    max_decode_steps: Optional[int]
    no_gateway_inline: bool


def parse_listen_address(value: str) -> Tuple[str, int]:
    """Splits a ``HOST:PORT`` listen address and validates it.

    An IPv6 literal travels in brackets (``[::1]:9000``); every other host is a
    plain name or address. The port is any integer between 0 and 65535, 0 meaning
    the ephemeral port the operating system picks, which is what the tests use.
    """
    text = str(value).strip()
    if text.startswith("["):
        end = text.find("]")
        if end < 0:
            raise DaemonError("the listen address must be HOST:PORT, got " + repr(value))
        host = text[1:end]
        rest = text[end + 1:]
        if not rest.startswith(":"):
            raise DaemonError("the listen address must be HOST:PORT, got " + repr(value))
        port_text = rest[1:]
    else:
        if text.count(":") != 1:
            raise DaemonError("the listen address must be HOST:PORT, got " + repr(value))
        host, _, port_text = text.partition(":")
    host = host.strip()
    if not host:
        raise DaemonError("the listen address carries no host: " + repr(value))
    try:
        port = int(port_text.strip())
    except ValueError:
        raise DaemonError("the listen port must be an integer: " + repr(port_text))
    if not 0 <= port <= 65535:
        raise DaemonError("the listen port must be between 0 and 65535: " + str(port))
    return host, port


def is_loopback_host(host: str) -> bool:
    """True when the listen host can only be reached from this machine.

    ``localhost`` and the loopback addresses count; everything else (including a
    name that merely resolves to loopback, and ``0.0.0.0``) does not, because the
    daemon treats anything it cannot prove local as network facing.
    """
    text = str(host).strip().lower()
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def parse_allowed_capabilities(value: Optional[str]) -> Tuple[str, ...]:
    """The capability list ``--allow`` names, with ``route`` always present.

    ``None`` means the caller named nothing and the daemon serves all three. An
    unknown name is refused by name, so a typo never silently narrows the session.
    """
    if value is None:
        return DAEMON_CAPABILITIES
    names = [part.strip().lower() for part in str(value).split(",") if part.strip()]
    if not names:
        raise DaemonError("--allow must name at least one capability")
    unknown = [name for name in names if name not in DAEMON_CAPABILITIES]
    if unknown:
        raise DaemonError(
            "unknown capabilities: " + ", ".join(unknown)
            + " (known: " + ", ".join(DAEMON_CAPABILITIES) + ")"
        )
    # route is always served, so it stays in the list whatever the caller names.
    return tuple(name for name in DAEMON_CAPABILITIES if name in names)


class DaemonSession:
    """The serving state of one daemon: the loaded topology, the lazy gateway, the last route.

    The session mirrors what the REPL keeps for one user: the topology binding
    loaded once, the gateway built lazily at the first ask so a daemon that never
    asks pays nothing for it, and the last routed sentence so ``reply`` can answer
    the target node with it. It is state per daemon process, never per request,
    and it never configures itself from a request.
    """

    def __init__(self, config: DaemonConfig, binding=None):
        self._config = config
        self.binding = binding
        self._gateway = None
        # The last routed (sentence, result), kept so reply can answer the target
        # node with the sentence the session just routed. None until the first
        # successful route, exactly like the REPL.
        self._last_route = None
        # How many sentences the daemon routed successfully so far.
        self.routed = 0

    def topology_info(self) -> Optional[Dict[str, Any]]:
        """The declared topology for the hello line, or None when none is loaded."""
        if self.binding is None:
            return None
        return {
            "sessionId": self.binding.session_id,
            "nodes": list(self.binding.node_ids),
            "routes": self.binding.routes(),
        }

    def hints_for(self, text: str) -> List[str]:
        """Closest declared node spellings for a sentence the topology refused."""
        if self.binding is None:
            return []
        return node_name_suggestions(text, self.binding)

    def _ensure_gateway(self):
        """The gateway of the session, built at the first ask, like the REPL does."""
        if self._gateway is not None:
            return self._gateway
        if self._config.topology_config is not None:
            # The bridge is built into a temporary name first: a topology whose
            # discovery fails leaves the session gateway-less, and the ask reports
            # that honestly instead of falling back silently.
            bridge = GatewayBridge(
                str(self._config.topology_config),
                inline=not self._config.no_gateway_inline,
            )
            bridge.open()
            self._gateway = bridge
        else:
            # No topology declared: the built-in default gateway serves the asks.
            self._gateway = DefaultGateway()
        return self._gateway

    def handle_route(self, text: str) -> Dict[str, Any]:
        """Routes one sentence through the same entry point the REPL and --data use."""
        sentence = str(text).strip()
        if not sentence:
            raise DaemonError("the route request carries no text")
        result = route_text(
            sentence,
            grammar=self._config.grammar,
            topology_config=self._config.topology_config,
            model_package=self._config.model_package,
            dataset_root=self._config.dataset_root,
            node_dir=self._config.node_dir,
            device=self._config.device,
            max_steps=self._config.max_decode_steps,
        )
        self._last_route = (sentence, result)
        self.routed += 1
        return {"type": "routed", "result": result.to_dict()}

    def handle_ask(self, question: str, lang: Optional[str] = None) -> Dict[str, Any]:
        """Asks the gateway one question and returns what its engines computed."""
        text = str(question).strip()
        if not text:
            raise DaemonError("the ask request carries no question")
        language = DEFAULT_ASK_LANG
        if isinstance(lang, str) and lang.strip():
            language = lang.strip().lower()
        gateway = self._ensure_gateway()
        # Routing facts land in the report while the daemon runs: the new lines
        # travel with the answer, so a client sees what the session noticed.
        reported = len(gateway.report)
        started = time.time()
        try:
            outcome = gateway.run(text, lang=language)
        except Exception as error:
            raise DaemonError(
                "the gateway session failed: " + type(error).__name__ + ": " + str(error)
            )
        final = outcome.get("final")
        return {
            "type": "answer",
            "question": text,
            "lang": language,
            "seconds": round(time.time() - started, 3),
            "path": str(outcome.get("path") or "direct"),
            "reply": str(outcome.get("reply") or ""),
            "final": final if isinstance(final, dict) else {},
            "detected": bool(outcome.get("detected")),
            "notes": [str(entry) for entry in gateway.report[reported:]],
        }

    def handle_reply(self, node: str) -> Dict[str, Any]:
        """The envelope the target node answers with, built like the REPL /reply does.

        The sentence carries no SMT assertions of its own: the incoming envelope
        reports that honestly, and the node recomputes the verdict on whatever
        assertions actually reach it.
        """
        target = str(node).strip()
        if self._last_route is not None:
            sentence, last_result = self._last_route
            route = last_result.evidence.get("route") or {}
            source = str(route.get("source") or "session")
            tree = last_result.tree
            if not target:
                target = str(route.get("target") or "")
        else:
            # No sentence routed yet: the named node still answers, to an empty
            # incoming message from the session itself.
            sentence, source, tree = "", "session", ""
        if not target:
            raise DaemonError(
                "nothing to answer yet: route a sentence first, or name a node"
            )
        incoming = Envelope(
            sender=source,
            recipient=target,
            turn=1,
            volatileState=VolatileState(internalTimeTick=0),
            payload=Payload(
                naturalLanguage=sentence,
                abstractSyntaxTree=tree,
                smtConstraints=SMTConstraints(z3Status=NO_ASSERTIONS_STATUS),
            ),
        )
        reply = generate_node_response(target, "proponent", self._config.node_dir, incoming)
        return {"type": "node_reply", "envelope": reply.to_dict()}


class _Connection:
    """The read state of one client connection: its buffer and its session state."""

    __slots__ = ("sock", "buffer", "authenticated", "last_seen")

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buffer = bytearray()
        self.authenticated = False
        self.last_seen = time.monotonic()

    def touch(self) -> None:
        self.last_seen = time.monotonic()


class DaemonServer:
    """The single threaded listener: one selector loop, one request at a time.

    The loop accepts connections, reads whatever lines a client sent, and serves
    the requests in the order they arrived. Serving is sequential on purpose: the
    Z3 solver the session reuses is not thread safe, and a web service gets the
    same correctness the orchestrator gets, one turn at a time.
    """

    def __init__(
        self,
        config: DaemonConfig,
        session: DaemonSession,
        idle_timeout: float = DAEMON_IDLE_TIMEOUT_SECONDS,
        sweep_interval: float = DAEMON_SWEEP_INTERVAL_SECONDS,
    ):
        self._config = config
        self._session = session
        self._idle_timeout = idle_timeout
        self._sweep_interval = sweep_interval
        self._stopping = False
        self._connections: Dict[socket.socket, _Connection] = {}
        self._selector: Optional[selectors.BaseSelector] = None
        self._listener: Optional[socket.socket] = None

    def stop(self) -> None:
        """Asks the loop to end after the request being served."""
        self._stopping = True

    def serve_forever(self, on_listening: Optional[Callable[[Dict[str, Any]], None]] = None) -> int:
        """Binds the socket and serves until shutdown, end of life or Ctrl+C.

        ``on_listening`` receives the listening payload once the bind succeeded,
        so the caller can announce the real address (the ephemeral port matters
        when the caller asked for port 0) before a single client can arrive.
        """
        selector = selectors.DefaultSelector()
        self._selector = selector
        server = self._bind()
        self._listener = server
        selector.register(server, selectors.EVENT_READ)
        if on_listening is not None:
            on_listening(self._listening_payload(server.getsockname()[1]))
        try:
            while not self._stopping:
                for key, _mask in selector.select(timeout=self._sweep_interval):
                    if key.fileobj is server:
                        self._accept_pending()
                    else:
                        self._handle_readable(key.fileobj)
                    if self._stopping:
                        break
                self._sweep_idle()
        except KeyboardInterrupt:
            # Ctrl+C ends the daemon the way /esc ends the REPL: cleanly.
            pass
        finally:
            self._close_all(server)
        return 0

    def _bind(self) -> socket.socket:
        """Creates, binds and listens the listening socket, or raises DaemonError."""
        host, port = self._config.host, self._config.port
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as error:
            raise DaemonError("cannot resolve listen host " + host + ": " + str(error))
        if not infos:
            raise DaemonError("cannot resolve listen host " + host)
        family, socktype, proto, _canon, addr = infos[0]
        sock = socket.socket(family, socktype, proto)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(addr)
            sock.listen(16)
            sock.setblocking(False)
        except OSError as error:
            sock.close()
            raise DaemonError(
                "cannot listen on " + host + ":" + str(port) + ": " + str(error)
            )
        return sock

    def _listening_payload(self, port: int) -> Dict[str, Any]:
        return {
            "type": "listening",
            "protocol": DAEMON_PROTOCOL_VERSION,
            "host": self._config.host,
            "port": port,
            "capabilities": list(self._config.capabilities),
            "token_required": self._config.token is not None,
        }

    def _accept_pending(self) -> None:
        """Accepts every pending connection, each one non blocking and read watched."""
        assert self._listener is not None
        while True:
            try:
                client, _addr = self._listener.accept()
            except (BlockingIOError, OSError):
                return
            client.setblocking(False)
            self._connections[client] = _Connection(client)
            if self._selector is not None:
                self._selector.register(client, selectors.EVENT_READ)

    def _handle_readable(self, sock: socket.socket) -> None:
        conn = self._connections.get(sock)
        if conn is None:
            self._drop(sock)
            return
        try:
            data = sock.recv(65536)
        except (ConnectionResetError, OSError):
            self._drop(sock)
            return
        if not data:
            # The client went away without a goodbye: the slot is released.
            self._drop(sock)
            return
        conn.touch()
        conn.buffer += data
        if len(conn.buffer) > DAEMON_MAX_LINE_BYTES:
            self._send_and_close(
                sock,
                {"type": "error", "message": "the request line exceeds "
                 + str(DAEMON_MAX_LINE_BYTES) + " bytes"},
            )
            return
        while b"\n" in conn.buffer:
            line, conn.buffer = conn.buffer.split(b"\n", 1)
            if not self._process_line(conn, line):
                break

    def _process_line(self, conn: _Connection, line: bytes) -> bool:
        """Handles one complete request line; False means the connection is done."""
        try:
            text = line.decode("utf-8").strip()
        except UnicodeDecodeError:
            self._send_and_close(
                conn.sock,
                {"type": "error", "message": "the request line is not valid UTF-8"},
            )
            return False
        if not text:
            return True
        try:
            request = json.loads(text)
        except json.JSONDecodeError as exc:
            self._send(conn.sock, {"type": "error", "message": "Invalid JSON request: " + str(exc)})
            return True
        if not isinstance(request, dict):
            self._send(conn.sock, {"type": "error", "message": "Daemon request must be a JSON object."})
            return True
        if not conn.authenticated:
            return self._handshake(conn, request)
        return self._dispatch(conn, request)

    def _handshake(self, conn: _Connection, request: Dict[str, Any]) -> bool:
        """The first line of a session: protocol and token, or the drop."""
        offered = request.get("protocol")
        if offered != DAEMON_PROTOCOL_VERSION:
            self._send_and_close(
                conn.sock,
                {"type": "error", "message": "protocol mismatch: the daemon serves "
                 + DAEMON_PROTOCOL_VERSION + ", the client offered " + repr(offered) + "."},
            )
            return False
        token = self._config.token
        if token is not None:
            presented = request.get("token")
            if not isinstance(presented, str) or not hmac.compare_digest(presented, token):
                self._send_and_close(
                    conn.sock,
                    {"type": "error", "message": "the daemon requires the shared token in the handshake"},
                )
                return False
        conn.authenticated = True
        self._send(conn.sock, self._hello())
        return True

    def _hello(self) -> Dict[str, Any]:
        return {
            "type": "hello",
            "protocol": DAEMON_PROTOCOL_VERSION,
            "capabilities": list(self._config.capabilities),
            "token_required": self._config.token is not None,
            "topology": self._session.topology_info(),
            "gateway": "topology" if self._config.topology_config is not None else "default",
        }

    def _dispatch(self, conn: _Connection, request: Dict[str, Any]) -> bool:
        """Serves one authenticated request; False means the connection is done."""
        request_type = request.get("type")
        if request_type == "ping":
            self._send(conn.sock, {"type": "pong"})
            return True
        if request_type == "bye":
            self._send(conn.sock, {"type": "bye"})
            self._drop(conn.sock)
            return False
        if request_type == "shutdown":
            # The daemon ends deterministically: this client gets the ack, the
            # loop stops and every other connection is released cleanly.
            self._send(conn.sock, {"type": "shutdown_ack"})
            self.stop()
            return False
        if request_type in ("route", "ask", "reply") and request_type not in self._config.capabilities:
            self._send(
                conn.sock,
                {"type": "error", "message": "capability " + repr(request_type)
                 + " is not enabled on this daemon: start it with --allow to expose it"},
            )
            return True
        try:
            if request_type == "route":
                response = self._session.handle_route(str(request.get("text") or ""))
            elif request_type == "ask":
                response = self._session.handle_ask(
                    str(request.get("question") or ""), request.get("lang")
                )
            elif request_type == "reply":
                response = self._session.handle_reply(str(request.get("node") or ""))
            else:
                self._send(
                    conn.sock,
                    {"type": "error", "message": "Unknown daemon request type: "
                     + repr(request_type) + "."},
                )
                return True
        except DaemonError as error:
            self._send(conn.sock, {"type": "error", "message": str(error)})
            return True
        except GatewayBridgeError as error:
            self._send(
                conn.sock,
                {"type": "error", "message": "the topology gateway could not be discovered: "
                 + str(error)},
            )
            return True
        except (OrchestratorError, OSError) as error:
            # A routing or topology failure is reported to the client and the
            # daemon keeps serving: the refusal carries the closest declared node
            # spellings when a topology is loaded, like the REPL does.
            payload: Dict[str, Any] = {"type": "error", "message": str(error)}
            if request_type == "route":
                hints = self._session.hints_for(str(request.get("text") or ""))
                if hints:
                    payload["hints"] = hints
            self._send(conn.sock, payload)
            return True
        except Exception as error:
            # A request that fails in its own way stays a report, never a crash:
            # the connection survives and the next line is served as usual.
            self._send(
                conn.sock,
                {"type": "error", "message": "the request failed: "
                 + type(error).__name__ + ": " + str(error)},
            )
            return True
        self._send(conn.sock, response)
        return True

    def _send(self, sock: socket.socket, message: Dict[str, Any]) -> bool:
        """Emits exactly one compact JSON line on a connection, or False when it broke."""
        try:
            sock.sendall((json.dumps(message) + "\n").encode("utf-8"))
            return True
        except OSError:
            return False

    def _send_and_close(self, sock: socket.socket, message: Dict[str, Any]) -> None:
        self._send(sock, message)
        # A half close first: the queued line travels ahead of the FIN, so the
        # client reads the refusal instead of meeting a bare reset on Windows.
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        self._drop(sock)

    def _drop(self, sock: socket.socket) -> None:
        """Releases one connection: selector, registry and socket, in that order."""
        self._connections.pop(sock, None)
        if self._selector is not None:
            try:
                self._selector.unregister(sock)
            except (KeyError, ValueError):
                pass
        try:
            sock.close()
        except OSError:
            pass

    def _sweep_idle(self) -> None:
        now = time.monotonic()
        for sock in list(self._connections):
            if now - self._connections[sock].last_seen > self._idle_timeout:
                self._drop(sock)

    def _close_all(self, server: socket.socket) -> None:
        for sock in list(self._connections):
            self._drop(sock)
        if self._selector is not None:
            try:
                self._selector.unregister(server)
            except (KeyError, ValueError):
                pass
            self._selector.close()
            self._selector = None
        try:
            server.close()
        except OSError:
            pass
        self._listener = None


def run_daemon(args) -> int:
    """Starts the daemon from the parsed command line and serves until it stops.

    Every start-up rule lives here: the listen address, the capability list, the
    token requirement of a network facing bind, and the topology binding, which a
    session loads once so a broken topology is a start-up error and not a per
    request one. The listening payload travels on stdout as one JSON line, the
    human announcement on stderr, so a script can read the real address and a
    person can still see what started.
    """
    listen = args.listen if args.listen else DAEMON_DEFAULT_LISTEN
    try:
        host, port = parse_listen_address(listen)
    except DaemonError as error:
        print("lllayer: " + str(error), file=sys.stderr)
        return 2
    try:
        capabilities = parse_allowed_capabilities(args.allow)
    except DaemonError as error:
        print("lllayer: " + str(error), file=sys.stderr)
        return 2
    token = args.token
    if not is_loopback_host(host) and not token:
        # The check happens before the bind: a network facing daemon never opens
        # a socket without the token that would guard it.
        print(
            "lllayer: listening on a non loopback address requires --token: "
            + host + " is reachable from the network",
            file=sys.stderr,
        )
        return 2
    topology_config = Path(args.topology_config) if args.topology_config else None
    binding = None
    if topology_config is not None:
        try:
            binding = load_topology_binding(topology_config)
        except (OrchestratorError, OSError) as error:
            print("lllayer: " + str(error), file=sys.stderr)
            return 2
    config = DaemonConfig(
        host=host,
        port=port,
        token=token,
        capabilities=capabilities,
        topology_config=topology_config,
        grammar=args.grammar,
        model_package=Path(args.model_package) if args.model_package else None,
        dataset_root=Path(args.dataset_root) if args.dataset_root else None,
        node_dir=Path(args.node_dir).resolve() if args.node_dir else None,
        device=args.device,
        max_decode_steps=args.max_decode_steps,
        no_gateway_inline=bool(getattr(args, "no_gateway_inline", False)),
    )
    session = DaemonSession(config, binding=binding)
    server = DaemonServer(config, session)

    def announce(payload: Dict[str, Any]) -> None:
        print(json.dumps(payload))
        sys.stdout.flush()
        print(
            "lllayer daemon listening on " + str(payload["host"]) + ":"
            + str(payload["port"]) + " (protocol " + DAEMON_PROTOCOL_VERSION
            + ", capabilities: " + " ".join(payload["capabilities"]) + ")",
            file=sys.stderr,
        )

    try:
        return server.serve_forever(on_listening=announce)
    except DaemonError as error:
        # A bind failure (port taken, permission denied) is a start-up error.
        print("lllayer: " + str(error), file=sys.stderr)
        return 2