"""Daemon mode tests: lllayer listens on a socket and serves many clients.

The daemon is the network face of lllayer: ``lllayer --daemon`` binds a socket
and answers one JSON line request per client with the same router, gateway and
honest refusals the REPL uses. These tests drive it the way a web service does,
over real sockets against real spawned daemons, and they guard the boundaries
that keep the mode safe: the client first handshake, the token required on a
network bind, the capability gate, and the clean end of the process on shutdown.
The resident ``--serve`` protocol is a different line and stays untouched.
"""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOPOLOGY_FILE = REPO_ROOT / "config" / "topology.json"


def _environment():
    """The environment every lllayer launch needs: the package under src on the path."""
    environment = dict(os.environ)
    package_parent = str(REPO_ROOT / "src")
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = package_parent if not existing else package_parent + os.pathsep + existing
    return environment


def run_lllayer(arguments):
    """Runs one lllayer launch to completion and returns the process result."""
    return subprocess.run(
        [sys.executable, "-m", "lingologos_orchestrator.lllayer"] + list(arguments),
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
        env=_environment(),
    )


def spawn_daemon(*extra_arguments):
    """Starts one daemon on an ephemeral port and returns (process, listening payload).

    The listening line is the first line on stdout: it carries the real address,
    which matters because the tests always ask for port 0 and let the operating
    system pick the port.
    """
    process = subprocess.Popen(
        [sys.executable, "-m", "lingologos_orchestrator.lllayer", "--daemon",
         "--listen", "127.0.0.1:0"] + list(extra_arguments),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
        env=_environment(),
    )
    line = process.stdout.readline()
    assert line, "the daemon emitted no listening line"
    payload = json.loads(line)
    assert payload["type"] == "listening"
    assert payload["protocol"] == "lllayer-daemon-v1"
    return process, payload


class DaemonClient:
    """One socket session against a running daemon, line delimited JSON both ways."""

    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        self.stream = self.sock.makefile("rwb")

    def send(self, message):
        self.stream.write((json.dumps(message) + "\n").encode("utf-8"))
        self.stream.flush()

    def send_raw(self, line):
        self.stream.write(line if isinstance(line, bytes) else line.encode("utf-8"))
        self.stream.flush()

    def receive(self):
        line = self.stream.readline()
        assert line, "the daemon closed the connection without answering"
        return json.loads(line.decode("utf-8"))

    def handshake(self, protocol="lllayer-daemon-v1", token=None):
        request = {"type": "handshake", "protocol": protocol}
        if token is not None:
            request["token"] = token
        self.send(request)
        return self.receive()

    def close(self):
        try:
            self.stream.close()
        finally:
            self.sock.close()


# ---------------------------------------------------------------------------
# Start-up rules (unit level)
# ---------------------------------------------------------------------------
def test_parse_listen_address_accepts_and_refuses():
    from lingologos_orchestrator.lllayer_daemon import DaemonError, parse_listen_address

    assert parse_listen_address("127.0.0.1:8765") == ("127.0.0.1", 8765)
    assert parse_listen_address("localhost:0") == ("localhost", 0)
    assert parse_listen_address("[::1]:9000") == ("::1", 9000)
    for bad in ("", "127.0.0.1", "localhost:", "abc:x", "1.2.3.4:99999", "host::1", "[::1]9000"):
        with pytest.raises(DaemonError):
            parse_listen_address(bad)


def test_is_loopback_host_only_proves_local():
    from lingologos_orchestrator.lllayer_daemon import is_loopback_host

    assert is_loopback_host("localhost")
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("::1")
    # Everything the daemon cannot prove local counts as network facing.
    assert not is_loopback_host("0.0.0.0")
    assert not is_loopback_host("192.168.1.5")
    assert not is_loopback_host("example.com")


def test_parse_allowed_capabilities_always_keeps_route():
    from lingologos_orchestrator.lllayer_daemon import (
        DAEMON_CAPABILITIES,
        DaemonError,
        parse_allowed_capabilities,
    )

    assert parse_allowed_capabilities(None) == DAEMON_CAPABILITIES
    assert parse_allowed_capabilities("route") == ("route",)
    assert parse_allowed_capabilities("ask,route") == ("route", "ask")
    with pytest.raises(DaemonError):
        parse_allowed_capabilities("")
    with pytest.raises(DaemonError):
        parse_allowed_capabilities("route,teleport")


def test_daemon_refuses_a_bad_listen_address_or_allow_list():
    result = run_lllayer(["--daemon", "--listen", "not-an-address"])
    assert result.returncode == 2
    assert "HOST:PORT" in result.stderr
    result = run_lllayer(["--daemon", "--allow", "teleport"])
    assert result.returncode == 2
    assert "teleport" in result.stderr


def test_daemon_flags_never_combine_with_other_modes():
    result = run_lllayer(["--daemon", "--serve"])
    assert result.returncode == 2
    assert "--daemon cannot be combined with --serve" in result.stderr
    result = run_lllayer(["--listen", "127.0.0.1:9"])
    assert result.returncode == 2
    assert "require --daemon" in result.stderr
    result = run_lllayer(["--token", "secret"])
    assert result.returncode == 2
    assert "require --daemon" in result.stderr


def test_daemon_never_binds_a_network_socket_without_a_token():
    # The check happens before the bind, so the refusal is observable without
    # opening anything: 0.0.0.0 is the clearest network facing address.
    result = run_lllayer(["--daemon", "--listen", "0.0.0.0:0"])
    assert result.returncode == 2
    assert "--token" in result.stderr
    assert "non loopback" in result.stderr


# ---------------------------------------------------------------------------
# The serving session itself (unit level, no socket involved)
# ---------------------------------------------------------------------------
def _session_config(**overrides):
    from lingologos_orchestrator.lllayer_daemon import DAEMON_CAPABILITIES, DaemonConfig

    fields = dict(
        host="127.0.0.1",
        port=0,
        token=None,
        capabilities=DAEMON_CAPABILITIES,
        topology_config=None,
        grammar="auto",
        model_package=None,
        dataset_root=None,
        node_dir=None,
        device="cpu",
        max_decode_steps=None,
        no_gateway_inline=False,
    )
    fields.update(overrides)
    return DaemonConfig(**fields)


def test_session_route_and_ask_work_without_a_topology():
    from lingologos_orchestrator.lllayer_daemon import DaemonError, DaemonSession

    session = DaemonSession(_session_config())
    assert session.topology_info() is None
    # A reply before any sentence was routed is an honest refusal, never a guess.
    with pytest.raises(DaemonError):
        session.handle_reply("")
    routed = session.handle_route("passa da agente alfa ad arbitro logico")
    assert routed["type"] == "routed"
    assert routed["result"]["tree"].strip() != ""
    answer = session.handle_ask("2 + 2")
    assert answer["type"] == "answer"
    assert answer["reply"] != ""
    # A named node answers even with no route: the envelope is the node reply.
    reply = session.handle_reply("agente_alfa")
    assert reply["type"] == "node_reply"
    assert isinstance(reply["envelope"], dict)


def test_session_with_topology_routes_and_answers_the_target_node():
    from lingologos_orchestrator.lllayer_daemon import DaemonSession
    from lingologos_orchestrator.lllayer_text import load_topology_binding

    session = DaemonSession(
        _session_config(topology_config=TOPOLOGY_FILE),
        binding=load_topology_binding(TOPOLOGY_FILE),
    )
    info = session.topology_info()
    assert info is not None
    assert "agente_alfa" in info["nodes"]
    routed = session.handle_route("passa da agente alfa ad arbitro logico")
    assert routed["result"]["tree"] == "( Transition agente_alfa arbitro_logico )"
    # No node named: the reply answers the target the route just declared.
    reply = session.handle_reply("")
    assert reply["type"] == "node_reply"
    assert "arbitro_logico" in json.dumps(reply["envelope"])


# ---------------------------------------------------------------------------
# The listener over real sockets
# ---------------------------------------------------------------------------
def test_daemon_handshake_ping_bye_and_shutdown():
    from lingologos_orchestrator.lllayer_daemon import DAEMON_PROTOCOL_VERSION

    process, payload = spawn_daemon()
    try:
        assert payload["port"] > 0
        assert payload["capabilities"] == ["route", "ask", "reply"]
        assert payload["token_required"] is False
        client = DaemonClient(payload["port"])
        hello = client.handshake()
        assert hello["type"] == "hello"
        assert hello["protocol"] == DAEMON_PROTOCOL_VERSION
        assert hello["gateway"] == "default"
        client.send({"type": "ping"})
        assert client.receive()["type"] == "pong"
        client.send({"type": "bye"})
        assert client.receive()["type"] == "bye"
        client.close()
        # A shutdown request ends the daemon deterministically with exit code 0.
        second = DaemonClient(payload["port"])
        assert second.handshake()["type"] == "hello"
        second.send({"type": "shutdown"})
        assert second.receive()["type"] == "shutdown_ack"
        assert process.wait(timeout=30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_daemon_route_and_ask_over_a_socket():
    process, payload = spawn_daemon()
    try:
        client = DaemonClient(payload["port"])
        client.handshake()
        client.send({"type": "route", "text": "passa da agente alfa ad arbitro logico"})
        routed = client.receive()
        assert routed["type"] == "routed"
        assert routed["result"]["grammar"] != ""
        client.send({"type": "ask", "question": "2 + 2"})
        answer = client.receive()
        assert answer["type"] == "answer"
        assert answer["lang"] == "it"
        assert "4" in answer["reply"]
        # An empty request is refused by name, and the session keeps serving.
        client.send({"type": "route", "text": "   "})
        refusal = client.receive()
        assert refusal["type"] == "error"
        assert "no text" in refusal["message"]
        client.send({"type": "ping"})
        assert client.receive()["type"] == "pong"
        client.send({"type": "shutdown"})
        assert client.receive()["type"] == "shutdown_ack"
        assert process.wait(timeout=30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_daemon_route_with_topology_declares_the_session():
    process, payload = spawn_daemon("--topology-config", str(TOPOLOGY_FILE))
    try:
        assert payload["capabilities"] == ["route", "ask", "reply"]
        client = DaemonClient(payload["port"])
        hello = client.handshake()
        assert hello["gateway"] == "topology"
        assert hello["topology"] is not None
        assert "agente_alfa" in hello["topology"]["nodes"]
        client.send({"type": "route", "text": "passa da agente alfa ad arbitro logico"})
        routed = client.receive()
        assert routed["result"]["tree"] == "( Transition agente_alfa arbitro_logico )"
        client.send({"type": "reply"})
        reply = client.receive()
        assert reply["type"] == "node_reply"
        assert "arbitro_logico" in json.dumps(reply["envelope"])
        client.close()
        process.kill()
        process.wait(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_daemon_refuses_a_foreign_protocol_at_the_handshake():
    process, payload = spawn_daemon()
    try:
        client = DaemonClient(payload["port"])
        refused = client.handshake(protocol="lllayer-serve-v1")
        assert refused["type"] == "error"
        assert "protocol mismatch" in refused["message"]
        assert "lllayer-daemon-v1" in refused["message"]
        # The refusal closes the connection: the next read meets the end.
        with pytest.raises((ConnectionResetError, OSError, AssertionError)):
            client.receive()
        client.close()
        process.kill()
        process.wait(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_daemon_token_guards_the_handshake():
    process, payload = spawn_daemon("--token", "s3cr3t-shared")
    try:
        assert payload["token_required"] is True
        # No token at all: refused and dropped.
        first = DaemonClient(payload["port"])
        refused = first.handshake()
        assert refused["type"] == "error"
        assert "token" in refused["message"]
        with pytest.raises((ConnectionResetError, OSError, AssertionError)):
            first.receive()
        first.close()
        # A wrong token: refused the same way.
        second = DaemonClient(payload["port"])
        refused = second.handshake(token="wrong-token")
        assert refused["type"] == "error"
        assert "token" in refused["message"]
        second.close()
        # The right token: the session opens and says so in the hello.
        third = DaemonClient(payload["port"])
        hello = third.handshake(token="s3cr3t-shared")
        assert hello["type"] == "hello"
        assert hello["token_required"] is True
        third.send({"type": "ping"})
        assert third.receive()["type"] == "pong"
        third.close()
        process.kill()
        process.wait(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_daemon_malformed_requests_keep_the_session_usable():
    process, payload = spawn_daemon()
    try:
        client = DaemonClient(payload["port"])
        client.handshake()
        # Broken JSON is an error line, not a dead connection.
        client.send_raw("{broken json\n")
        refusal = client.receive()
        assert refusal["type"] == "error"
        assert "Invalid JSON" in refusal["message"]
        # A JSON array is not a request either.
        client.send_raw("[1, 2, 3]\n")
        refusal = client.receive()
        assert refusal["type"] == "error"
        # An unknown request type is refused by name, session still alive.
        client.send({"type": "teleport"})
        refusal = client.receive()
        assert refusal["type"] == "error"
        assert "teleport" in refusal["message"]
        client.send({"type": "ping"})
        assert client.receive()["type"] == "pong"
        client.close()
        process.kill()
        process.wait(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_daemon_capability_gate_refuses_what_allow_did_not_name():
    process, payload = spawn_daemon("--allow", "route")
    try:
        client = DaemonClient(payload["port"])
        hello = client.handshake()
        assert hello["capabilities"] == ["route"]
        # route stays served whatever the allow list names.
        client.send({"type": "route", "text": "passa da agente alfa ad arbitro logico"})
        assert client.receive()["type"] == "routed"
        # ask and reply are honest refusals that name the flag.
        client.send({"type": "ask", "question": "2 + 2"})
        refusal = client.receive()
        assert refusal["type"] == "error"
        assert "--allow" in refusal["message"]
        client.send({"type": "reply"})
        refusal = client.receive()
        assert refusal["type"] == "error"
        assert "--allow" in refusal["message"]
        # The session itself is untouched by a refused request.
        client.send({"type": "ping"})
        assert client.receive()["type"] == "pong"
        client.close()
        process.kill()
        process.wait(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_daemon_sweeps_a_connection_that_goes_idle():
    from lingologos_orchestrator.lllayer_daemon import DaemonServer, _Connection

    server = DaemonServer(_session_config(), None, idle_timeout=0.0, sweep_interval=60.0)
    stale = socket.socket()
    conn = _Connection(stale)
    conn.last_seen = time.monotonic() - 10.0
    server._connections[stale] = conn
    server._sweep_idle()
    assert stale not in server._connections
    # The socket itself was released, so a second sweep stays harmless.
    server._sweep_idle()
    assert server._connections == {}