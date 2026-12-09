"""Isolated process execution wrapper for LingoLOGOS nodes.

Ensures strict process decoupling: nodes are never imported as Python modules.
Communication occurs exclusively via CLI subprocess standard I/O streams.

A local node used to be started again for every single turn, which paid the interpreter start-up
and the package import of the node on each request. The runner now keeps one long lived process per
declared node, the same node script the one shot path invokes, and talks to it through line
delimited JSON: a handshake line when the process is up, then one request line and one reply line
per turn. The process is restarted transparently when it dies or when the specification files it
reads change on disk, and it is always shut down, both by :meth:`NodeProcessRunner.close` and by an
exit hook, so a session never leaves orphan child processes behind.

Node scripts that predate resident mode, which is every node folder shipped by the datasets, never
announce the handshake line. The runner detects the silence and falls back to the single shot
contract those scripts were written to: one short lived process per turn, the envelope on stdin
until end of input and the reply envelope on stdout.
"""

import os
import sys
import json
import atexit
import shutil
import queue
import threading
import subprocess
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import httpx

from .config import NODE_HANDSHAKE_GRACE_SECONDS
from .schema import Envelope, OrchestratorError


class ProcessExecutionError(OrchestratorError):
    """Raised when an isolated node process fails or exits with an error code."""
    def __init__(self, node_id: str, exit_code: int, stderr: str, stdout: str):
        super().__init__(
            f"Node process '{node_id}' failed with exit code {exit_code}.\n"
            f"Stderr: {stderr}\nStdout: {stdout}"
        )
        self.node_id = node_id
        self.exit_code = exit_code
        self.stderr = stderr
        self.stdout = stdout


class NodeHandshakeError(OrchestratorError):
    """Raised when a resident node process does not announce the expected line protocol."""
    pass


#: Line protocol a resident node must announce in its handshake line. A node script that predates
#: resident mode stays silent, and the runner answers it with one process per turn instead.
SERVE_PROTOCOL_VERSION = "lllayer-serve-v1"
SERVE_FLAG = "--serve"

#: Grace given to a process to announce the protocol before the runner decides the node script
#: predates resident mode. The value lives in the central configuration module; the name stays
#: importable from here for compatibility.
HANDSHAKE_GRACE_SECONDS = NODE_HANDSHAKE_GRACE_SECONDS

#: Decision on whether a program speaks the resident protocol, kept per command line. The node
#: folders of the datasets use one launcher for every node of a topology, so a single probe per
#: program settles the whole session and no node pays the grace twice.
_serve_support_cache: Dict[str, bool] = {}

#: Specification files that make a resident node stale when they change on disk. A node reads its
#: seed payload and its pre-recorded turn payloads from the node folder, and the orchestrator reads
#: the ontology and the grammar of the same folder, so a change to any of them is answered by
#: starting a fresh process rather than by serving an outdated artifact.
_STALE_CHECK_FILENAMES = ("ontology.smt2", "grammar.gf", "seed_payload.json")

#: Registry of runners holding a live process, drained by the exit hook. A runner removes itself
#: when it is closed, so the hook only ever touches processes that are still up.
_live_runners: List["NodeProcessRunner"] = []
_live_runners_lock = threading.Lock()


def _shutdown_live_runners() -> None:
    """Exit hook that shuts down every resident node process still running at interpreter exit."""
    with _live_runners_lock:
        pending = list(_live_runners)
    for runner in pending:
        try:
            runner.close()
        except Exception:  # pragma: no cover - best effort cleanup during shutdown
            pass


atexit.register(_shutdown_live_runners)


class _NodeProcessGone(OrchestratorError):
    """Internal signal: the resident process stopped while a request was in flight."""

    def __init__(self, node_id: str, exit_code: Optional[int], stderr: str):
        detail = f"exit code {exit_code}" if exit_code is not None else "the end of its output stream"
        super().__init__(
            f"Resident node process '{node_id}' stopped ({detail}) while a request was in flight."
            + (f"\nStderr: {stderr}" if stderr else "")
        )
        self.exit_code = exit_code
        self.stderr = stderr


class NodeProcessRunner:
    """Manages one resident isolated node process serving many turns.

    The process is started lazily on the first turn and reused afterwards. ``execute_turn`` performs
    the framing: it writes one JSON request line and reads one JSON reply line. Two conditions make
    the runner replace the process it holds: the process died, and the specification files of the
    node folder changed their modification time or size since the process was started.
    """

    def __init__(
        self,
        node_id: str,
        executable: str,
        role: str,
        datasets_dir: Path,
        workspace_dir: Optional[Path] = None,
        timeout_seconds: float = 30.0,
        node_dir: Optional[Path] = None,
    ):
        self.node_id = node_id
        self.executable_spec = executable
        self.role = role
        self.datasets_dir = Path(datasets_dir).resolve()
        # node_dir overrides the datasets_dir/node_id convention: a federated node reads its
        # specification files from a git cache or a macro node runs on the dataset of the node it
        # stands for, so the folder holding ontology.smt2 is not always the one named after the id.
        self.node_dir = Path(node_dir).resolve() if node_dir else None
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir else Path.cwd()
        self.timeout_seconds = timeout_seconds
        self.command_path = self._resolve_executable(executable)
        self.hardware_node_id: int = 0
        self.probe_peers: int = 0
        self.dataset_id: int = 0
        self.topology_ctrl_reg: Optional[str] = None

        # Resident process state. The lock serialises requests, because one process answers one
        # request at a time and the reply line must be matched to the request that produced it.
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._replies: Optional[queue.Queue] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._stderr_chunks: List[str] = []
        # True when the shutdown grace expired while the stderr reader was still draining, so
        # the collected stderr is known to be incomplete and stderr_text says so.
        self._stderr_truncated = False
        self._spec_fingerprint: Optional[Tuple[Tuple[str, int, int], ...]] = None
        self._closed = False
        # True once the probe showed the node script predates resident mode: the runner then
        # answers every turn with one short lived process instead of holding one resident.
        self._legacy = False

    @property
    def resolved_node_dir(self) -> Path:
        """Folder holding the specification files this node reads."""
        return self.node_dir if self.node_dir is not None else self.datasets_dir / self.node_id

    def _resolve_executable(self, executable: str) -> List[str]:
        """Resolves the executable path or command args."""
        # Direct path check
        if os.path.isfile(executable) and os.access(executable, os.X_OK):
            return [os.path.abspath(executable)]

        # Check in system PATH
        resolved = shutil.which(executable)
        if resolved:
            return [resolved]

        # Special fallback for lllayer if not yet on PATH
        if executable == "lllayer":
            # Can invoke python -m lingologos_orchestrator.lllayer
            return [sys.executable, "-m", "lingologos_orchestrator.lllayer"]

        # Default: attempt invocation directly
        return [executable]

    def _child_environment(self) -> Dict[str, str]:
        """Return an environment in which this package is importable by the node.

        A node launched as ``python -m lingologos_orchestrator.lllayer`` finds the package only
        when it is installed or when the folder holding it is on ``PYTHONPATH``. The node runs in
        its own working directory, so a relative entry inherited from the caller would not resolve
        there. The absolute folder is prepended and whatever the caller already had is kept behind
        it, so an installed deployment is unaffected.

        ``PYTHONIOENCODING`` pins the streams of the node to UTF-8: the envelope protocol is UTF-8
        JSON regardless of the console code page of the parent process, which is not UTF-8 on
        default Windows setups.
        """
        env = dict(os.environ)
        package_parent = str(Path(__file__).resolve().parent.parent)
        existing = env.get("PYTHONPATH", "")
        entries = [package_parent] if not existing else [package_parent, existing]
        env["PYTHONPATH"] = os.pathsep.join(entries)
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def _node_command(self, serve: bool) -> List[str]:
        """Builds the command line of the node process, with or without the resident flag."""
        cmd = list(self.command_path)
        cmd.extend([
            "--node-id", self.node_id,
            "--role", self.role,
            "--node-dir", str(self.resolved_node_dir),
            "--hardware-node-id", str(self.hardware_node_id),
            "--probe-peers", str(self.probe_peers),
            "--dataset-id", str(self.dataset_id),
        ])
        if serve:
            cmd.append(SERVE_FLAG)
        if self.topology_ctrl_reg:
            cmd.extend(["--topology-ctrl-reg", str(self.topology_ctrl_reg)])
        return cmd

    def _serve_command(self) -> List[str]:
        """Builds the command line of the resident node process."""
        return self._node_command(serve=True)

    def _spec_fingerprint_of(self, node_dir: Path) -> Tuple[Tuple[str, int, int], ...]:
        """Name, size and modification time of the specification files the node reads.

        Pre-recorded turn payloads are included, because a session can add a ``turn_N_payload.json``
        between two turns and the resident process must not keep answering from the old set.
        """
        entries: List[Tuple[str, int, int]] = []
        try:
            candidates = sorted(node_dir.iterdir())
        except OSError:
            return ()
        for path in candidates:
            name = path.name
            if name in _STALE_CHECK_FILENAMES or (
                name.startswith("turn_") and name.endswith("_payload.json")
            ):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                entries.append((name, stat.st_size, stat.st_mtime_ns))
        return tuple(entries)

    def _drain_stderr(self, stream) -> None:
        """Collects the stderr of the node so a failure can report what it printed."""
        try:
            for line in stream:
                self._stderr_chunks.append(line)
        except (ValueError, OSError):  # pragma: no cover - stream closed by process exit
            pass

    def _read_replies(self, stream) -> None:
        """Pump thread: pushes every JSON line the resident node prints onto the reply queue.

        Reading on a dedicated thread is what makes the per request timeout enforceable: the main
        thread waits on the queue with a deadline instead of blocking inside a pipe read, which
        cannot be interrupted on Windows. The queue sentinel tells the caller the process ended.
        """
        try:
            for line in stream:
                text = line.strip()
                if not text:
                    continue
                try:
                    self._replies.put(json.loads(text))
                except json.JSONDecodeError:
                    # Anything the node prints outside the protocol is kept as diagnostics.
                    self._stderr_chunks.append(text + "\n")
        except (ValueError, OSError):  # pragma: no cover - stream closed by process exit
            pass
        finally:
            self._replies.put(None)

    def _start_process(self) -> None:
        """Starts one resident node process and waits for its handshake line."""
        key = " ".join(self.command_path)
        if _serve_support_cache.get(key) is False:
            self._legacy = True
            return
        cmd = self._serve_command()
        try:
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                # Explicit UTF-8: the envelope protocol is UTF-8 JSON regardless of the console
                # code page of the parent process, which is not UTF-8 on default Windows setups
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(self.workspace_dir),
                env=self._child_environment(),
            )
        except Exception as exc:
            raise OrchestratorError(
                f"Failed to spawn resident process for node '{self.node_id}' with command {cmd}: {exc}"
            ) from exc

        self._process = process
        self._replies = queue.Queue()
        self._stderr_chunks = []
        self._stderr_truncated = False
        self._spec_fingerprint = self._spec_fingerprint_of(self.resolved_node_dir)
        self._reader_thread = threading.Thread(
            target=self._read_replies,
            args=(process.stdout,),
            name=f"node-{self.node_id}-reader",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(process.stderr,),
            name=f"node-{self.node_id}-stderr",
            daemon=True,
        )
        self._reader_thread.start()
        self._stderr_thread.start()

        with _live_runners_lock:
            if self not in _live_runners:
                _live_runners.append(self)

        # Startup handshake: a process that announces the protocol is kept resident. A process
        # that stays silent, or that dies before announcing anything, is a node script predating
        # resident mode: those read one envelope on stdin until end of input and answer once on
        # stdout, so the runner releases the probe and serves such a node with one process per
        # turn. A script that announces a different protocol version stays a hard error, because
        # that is a mismatch a fallback cannot paper over.
        handshake: Optional[dict] = None
        try:
            handshake = self._replies.get(timeout=HANDSHAKE_GRACE_SECONDS)
        except queue.Empty:
            pass
        if isinstance(handshake, dict) and handshake.get("type") == "handshake":
            if handshake.get("protocol") != SERVE_PROTOCOL_VERSION:
                detail = handshake.get("protocol")
                self._kill_process()
                raise NodeHandshakeError(
                    f"Resident node '{self.node_id}' announced protocol {detail!r}, expected "
                    f"{SERVE_PROTOCOL_VERSION!r}."
                )
            _serve_support_cache[key] = True
            return
        self._kill_process()
        self._legacy = True
        _serve_support_cache[key] = False

    def _await_message(self, deadline_seconds: float) -> Optional[dict]:
        """Reads one protocol message from the reply queue, or None when the node has ended."""
        if self._replies is None:  # pragma: no cover - defensive, guarded by callers
            raise _NodeProcessGone(self.node_id, None, self.stderr_text())
        try:
            return self._replies.get(timeout=max(0.1, deadline_seconds))
        except queue.Empty:
            self._kill_process()
            raise OrchestratorError(
                f"Node '{self.node_id}' did not answer within {self.timeout_seconds} seconds; "
                "its resident process was terminated."
            ) from None

    def stderr_text(self) -> str:
        """Stderr the resident process produced so far, for error reporting.

        When the shutdown grace expired while the stderr reader was still draining, the returned
        text ends with an explicit English notice, so a report never claims completeness while
        part of the node output was lost.
        """
        text = "".join(self._stderr_chunks)
        if self._stderr_truncated:
            text += (
                "[stderr truncated: the node stderr reader outlived the shutdown grace, so part "
                "of the node output was not collected.]\n"
            )
        return text

    def _join_stderr_briefly(self, seconds: float = 0.5) -> None:
        """Gives the stderr reader a short chance to finish before the text is reported."""
        thread = self._stderr_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=seconds)

    def is_alive(self) -> bool:
        """Reports whether this runner currently holds a live node process."""
        process = self._process
        return process is not None and process.poll() is None

    def process_pid(self) -> Optional[int]:
        """PID of the resident process, or None when the runner holds no process.

        The PID survives the death of the child until the pipes are closed, so a test can prove that
        a shutdown really released the process rather than only the reference to it.
        """
        process = self._process
        return None if process is None else process.pid

    def _kill_process(self) -> None:
        """Forcefully releases a process that stopped cooperating."""
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            process.kill()
        except OSError:  # pragma: no cover - process already gone
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - kill above should settle it
            pass
        self._close_streams(process)
        with _live_runners_lock:
            if self in _live_runners:
                _live_runners.remove(self)

    def _close_streams(self, process: subprocess.Popen) -> None:
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:  # pragma: no cover - already closed by the runtime
                pass

    def _stop_process(self) -> None:
        """Deterministic shutdown of the resident process: ask it to leave, then insist.

        The node is asked to exit through the protocol, which lets it flush and close its own
        streams. A process that ignores the request is terminated and then killed, so no child
        outlives the runner that owns it.
        """
        process = self._process
        self._process = None
        self._spec_fingerprint = None
        if process is None:
            return

        if process.poll() is None:
            try:
                if process.stdin is not None:
                    process.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
                    process.stdin.flush()
            except (BrokenPipeError, ValueError, OSError):
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:  # pragma: no cover - stubborn child
                    process.kill()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass

        self._close_streams(process)
        for thread in (self._reader_thread, self._stderr_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2)
        # A stderr reader that outlives the shutdown grace means part of the node output was
        # never collected: what is available is still reported, and the gap is marked so no
        # error report claims to be complete while output was lost.
        if self._stderr_thread is not None and self._stderr_thread.is_alive():
            self._stderr_truncated = True
        self._reader_thread = None
        self._stderr_thread = None

        with _live_runners_lock:
            if self in _live_runners:
                _live_runners.remove(self)

    def _restart_process(self) -> None:
        """Replaces the resident process after a death or after the node artifacts changed."""
        self._stop_process()
        self._start_process()

    def _ensure_process(self) -> None:
        """Brings the resident process up when it is missing, dead, or serving stale artifacts."""
        if self._process is None or self._process.poll() is not None:
            if self._process is not None:
                self._stop_process()
            self._start_process()
            return
        current = self._spec_fingerprint_of(self.resolved_node_dir)
        if current != self._spec_fingerprint:
            self._restart_process()

    def _transceive(self, request: dict) -> dict:
        """Writes one request line and returns the reply message of the resident node."""
        process = self._process
        stream = process.stdin if process is not None else None
        if stream is None:
            # The process is gone: give the stderr reader a moment to collect what the node
            # printed on its way out, so the error report carries the cause, not an empty string.
            self._join_stderr_briefly()
            raise _NodeProcessGone(self.node_id, None, self.stderr_text())
        try:
            stream.write(json.dumps(request) + "\n")
            stream.flush()
        except (BrokenPipeError, ValueError, OSError) as exc:
            self._join_stderr_briefly()
            raise _NodeProcessGone(self.node_id, process.poll(), self.stderr_text()) from exc

        deadline = self.timeout_seconds
        while True:
            message = self._await_message(deadline)
            if message is None:
                self._join_stderr_briefly()
                raise _NodeProcessGone(self.node_id, process.poll(), self.stderr_text())
            kind = message.get("type")
            if kind == "reply":
                return message
            if kind == "error":
                raise ProcessExecutionError(
                    node_id=self.node_id,
                    exit_code=0,
                    stderr=str(message.get("message", "")),
                    stdout="",
                )
            # A stray handshake or any other line is skipped, the reply is still on its way.

    def _run_single_shot(self, envelope: dict) -> dict:
        """Answers one turn with one short lived process, the contract node scripts predating
        resident mode were written to: the envelope arrives as JSON on stdin, the input stream is
        closed so the node sees the end of its request, and the reply envelope is the JSON object
        the process prints on stdout before it ends.
        """
        cmd = self._node_command(serve=False)
        try:
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(self.workspace_dir),
                env=self._child_environment(),
            )
        except Exception as exc:
            raise OrchestratorError(
                f"Failed to spawn process for node '{self.node_id}' with command {cmd}: {exc}"
            ) from exc
        try:
            stdout, stderr = process.communicate(
                input=json.dumps(envelope), timeout=self.timeout_seconds
            )
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise OrchestratorError(
                f"Node '{self.node_id}' did not answer within {self.timeout_seconds} seconds; "
                "its process was terminated."
            ) from None
        text = stdout.strip()
        start = text.find("{")
        if start >= 0:
            try:
                payload, _ = json.JSONDecoder().raw_decode(text[start:])
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                return payload
        raise ProcessExecutionError(
            node_id=self.node_id,
            exit_code=process.returncode,
            stderr=stderr,
            stdout=stdout,
        )

    def execute_turn(self, input_envelope: Envelope) -> Envelope:
        """Executes one turn on the resident node process passing the envelope as one request line.

        A process that died between two turns is started again and the request is retried once, so
        the caller sees the same envelope it would have seen from a healthy node. A node script
        that predates the resident protocol is answered by :meth:`_run_single_shot` instead.
        """
        if self._closed:
            raise OrchestratorError(
                f"Node '{self.node_id}' was shut down and cannot execute further turns."
            )

        request = {"type": "turn", "envelope": input_envelope.to_dict()}
        with self._lock:
            attempts = 0
            while True:
                attempts += 1
                self._ensure_process()
                if self._legacy:
                    return Envelope.from_dict(self._run_single_shot(request["envelope"]))
                try:
                    message = self._transceive(request)
                except _NodeProcessGone:
                    if attempts >= 2:
                        raise OrchestratorError(
                            f"Node '{self.node_id}' could not be served after a restart of its "
                            "resident process."
                        )
                    self._restart_process()
                    continue
                return Envelope.from_dict(message.get("envelope"))

    def close(self) -> None:
        """Shuts the resident process down deterministically and releases its streams."""
        self._closed = True
        with self._lock:
            self._stop_process()

    def __enter__(self) -> "NodeProcessRunner":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class HttpNodeRunner:
    """Manages execution of a remote HTTP/REST node via POST endpoint."""

    def __init__(
        self,
        node_id: str,
        endpoint_url: str,
        role: str = "node",
        auth_method: Optional[str] = None,
        auth_token: Optional[str] = None,
        timeout_seconds: float = 30.0,
    ):
        self.node_id = node_id
        self.endpoint_url = endpoint_url
        self.role = role
        self.auth_method = auth_method
        self.auth_token = auth_token
        self.timeout_seconds = timeout_seconds

    def execute_turn(self, input_envelope: Envelope) -> Envelope:
        """Sends the input envelope to the remote endpoint and parses the response envelope."""
        headers = {"Content-Type": "application/json"}
        if self.auth_method == "bearer_token" and self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"

        payload = input_envelope.to_dict()
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(self.endpoint_url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            raise OrchestratorError(
                f"HTTP node '{self.node_id}' failed request to {self.endpoint_url}: {exc}"
            ) from exc
        except ValueError as exc:
            raise OrchestratorError(
                f"HTTP node '{self.node_id}' replied with a body that is not valid JSON: {exc}"
            ) from exc

        # A malformed envelope is a protocol violation, not a transport failure, so it keeps
        # its SchemaValidationError type instead of being flattened into a transport error
        return Envelope.from_dict(data)

    def close(self) -> None:
        """Releases the runner. An HTTP node holds no local process, so this only marks it closed."""
        return None
