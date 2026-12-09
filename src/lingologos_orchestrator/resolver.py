"""Universal transport resolver for LingoLOGOS federated nodes.

Supports:
  1. local: Filesystem-resident resources in workspace.
  2. git: Remote git repositories dynamically cloned/updated into a local cache.
  3. http: Remote HTTP/REST endpoints for offloading computational or SMT tasks.

Failures of the git transport are reported as OrchestratorError with an English message, so a
session never dies on a raw subprocess traceback coming from the transport layer.

Transport safety of the git source is enforced before any git subprocess is started, through
validate_git_source in the schema module: the "ext::" family of transport prefixes, values that
begin with '-' or '!', and schemes outside the allowlist are refused, because git would read them
as instructions rather than as the location of a repository. A source naming a network host is
cloned only when the operator opts in with the --allow-remote switch or the allow_remote_clones
key of the federation file; plain paths and file:// URLs stay available by default.

Follows English-only, ASCII-only rules and avoids apostrophes.
"""

import subprocess
import pathlib
from typing import Dict, Any, Union, Optional, Sequence

from .config import GIT_SYNC_TIMEOUT_SECONDS
from .schema import (
    ALLOW_REMOTE_CLONES_FLAG,
    ALLOW_REMOTE_CLONES_KEY,
    GitTransportError,
    OrchestratorError,
    is_remote_git_source,
    validate_git_source,
)

#: Budget for one git synchronisation of a remote node, in seconds. The value lives in the
#: central configuration module; the name stays importable from here for compatibility.
GIT_TIMEOUT_SECONDS = GIT_SYNC_TIMEOUT_SECONDS


def _local_base_dir(node_config: Dict[str, Any], workspace_dir: Optional[pathlib.Path]) -> pathlib.Path:
    """Returns the absolute local base directory declared for a node.

    A relative local_cache_path is anchored on the workspace so that a session started from any
    working directory reads and writes the same cache folder.
    """
    base = pathlib.Path(node_config.get("local_cache_path") or ".")
    if base.is_absolute():
        return base.resolve()
    return (pathlib.Path(workspace_dir or ".") / base).resolve()


def _run_git(arguments: Sequence[str], repo_url: str) -> None:
    """Runs one git command, reporting every transport failure as an orchestrator error.

    The raw subprocess exceptions leak the operating system wording and abort the session with a
    traceback, while the orchestrator protocol asks for OrchestratorError with an English message.
    """
    try:
        subprocess.run(
            ["git", *arguments],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise OrchestratorError(
            f"Git synchronisation of '{repo_url}' timed out after {GIT_TIMEOUT_SECONDS} seconds."
        ) from exc
    except subprocess.CalledProcessError as exc:
        reason = (exc.stderr or "").strip() or f"git {arguments[0]} exited with {exc.returncode}"
        raise OrchestratorError(f"Git synchronisation of '{repo_url}' failed: {reason}") from exc
    except OSError as exc:
        raise OrchestratorError(
            f"Git executable could not be started while resolving '{repo_url}': {exc}"
        ) from exc


def resolve_node_transport(
    node_config: Dict[str, Any],
    workspace_dir: Optional[pathlib.Path] = None,
    allow_remote_clones: bool = False,
) -> Union[pathlib.Path, str]:
    """Resolves execution location or remote target for a given node configuration.

    For git transport the repository is synchronized into the local cache directory: a shallow
    clone on the first encounter, an incremental pull afterwards. The declared source is validated
    first (see validate_git_source), and a source naming a network host is synchronized only when
    allow_remote_clones is set, so a topology file cannot pull code from the network by itself.
    """
    transport = node_config.get("transport", "local")

    if transport == "git":
        node_id = node_config.get("node_id", "unknown")
        repo_url = validate_git_source(node_config.get("remote_source"))

        if is_remote_git_source(repo_url) and not allow_remote_clones:
            raise GitTransportError(
                f"Git source '{repo_url}' of node '{node_id}' names a network host and was not "
                f"synchronized, because remote cloning is opt-in. Pass {ALLOW_REMOTE_CLONES_FLAG} "
                f"on the command line or set the '{ALLOW_REMOTE_CLONES_KEY}' key of the federation "
                "file to true to enable it."
            )

        branch = node_config.get("branch", "main")
        # The branch reaches git as the argument of --branch, so a value that starts with '-'
        # would be parsed as one of the options of the clone command rather than as a name.
        if not isinstance(branch, str) or not branch.strip() or branch.strip().startswith("-"):
            raise GitTransportError(
                f"Rejected branch '{branch}' of node '{node_id}': a branch name starting with '-' "
                "is parsed by git as a command line option."
            )

        cache_path = _local_base_dir(node_config, workspace_dir)

        if not cache_path.exists():
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _run_git(
                ["clone", "--branch", branch, "--depth", "1", repo_url, str(cache_path)],
                repo_url,
            )
        else:
            _run_git(["-C", str(cache_path), "pull", "origin", branch], repo_url)

        return cache_path

    if transport == "http":
        # An http node without an endpoint is a broken federation declaration: the session
        # cannot route a single turn to it, so the failure is reported here with the name of
        # the node instead of raising a raw KeyError from the configuration lookup.
        endpoint_url = node_config.get("endpoint_url")
        if not isinstance(endpoint_url, str) or not endpoint_url.strip():
            node_id = node_config.get("node_id", "unknown")
            raise OrchestratorError(
                f"Node '{node_id}' declares the http transport but has no usable 'endpoint_url'; "
                "add a non-empty endpoint_url to the node configuration."
            )
        return endpoint_url

    return _local_base_dir(node_config, workspace_dir)


class NodeResolver:
    """Universal resolver for node resources across local, git, and http transports.

    allow_remote_clones carries the opt-in of the session for git sources naming a network host;
    it defaults to False, so a resolver built without the switch never clones from the network.
    """

    def __init__(
        self,
        workspace_dir: Optional[pathlib.Path] = None,
        allow_remote_clones: bool = False,
    ):
        self.workspace_dir = pathlib.Path(workspace_dir or ".").resolve()
        self.allow_remote_clones = bool(allow_remote_clones)

    def resolve(self, node_config: Dict[str, Any]) -> Dict[str, Any]:
        """Resolves node transport and locates required specification files.

        Returns a dictionary containing:
          - transport: str ('local', 'git', 'http')
          - root_path: pathlib.Path or None
          - endpoint_url: str or None
          - grammar_path: pathlib.Path or str
          - ontology_path: pathlib.Path or str
          - seed_path: pathlib.Path or str
        """
        transport = node_config.get("transport", "local")
        specs = node_config.get("specs", {})
        res = resolve_node_transport(
            node_config,
            workspace_dir=self.workspace_dir,
            allow_remote_clones=self.allow_remote_clones,
        )

        if transport == "http":
            return {
                "transport": "http",
                "root_path": None,
                "endpoint_url": str(res),
                "grammar_path": specs.get("grammar", ""),
                "ontology_path": specs.get("ontology", ""),
                "seed_path": specs.get("seed", ""),
                "node_dir": None,
                "auth_method": node_config.get("auth_method"),
                "auth_token_env": node_config.get("auth_token_env"),
            }

        # resolve_node_transport already anchors local and git caches on the workspace
        base_dir = pathlib.Path(res).resolve()
        grammar_rel = specs.get("grammar", "grammar.gf")
        ontology_rel = specs.get("ontology", "ontology.smt2")
        seed_rel = specs.get("seed", "seed_payload.json")

        ontology_path = (base_dir / ontology_rel).resolve()

        return {
            "transport": transport,
            "root_path": base_dir,
            "endpoint_url": None,
            "grammar_path": (base_dir / grammar_rel).resolve(),
            "ontology_path": ontology_path,
            "seed_path": (base_dir / seed_rel).resolve(),
            "node_dir": ontology_path.parent,
            "auth_method": None,
            "auth_token_env": None,
        }
