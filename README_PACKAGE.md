# LingoLOGOS

Grammatical induction engine and neuro-symbolic synthesis. The package
provides an interactive session REPL (`lllayer`) and a neuro-symbolic
orchestrator. The desktop workbench lives in the repository and is not
part of the installed package.

## Install

```bash
pip install lingologos
```

Optional extra: `pip install "lingologos[publish]"` for publishing assets
to a hub.

## Quick start

Datasets are not part of the package. They live in your workspace as
self-contained bundles, each with a `topology.json`. Point the REPL at one
and ask:

```bash
lllayer --topology-config datasets/genesis/topology.json
```

Inside the session, `/ask <question>` routes the question through the
dataset gateway and answers with a copyable receipt; `/status` reports
which gateway serves the session.

Without `--topology-config`, `/ask` still works through a built-in default
gateway (exact arithmetic and SMT-LIB); `/status` reports which gateway
serves the session. `/help` lists all session commands.

## Commands

- `lllayer` - interactive session REPL
- `lingologos-orchestrator` - batch orchestration

## License

CC0-1.0. See the `LICENSE` file.