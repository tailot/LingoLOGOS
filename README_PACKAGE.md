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
self-contained bundles, each with a `topology.json`, or you fetch them from
the package hub inside the session (below). Point the REPL at one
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

## Fetch a dataset

The package hub is one command away, inside the session:

```
lllayer
> /pkg list
> /pkg install math-stratum
> /pkg status
```

Packages land under `~/.lllayer/datasets/`, dependencies resolve themselves,
and a package the publisher disabled is refused by name. `/pkg info <name>`
shows a manifest before you install, `/pkg remove <name>` removes an installed
package. Point the REPL at the installed topology and ask:

```bash
lllayer --topology-config "$HOME/.lllayer/datasets/lingologos-math/topology.json"
```

## Commands

- `lllayer` - interactive session REPL
- `lingologos-orchestrator` - batch orchestration

## License

CC0-1.0. See the `LICENSE` file.