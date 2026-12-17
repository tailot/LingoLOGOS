# LingoLOGOS

Grammatical induction engine and neuro-symbolic synthesis. The package
provides an interactive session REPL (`lllayer`) and a neuro-symbolic
orchestrator. The desktop workbench lives in the repository and is not
part of the installed package.

## Install

```bash
pip install lingologos
```

That is the whole install for the REPL, the daemon, the tokenizer and the
formal Z3 verifier, and it decodes a sentence with the built-in alphabet of
the node.

Decoding with a learned model needs the neural engine, which is an extra
because its runtime is large:

```bash
pip install "lingologos[engine]"
```

Ask for a dataset grammar without it and the session says so and names this
command, instead of raising a bare import error.

Another extra: `pip install "lingologos[publish]"` for publishing assets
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

## Serve a web service

`lllayer --daemon` binds a socket instead of reading the terminal and stays up,
answering every connected client with the same router, the same gateway and the
same honest refusals the REPL uses. The protocol is line-delimited JSON and
client-first: the client opens the session with a handshake naming the protocol
version, the daemon answers with a hello describing what the session serves, and
every later line is one request (`route`, `ask`, `reply`, `ping`, `bye`,
`shutdown`) answered by one response line.

```bash
# loopback only, the safe default: nothing on the network can reach it
lllayer --daemon --topology-config datasets/genesis/topology.json
```

`--listen HOST:PORT` moves the daemon (port 0 picks an ephemeral port),
`--allow route,ask,reply` narrows what it exposes, and `--token` sets the shared
secret: a token is mandatory whenever the daemon listens on a non-loopback
address, and the check happens before the bind.

## Commands

- `lllayer` - interactive session REPL, and with `--daemon` a resident listener
- `lingologos-orchestrator` - batch orchestration

## License

CC0-1.0. See the `LICENSE` file.