# Changelog

All user-visible changes of this project are documented in this file.

## 0.2.0 — 2026-12-12

The interactive session (`lllayer`) grew five features, one per area: asking
without a topology, session state, shareable answers, a session record, and
refusals that teach their way back. No breaking change: every previous
behaviour, including the scripted and orchestrated launches, is byte for byte
what it was.

### Features

- **Ask without a topology.** A session started without a topology
  configuration now serves `/ask` through a built-in default gateway: it
  evaluates arithmetic exactly (rational arithmetic, never floats) and
  SMT-LIB questions, and refuses everything else honestly. A declared
  topology with its own gateway always takes over.
- **Language prefix on `/ask`.** `/ask en: what is the square root of 625`
  names the language the question travels in. Without the prefix the question
  keeps the gateway default, so an unprefixed ask behaves exactly as before.
- **`/status`.** Reports what the session loaded: the topology, which gateway
  serves `/ask`, the answer format and how many sentences were routed.
- **Copyable answer receipts.** Every `/ask` answer ends with a fixed receipt
  block — question, language, answer, state, engine, assurance, seconds,
  gateway — between two dashed rules, built once and appended verbatim, so an
  answer can be copied and shared as it is.
- **Session record: `/history`, `/again`, `/export PATH`.** `/history` lists
  what the session routed and asked, in order, each with its one-line result;
  `/again` repeats the last entry by rebuilding its input line and running the
  exact same code as typing it again; `/export PATH` writes the record out as
  JSON Lines, one object per line. The record lives in the session only and is
  never persisted on its own: keeping a session log is the user's to decide.
- **Refusals that teach.** A mistyped command comes back with the internal
  command it most likely meant (`/stat` suggests `/status`); `/help` shows a
  block of generic examples under the command list; and Tab completes the
  commands on terminals whose Python carries readline, degrading silently
  where it does not.

### Fixes

None in this release.

### Breaking changes

None in this release.