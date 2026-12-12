# Mandatory Instructions for AI Agents (AGENTS.md)

This file defines mandatory directives and operational constraints for any AI agent or automated assistant operating in this repository.

---

## 1. Mandatory Documentation Maintenance Rule

Upon **any structural, architectural, algorithmic, or interface change**, the AI agent **MUST**:
1. Promptly update `doc/TECHNICAL_DOCUMENTATION.md` to reflect the changes.
2. Update `README.md` if the change affects system architecture, hyperparameter matrix, metrics, testing procedures, or CLI commands.
3. Document any modified mathematical formulations, equations, or formal invariants.
4. Do **not** document a published asset inside the repository. A dataset, model or artifact published on an external host is documented where it lives: the README of the folder that is published, which is what becomes the dataset card. The repository carries only the link in the table of published resources at the top of `README.md`, and `doc/TECHNICAL_DOCUMENTATION.md` describes the code of this repository without restating the content of an asset.

> **Golden Rule**: No Pull Request or Commit modifying source files under `src/` or artifacts under `artifacts/` may be finalized without corresponding updates to the technical documentation in `doc/`.

> **Asset Rule**: publishing an asset never adds a section to `doc/TECHNICAL_DOCUMENTATION.md`. It adds one row to the table of published resources in `README.md`, and the publisher tool of that folder rewrites the folder README into the card that describes the asset on the hub.

---

## 2. Mandatory Language Policy (English Only)

**English is the only allowed language for every piece of prose in this repository.** This applies to:
- Code comments, inline notes, and block comments.
- Module, class, and function docstrings.
- Console/log output, progress messages, `argparse` help text, gate labels, and the final verdict line.
- Exception messages and assertion messages (including inside test files).
- Test names, test docstrings, and helper prose in `tests/`.
- All documentation: `README.md`, `doc/`, `AGENTS.md`, and comments inside `artifacts/`.
- Commit messages and pull-request descriptions.

Additional constraints:
1. **ASCII only inside Python sources**: never introduce accented characters, smart quotes, or typographic dashes in `.py` files. Rephrase instead of using apostrophes.
2. **Values are not prose**: keep technical identifiers, dictionary keys, status constants (`UNSAT`, `SAT`, `INCONCLUSIVE`, `INVALID`), CLI flags, and exported artifact filenames byte-identical when translating surrounding text.
3. **Legacy text**: when editing a file that still contains non-English prose, translate that prose in the same change.
4. **Legitimate exceptions**: formal-language data under study (bracket tokens `()`, `[]`), third-party library names, and the historical artifact filename `artifacts/DynamicGrammarIta.gf` (retained for compatibility; its contents must still be English).

---

## 3. Repository Hygiene Standards
- **Zero bytecode cache**: Never commit `*.pyc` files, `*.egg-info/`, or `__pycache__/` directories.
- All newly introduced dependencies must be recorded in `requirements.txt`, `pyproject.toml`, and documented in `README.md` and `doc/TECHNICAL_DOCUMENTATION.md`.
- Always respect and maintain `.gitignore`.

---

## 4. Mandatory Testing and Verification Protocol

Before completing any change or submission, the AI agent **MUST** run the following verification steps:

1. **Run Unit and Integration Test Suite**:
   ```bash
   pytest -v tests/
   ```
   All tests must pass (`PASSED`) with zero errors and zero failures.

2. **Verify End-to-End Synthesis and Export Pipeline**:
   If changes affect the parser, grammar representation, or trainer, rerun synthesis:
   ```bash
   python3 src/neuro_symbolic/synthesize.py
   ```
   Verify that:
   - `artifacts/grammar.json` is valid and parsable.
   - `artifacts/grammar.yaml` matches schema.
   - `artifacts/DynamicGrammarIta.gf` is properly generated.
   - Corpus coverage rate is strictly 100%.
   - Formal Z3 SMT verification results in **UNSAT** (100% Soundness).

---

## 5. Mandatory Workbench Isolation Rule (the UI Never Depends on the Project)

The desktop workbench under `src/gui/` is a closed package. The AI agent **MUST NOT** introduce any dependency from the interface toward the rest of this repository:

1. **No imports**: no module of `src/gui/` may import any module of the project outside that package (the engine, the trainer, the orchestrator, the ASIC scripts, the tools under `datasets/`), at module level or inside a function, may not import dynamically except lazily inside `gui` itself, and may not touch `sys.path`.
2. **No project names in code**: the identifiers of the host project (module names, make targets, script paths, project folders) may appear in code string literals only inside `src/gui/model/profile.py`, the workspace profile. Docstrings and comments may still describe the project.
3. **Files and processes are the only channels**: the workbench reaches the project through files it reads from the workspace and commands it launches as separate processes, configured by the built-in profile and by an optional `workbench.json` at the workspace root. Values are never hardcoded elsewhere, and never typed into the interface.
4. **No reverse dependency**: modules of the project outside `src/gui/` must never import `gui`, and the workbench is not distributed: `pyproject.toml` excludes the `gui` package from the built distribution, gives it no console script and no extra, and the GUI toolkit is installed by hand (`pip install PyQt6 PyYAML`) only when the workbench is to be run from a checkout.
5. **Nothing remote**: no web toolkit, no embedded browser, no CDN, no remote font, icon or asset, no network call inside the interface. The style sheet, the fonts and the icons are local.

`tests/test_workbench_isolation.py` and `tests/test_workbench_offline_guard.py` enforce all of it from the syntax trees; section 8 of `doc/TECHNICAL_DOCUMENTATION.md` states the same rule as part of the design.

---

## 6. Mandatory Data Provenance and Licensing Rule (no encumbered mining)

When mining, extracting, scraping, or augmenting data of any kind (lexicons, synonym groups, corpora, batteries, examples, embeddings, translations), the AI agent **MUST NOT** use third-party libraries, datasets, corpora, or online resources whose license or terms impose any of the following:

1. **Attribution or notice retention**: any requirement to keep a copyright notice, credit line, or attribution statement in the data, its derivatives, or the documentation of the project.
2. **Share-alike or copyleft**: any requirement to release derivatives, augmentations, or mined data under the same or a compatible license.
3. **Non-commercial or field-of-use restrictions**: any clause limiting commercial use, research-only use, or other fields of use.
4. **Registration, acceptance of terms, or per-request permission**: any source that requires signing up, accepting click-through terms, or asking for permission before use.

Permitted sources of new data are only:

* data already inside this repository, written by the project (lexicons, batteries, corpora, artifacts);
* data generated inside this repository by the project's own code (template generation, morphological generation, property-based random texts);
* sources that are unambiguously in the public domain or explicitly released without conditions, verified before use and recorded in the README of the folder that consumes them.

Consequences:

* No new dependency may be introduced for mining purposes unless its license is compatible with this rule and is recorded in `requirements.txt`, `pyproject.toml`, `README.md`, and `doc/TECHNICAL_DOCUMENTATION.md` (section 3).
* A mined or augmented dataset must carry, in the README of its folder, a one-line statement of the provenance of every entry: hand-written, generated by which tool, or public-domain source.
* If a future task genuinely needs an encumbered source, it is out of scope until the user decides otherwise in writing; the agent must not assume it.

---

## 7. Mandatory Rule for Standalone Datasets and Topologies

Before creating any new standalone dataset, gateway bundle or topology in this repository, and in particular anything that must work with the `lllayer` REPL and its `/ask` command like `datasets/genesis` does, the AI agent **MUST** first read section 10 of `doc/TECHNICAL_DOCUMENTATION.md` ("Creating a Standalone Dataset with a Gateway (the Genesis Pattern)") in full and follow its specifications: the two artifacts, the capability contract, the discovery walk, the required package layout with the exact signatures, the verdict shape and the verification checklist of section 10.8.

In particular:

1. **Capability, never names**: the topology must declare its `instances[].executable` and the gateway package must expose the whole `GATEWAY_CAPABILITY` contract (`pipeline.run`, `agents.run_step`, `bridge.ask`, `bridge.verdict_of`, `bridge.ADAPTERS`), so discovery finds it by capability. No dataset, package or domain name may be hardcoded in `src/` for the new bundle, not even in a registry or a config file.
2. **One direction of dependency**: the project may import from a dataset, lazily, at call time; `src/` never writes to `datasets/`, and a dataset never imports the orchestrator.
3. **The fallback is honest**: when an in-process way cannot serve, the bundled subprocess ask runs unchanged and the fallback is declared, never hidden.
4. **Verification**: the checklist of section 10.8 of `doc/TECHNICAL_DOCUMENTATION.md` must pass before the commit, including the full test suite of section 4 above.
