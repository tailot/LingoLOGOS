"""
Grammar induction script, extraction of the discrete grammar and generation of the
artifacts. Compliant with sections 4, 5, 6, 8 and 9 of the technical specification.

Usage:
    python src/neuro_symbolic/synthesize.py                     # reproducible run (seed 42)
    python src/neuro_symbolic/synthesize.py --init random       # no prior on the rules
    python src/neuro_symbolic/synthesize.py --epochs 40 --tau 0.5
    python src/neuro_symbolic/synthesize.py --list-only         # report only, no file written

Acceptance gates (in strict agreement with the documentation):
    G1 exported grammar loads and is a valid PCFG (mass 1 per non-terminal)
    G2 corpus coverage 100% (discrete CYK)
    G3 negative control: rejection of the strings outside Dyck-k
    G4 SMT check of the inclusion L(G) subset Dyck-2 -> UNSAT verdict
With `--lenient` the script does not exit with code != 0 when a gate fails.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

# Ensures the repository root and the src folder are on sys.path
# (src/ layout: the package is importable both from the repo root and from src/)
repo_root_path = Path(__file__).resolve().parents[2]
for path_entry in (str(repo_root_path), str(repo_root_path / "src")):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

import torch  # noqa: E402

from neuro_symbolic.config import (  # noqa: E402
    DEFAULT_ENTROPY_PENALTY,
    DEFAULT_LEARNING_RATE,
    DEFAULT_TEMPERATURE_TAU,
    DEFAULT_WEIGHT_DECAY,
    NEGATIVE_CONTROL_GATE_THRESHOLD,
    VOCAB,
)
from neuro_symbolic.grammar import PCFGrammar  # noqa: E402
from neuro_symbolic.parser import DifferentiableCYKParser  # noqa: E402
from neuro_symbolic.reference import (  # noqa: E402
    GOLD_NON_TERMINALS,
    apply_gold_prior,
    generate_negative_controls,
    gold_rule_f1,
)
from neuro_symbolic.trainer import DyckDataset, GrammarTrainer  # noqa: E402
from neuro_symbolic.verification import GrammarVerifier, SoundnessReport  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Neuro-symbolic grammar induction on Dyck-2")
    parser.add_argument("--seed", type=int, default=42, help="seed for initialization and dataset")
    parser.add_argument(
        "--init",
        choices=["prior", "random"],
        default="prior",
        help="'prior' initializes the gold Dyck-2 CNF, 'random' starts from random weights",
    )
    parser.add_argument("--num-nt", type=int, default=5, help="number of non-terminals K")
    parser.add_argument("--num-samples", type=int, default=100, help="unique Dyck-2 sentences to generate")
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=12)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--tau",
        type=float,
        default=DEFAULT_TEMPERATURE_TAU,
        help="final temperature (also used for the grammar extraction)",
    )
    parser.add_argument(
        "--tau-start",
        type=float,
        default=1.0,
        help="initial temperature: linear annealing tau-start -> tau during training",
    )
    parser.add_argument("--entropy-penalty", type=float, default=DEFAULT_ENTROPY_PENALTY)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--prune", type=float, default=0.01, help="tau threshold for rule pruning")
    parser.add_argument("--search-bound", type=int, default=6, help="counterexample search bound")
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="output folder (relative to the repo root, not to the CWD)",
    )
    parser.add_argument("--lenient", action="store_true", help="do not exit with code != 0 when a gate fails")
    parser.add_argument("--list-only", action="store_true", help="do not write artifacts")
    return parser


class GateResults(NamedTuple):
    """Raw outcomes of the acceptance gates, kept for the machine readable summary."""

    lark_ok: bool
    lark_err: Optional[str]
    pcfg_ok: bool
    masses: Dict[str, float]
    coverage: float
    failed: List[str]
    negatives: List[str]
    rejection: float
    accepted_wrong: List[str]
    precision: float
    recall: float
    f1: float
    f1_details: Any
    report: SoundnessReport


def _resolve_artifacts_dir(args: argparse.Namespace) -> Path:
    """Absolute output folder, created unless the run is report only."""
    artifacts_dir = Path(args.artifacts_dir)
    if not artifacts_dir.is_absolute():
        artifacts_dir = repo_root_path / artifacts_dir
    if not args.list_only:
        os.makedirs(artifacts_dir, exist_ok=True)
    return artifacts_dir


def _non_terminal_labels(args: argparse.Namespace) -> List[str]:
    """Non-terminal names are only labels: they carry no semantic meaning.

    With the 'prior' initialization we use the gold names, with 'random' neutral names.
    """
    if args.init == "prior" and args.num_nt == len(GOLD_NON_TERMINALS):
        return list(GOLD_NON_TERMINALS)
    return ["S"] + [f"NT_{i}" for i in range(1, args.num_nt)]


def _initialize_parser(args: argparse.Namespace, nt_labels: List[str]) -> DifferentiableCYKParser:
    """Build the parser and apply the requested initialization."""
    print(f"Initializing DifferentiableCYKParser (K={args.num_nt}, |V|={len(VOCAB)})...")
    parser = DifferentiableCYKParser(
        num_non_terminals=args.num_nt,
        vocab_size=len(VOCAB),
        temperature=args.tau,
    )
    with torch.no_grad():
        if args.init == "prior" and args.num_nt == len(GOLD_NON_TERMINALS):
            print("Initialization: structured prior on the gold Dyck-2 CNF")
            apply_gold_prior(parser, nt_labels)
        else:
            print("Initialization: random weights (N(0, 0.5))")
            parser.rule_logits.data.normal_(0.0, 0.5)
            parser.term_logits.data.normal_(0.0, 0.5)
            parser.family_logits.data.zero_()
    return parser


def _prepare_dataset(
    args: argparse.Namespace, seed: int
) -> Tuple[DyckDataset, DyckDataset, DyckDataset]:
    """Generate the synthetic Dyck-2 corpus and split it into train and test."""
    print("Generating the synthetic Dyck-2 dataset...")
    dataset = DyckDataset.generate_dyck2(
        num_samples=args.num_samples,
        max_depth=args.max_depth,
        max_length=args.max_length,
        seed=seed,
    )
    train_set, test_set = dataset.split(test_fraction=args.test_fraction, seed=seed)
    print(
        f"Dataset: {len(dataset)} unique sentences -> train {len(train_set)} / test {len(test_set)}"
    )
    return dataset, train_set, test_set


def _train_model(
    args: argparse.Namespace,
    parser: DifferentiableCYKParser,
    train_set: DyckDataset,
    test_set: DyckDataset,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Train with linear temperature annealing; returns the final train/test metrics."""
    trainer = GrammarTrainer(
        parser=parser,
        learning_rate=args.lr,
        temperature_tau=args.tau_start,
        entropy_penalty=args.entropy_penalty,
        weight_decay=args.weight_decay,
    )

    print("Training in progress (temperature annealing)...")
    for epoch in range(args.epochs):
        # Linear annealing of tau: the soft temperature at the beginning keeps the gradient
        # on competing productions alive, then it tightens towards a 0/1 distribution
        # consistent with the discrete reading (pruning) that follows.
        progress = epoch / max(args.epochs - 1, 1)
        tau_now = args.tau_start + (args.tau - args.tau_start) * progress
        trainer.temperature_tau = tau_now
        parser.temperature = tau_now

        stats = trainer.train_epoch(train_set, batch_size=args.batch_size)
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            holdout = trainer.evaluate(test_set)
            print(
                f"Epoch {epoch+1:02d} | tau {tau_now:.3f} | loss {stats['avg_loss']:.4f} | "
                f"entropy {stats['avg_entropy']:.4f} | grad {stats['grad_norm']:.2f} | "
                f"TEST nll/symbol {holdout['mean_nll_per_symbol']:.4f} | "
                f"PPL/symbol {holdout['ppl_per_symbol']:.4f} | "
                f"sparsity {holdout['rule_sparsity']:.4f} | "
                f"mass error {holdout['max_lhs_mass_error']:.2e}"
            )

    metrics_train = trainer.evaluate(train_set)
    metrics_test = trainer.evaluate(test_set)
    print("Model metrics train:", metrics_train)
    print("Model metrics test :", metrics_test)
    return metrics_train, metrics_test


def _extract_grammar(
    args: argparse.Namespace,
    parser: DifferentiableCYKParser,
    nt_labels: List[str],
) -> PCFGrammar:
    """1. Extraction of the discrete grammar (pruning + renormalization per LHS)."""
    grammar = PCFGrammar.from_model(
        parser,
        nt_labels=nt_labels,
        vocab_labels=VOCAB,
        start_symbol="S",
        prune_threshold=args.prune,
        temperature=args.tau,
        renormalize=True,
    )
    print(
        f"Extracted grammar: {len(grammar.rules)} rules "
        f"(non-terminals used: {len(grammar.non_terminals)})"
    )
    return grammar


def _run_verification_gates(
    args: argparse.Namespace,
    grammar: PCFGrammar,
    corpus_strings: List[str],
    seed: int,
) -> GateResults:
    """2. Formal verification and quality metrics of the induced language.

    Prints every gate line exactly as the acceptance protocol requires and returns
    the raw outcomes for the machine readable summary.
    """
    verifier = GrammarVerifier(grammar)

    lark_ok, lark_err = verifier.verify_lark_compilation()
    print(f"G1a Lark compilation: {'PASS' if lark_ok else f'FAIL ({lark_err})'}")

    pcfg_ok, masses = verifier.verify_pcfg_distribution()
    print(f"G1b valid PCFG (mass per LHS): {'PASS' if pcfg_ok else 'FAIL'} -> {masses}")

    coverage, failed = verifier.verify_corpus_coverage(corpus_strings)
    print(
        f"G2 corpus coverage: {coverage * 100:.2f}% (target 100%)"
        + ("" if not failed else f" | failed sentences: {failed[:5]}")
    )

    negatives = generate_negative_controls(corpus_strings, max_controls=200, seed=seed)
    rejection, accepted_wrong = verifier.verify_negative_controls(negatives)
    print(
        f"G3 negative controls ({len(negatives)} strings outside Dyck-k): "
        f"rejection {rejection * 100:.2f}%"
        + ("" if not accepted_wrong else f" | wrongly accepted: {accepted_wrong[:5]}")
    )

    precision, recall, f1, f1_details = gold_rule_f1(grammar, probability_floor=args.prune)
    print(f"G3b gold rule F1: {f1:.4f} (P {precision:.4f} / R {recall:.4f})")

    report = verifier.verify_language_soundness(search_bound=args.search_bound)
    print(f"G4 SMT check of the inclusion L(G) subset Dyck-2: {report}")
    if report.certificate:
        print(f"   certificate (delta_round, delta_square, min_round, min_square): {report.certificate}")
    if report.derivation:
        print(f"   counterexample tree: {json.dumps(report.derivation)[:400]}")

    return GateResults(
        lark_ok=lark_ok,
        lark_err=lark_err,
        pcfg_ok=pcfg_ok,
        masses=masses,
        coverage=coverage,
        failed=failed,
        negatives=negatives,
        rejection=rejection,
        accepted_wrong=accepted_wrong,
        precision=precision,
        recall=recall,
        f1=f1,
        f1_details=f1_details,
        report=report,
    )


def _build_summary(
    args: argparse.Namespace,
    seed: int,
    dataset: DyckDataset,
    train_set: DyckDataset,
    test_set: DyckDataset,
    nt_labels: List[str],
    metrics_train: Dict[str, float],
    metrics_test: Dict[str, float],
    grammar: PCFGrammar,
    gates: GateResults,
) -> Dict[str, Any]:
    """The machine readable report: configuration, metrics, grammar, language, soundness, gates."""
    return {
        "config": {
            "seed": seed,
            "init": args.init,
            "num_nt": args.num_nt,
            "vocab": VOCAB,
            "nt_labels": nt_labels,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "tau": args.tau,
            "tau_start": args.tau_start,
            "entropy_penalty": args.entropy_penalty,
            "weight_decay": args.weight_decay,
            "prune_threshold": args.prune,
            "search_bound": args.search_bound,
            "num_samples": len(dataset),
            "train_size": len(train_set),
            "test_size": len(test_set),
            "max_depth": args.max_depth,
            "max_length": args.max_length,
        },
        "metrics_train": metrics_train,
        "metrics_test": metrics_test,
        "grammar": {
            "num_rules": len(grammar.rules),
            "num_binary_rules": sum(1 for r in grammar.rules if len(r.rhs) == 2),
            "num_terminal_rules": sum(1 for r in grammar.rules if len(r.rhs) == 1),
            "non_terminals": grammar.non_terminals,
            "valid_pcfg": gates.pcfg_ok,
            "lhs_masses": gates.masses,
            "lark_compiles": gates.lark_ok,
        },
        "language": {
            "corpus_coverage": gates.coverage,
            "corpus_failures": gates.failed,
            "negative_controls": len(gates.negatives),
            "negative_rejection_rate": gates.rejection,
            "negatives_wrongly_accepted": gates.accepted_wrong,
            "gold_rule_precision": gates.precision,
            "gold_rule_recall": gates.recall,
            "gold_rule_f1": gates.f1,
            "gold_rule_details": gates.f1_details,
        },
        "soundness": {
            "status": gates.report.status,
            "sound": gates.report.sound,
            "certificate": {k: list(v) for k, v in gates.report.certificate.items()},
            "counterexample": gates.report.counterexample,
            "derivation": gates.report.derivation,
            "search_bound": gates.report.search_bound,
            "notes": gates.report.notes,
        },
        "gates": {
            "G1_grammar_valid": bool(gates.lark_ok and gates.pcfg_ok),
            "G2_corpus_coverage_100": bool(gates.coverage >= 1.0),
            "G3_negative_controls_rejected": bool(
                gates.rejection >= NEGATIVE_CONTROL_GATE_THRESHOLD
            ),
            "G4_z3_unsat_certificate": bool(gates.report.sound and gates.report.status == "UNSAT"),
        },
    }


def _export_artifacts(
    artifacts_dir: Path,
    parser: DifferentiableCYKParser,
    grammar: PCFGrammar,
    summary: Dict[str, Any],
) -> None:
    """3. Export of the artifacts: weights, grammar in its three formats, metrics report."""
    weights_path = artifacts_dir / "grammar_weights.pt"
    torch.save(
        {
            "model_state_dict": parser.state_dict(),
            "rule_logits": parser.rule_logits.detach().cpu(),
            "term_logits": parser.term_logits.detach().cpu(),
            "family_logits": parser.family_logits.detach().cpu(),
            "metadata": summary["config"],
        },
        weights_path,
    )
    print(f"Weights saved in {weights_path}")

    json_path = artifacts_dir / "grammar.json"
    yaml_path = artifacts_dir / "grammar.yaml"
    gf_path = artifacts_dir / "DynamicGrammarIta.gf"
    metrics_path = artifacts_dir / "metrics.json"

    grammar.to_json(str(json_path))
    grammar.to_yaml(str(yaml_path))
    grammar.to_gf("DynamicGrammarIta", str(gf_path))
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Grammar exported to {json_path}, {yaml_path}, {gf_path}")
    print(f"Metrics + verification report in {metrics_path}")


def _announce_verdict(summary: Dict[str, Any], args: argparse.Namespace) -> int:
    """Print the gate table and the final verdict; returns the process exit code."""
    gates = summary["gates"]
    all_ok = all(gates.values())
    print("Final gates:", json.dumps(gates, indent=2))
    print("FINAL VERDICT:", "PASS" if all_ok else "FAIL")
    if not all_ok and not args.lenient:
        return 1
    return 0


def main(argv: List[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)

    artifacts_dir = _resolve_artifacts_dir(args)
    nt_labels = _non_terminal_labels(args)
    parser = _initialize_parser(args, nt_labels)
    dataset, train_set, test_set = _prepare_dataset(args, seed)
    metrics_train, metrics_test = _train_model(args, parser, train_set, test_set)
    grammar = _extract_grammar(args, parser, nt_labels)
    gates = _run_verification_gates(args, grammar, dataset.as_strings(), seed)
    summary = _build_summary(
        args,
        seed,
        dataset,
        train_set,
        test_set,
        nt_labels,
        metrics_train,
        metrics_test,
        grammar,
        gates,
    )

    if args.list_only:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("Mode --list-only: no artifact written.")
    else:
        _export_artifacts(artifacts_dir, parser, grammar, summary)

    return _announce_verdict(summary, args)


if __name__ == "__main__":
    raise SystemExit(main())