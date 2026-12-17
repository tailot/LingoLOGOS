"""
Neuro-symbolic grammar induction and synthesis engine.

The public names below are resolved on first access instead of being imported
eagerly. The reason is the neural engine: torch is an optional extra, and a
program that only reads a grammar, tokenizes a sentence or runs the formal
verifier has no business downloading a 500 MB runtime. Keeping this module lazy
means ``import neuro_symbolic`` costs nothing, and the torch-dependent
submodules are pulled in only by the code that actually decodes with them.
"""

# Every public name and the submodule that owns it. Reading a name imports that
# one submodule and nothing else, so the extra-free paths stay extra-free.
_OWNER: dict[str, str] = {
    "DifferentiableCYKParser": ".parser",
    "PCFGrammar": ".grammar",
    "ProductionRule": ".grammar",
    "Symbol": ".grammar",
    "GrammarTrainer": ".trainer",
    "DyckDataset": ".trainer",
    "GrammarVerifier": ".verification",
    "SoundnessReport": ".verification",
    "counter_signature": ".verification",
    "is_well_bracketed": ".verification",
    "GOLD_NON_TERMINALS": ".reference",
    "GOLD_RULE_TRIPLES": ".reference",
    "gold_dyck2_grammar": ".reference",
    "generate_negative_controls": ".reference",
    "gold_rule_f1": ".reference",
    "Tokenizer": ".tokenizer",
    "TokenizerError": ".tokenizer",
    "SPECIAL_TOKENS": ".tokenizer",
    "ALGEBRA_BRACKETS": ".tokenizer",
    "AlgebraMask": ".masking",
    "AlgebraMaskError": ".masking",
    "AlgebraState": ".masking",
    "TokenStreamMask": ".masking",
    "algebra_word": ".masking",
    "parse_algebra": ".masking",
    "stream_of_tree": ".masking",
    "tokenize_algebra": ".masking",
    "INIT_STDDEV": ".model",
    "ModelConfig": ".model",
    "ModelError": ".model",
    "EncoderDecoderModel": ".model",
    "additive_padding_mask": ".model",
    "apply_initialization": ".model",
    "causal_mask": ".model",
    "initialization_report": ".model",
    "load_model": ".model",
    "load_model_metadata": ".model",
    "load_model_safetensors": ".model",
    "read_model_safetensors_header": ".model",
    "save_model": ".model",
    "save_model_safetensors": ".model",
    "AlgebraExample": ".training",
    "AllowedSetTable": ".training",
    "Batch": ".training",
    "GeneratedSequence": ".training",
    "TrainingError": ".training",
    "aggregate": ".training",
    "batch_of": ".training",
    "build_optimizer": ".training",
    "cosine_schedule": ".training",
    "encode_examples": ".training",
    "label_allowed_sets": ".training",
    "learning_rates": ".training",
    "make_batch": ".training",
    "masked_logits": ".training",
    "protocol_of": ".training",
    "score_batch": ".training",
    "training_step": ".training",
}

__all__ = [
    "DifferentiableCYKParser",
    "PCFGrammar",
    "ProductionRule",
    "Symbol",
    "GrammarTrainer",
    "DyckDataset",
    "GrammarVerifier",
    "SoundnessReport",
    "counter_signature",
    "is_well_bracketed",
    "GOLD_NON_TERMINALS",
    "GOLD_RULE_TRIPLES",
    "gold_dyck2_grammar",
    "generate_negative_controls",
    "gold_rule_f1",
    "Tokenizer",
    "TokenizerError",
    "SPECIAL_TOKENS",
    "ALGEBRA_BRACKETS",
    "AlgebraMask",
    "AlgebraMaskError",
    "AlgebraState",
    "TokenStreamMask",
    "algebra_word",
    "parse_algebra",
    "stream_of_tree",
    "tokenize_algebra",
    "INIT_STDDEV",
    "ModelConfig",
    "ModelError",
    "EncoderDecoderModel",
    "additive_padding_mask",
    "apply_initialization",
    "causal_mask",
    "initialization_report",
    "load_model",
    "load_model_metadata",
    "load_model_safetensors",
    "read_model_safetensors_header",
    "save_model",
    "save_model_safetensors",
    "AlgebraExample",
    "AllowedSetTable",
    "Batch",
    "GeneratedSequence",
    "TrainingError",
    "aggregate",
    "batch_of",
    "build_optimizer",
    "cosine_schedule",
    "encode_examples",
    "label_allowed_sets",
    "learning_rates",
    "make_batch",
    "masked_logits",
    "protocol_of",
    "score_batch",
    "training_step",
]


def __getattr__(name: str):
    """Resolve ``name`` by importing the submodule that owns it (PEP 562)."""
    owner = _OWNER.get(name)
    if owner is None:
        raise AttributeError(
            "module " + __name__ + " has no attribute " + repr(name)
        )
    import importlib

    value = getattr(importlib.import_module(owner, __name__), name)
    globals()[name] = value  # cache it, so the lookup runs once
    return value


def __dir__() -> list[str]:
    return list(__all__)