# Technical Documentation: Neuro-Symbolic Grammar Induction and Rule Synthesis Engine

This document provides complete engineering and theoretical guidelines for maintaining, extending, configuring, and formally verifying the differentiable grammar induction and neuro-symbolic synthesis engine.

---

## 1. Internal Architecture and Module Breakdown

The codebase implements a hybrid neural-symbolic architecture structured as follows:

```
src/neuro_symbolic/
├── __init__.py          # Public interface and module exports
├── config.py            # Shared defaults: vocabulary, hyperparameters, gate thresholds, sampling constants
├── parser.py            # DifferentiableCYKParser: Inside CYK (log semiring), family gate, Viterbi AST
├── grammar.py           # PCFGrammar, ProductionRule, Symbol, pruning + renormalization, derive(), exporters
├── trainer.py           # DyckDataset (train/test split), GrammarTrainer (NLL + mixture entropy, annealing)
├── reference.py         # Gold Dyck-2 CNF, gold prior initialization, negative controls, gold rule F1
├── tokenizer.py         # Byte-pair vocabulary learned from scratch: atomic algebra alphabet, lossless round trip
├── masking.py           # Symbolic decoding mask: prefix automaton of the legal algebra, then token-level logits mask
├── verification.py      # GrammarVerifier: Lark, PCFG invariant, CYK coverage, negative controls, Z3 inclusion
└── synthesize.py        # End-to-end synthesis, acceptance gates (G1-G4) and artifact export pipeline
```

The modules whose names are imported elsewhere - `parser.py`, `training.py`, `model.py` and
`reference.py` - declare an explicit `__all__` listing exactly the public surface, so the package
interface, the linters and the star imports agree on the contract.

`config.py` is the single source of truth for the shared defaults of the package: the vocabulary,
the learning rate, the temperature and entropy schedules, the weight decay, the negative control
gate threshold, the leaf sampling probability and the maximum leaf length. `trainer.py` and
`synthesize.py` both import them, so the trainer defaults and the command line defaults of the
synthesis pipeline are one set of numbers.

### 1.1 `parser.py` - DifferentiableCYKParser
- **Parameter Representations**:
  - `rule_logits` ($\mathbb{R}^{K \times K \times K}$): unnormalized log-odds for binary non-terminal productions $A \to B \ C$.
  - `term_logits` ($\mathbb{R}^{K \times |V_T|}$): unnormalized log-odds for terminal emissions $A \to a$.
  - `family_logits` ($\mathbb{R}^{K}$): logit $\phi_A$ of the **Bernoulli family gate** $\pi_A = \sigma(\phi_A)$ that splits the probability budget of $A$ between the binary and the terminal production family.
- **Joint Normalization (Distribution Invariant)**:
  $$P(A \to B\,C) = \pi_A \cdot \mathrm{softmax}_{\theta}(r_A)_{B,C}, \qquad P(A \to a) = (1 - \pi_A) \cdot \mathrm{softmax}_{\theta}(t_A)_a$$
  so that, for every $A \in V_N$,
  $$\sum_{B,C} P(A \to B\,C) + \sum_{a} P(A \to a) = 1 .$$
  `get_log_rules()` adds $\log \pi_A$ and `get_log_terms()` adds $\log(1-\pi_A)$; because the softmax blocks are normalized separately, the identity holds analytically for any temperature $\tau$ (verified numerically by `production_mass_per_lhs()`, error $\sim 10^{-7}$).
  > Historical defect: before this revision the two families were normalized independently, so each left-hand side carried mass $2$ and marginal string probabilities were systematically inflated (each derivation picked up a spurious factor $2^{\#\text{nodes}}$). `tests/test_parser.py` locks the invariant against regression.
- **Logarithmic Soft Semiring**:
  Probability multiplications are mapped to log-space additions, and summation over alternative derivation paths is computed via the numerically stable, differentiable `LogSumExp` operator. The chart is indexed by span length (`chart[b, L-1, i, A]` = inside score of $x_i \dots x_{i+L-1}$ under $A$). The recursive step runs on two schedules that produce the same numbers. Under `torch.no_grad` spans are batched by (length, split offset), so the pair table, the rule addition and the `LogSumExp` run once per offset with the non-terminal axes flattened; under autograd spans accumulate one at a time, which keeps the computation graph node for node and leaves parameter gradients bit-for-bit unchanged, with cached chart span views reused across lengths. `tests/test_parser.py` locks the scores and charts against both schedules.
- **Deterministic Viterbi CYK Parsing**:
  Instead of `logsumexp`, `parse_viterbi` tracks `argmax` choices across split points $k$ and non-terminal pairs $(B, C)$ to extract the optimal Abstract Syntax Tree (AST) in polynomial time $O(N^3 \cdot K^3)$. Used as constructive evidence (derivation trees) by the verifier and by the counterexample search.
- **Entropy of the Production Mixture**:
  `production_entropy_per_lhs()` returns $H(A) = H_b(\pi_A) + \pi_A H(P(A \to \cdot\,\cdot)) + (1-\pi_A) H(P(A \to \cdot))$, the regularizer actually used by the trainer (`rule_entropy()`).

### 1.2 `grammar.py` - Symbolic Abstraction and Serialization
- **Core Data Structures**:
  - `Symbol`: Models terminal and non-terminal symbols.
  - `ProductionRule`: Models context-free productions $A \to \alpha$ with probability $P \in [0, 1]$ plus `raw_probability`, the pre-pruning mass kept for audit (`probability_pre_pruning` in the JSON/YAML export).
  - `PCFGrammar`: Encapsulates the formal grammar tuple $G = (V_N, V_T, R, S, P)$.
- **Deterministic Rule Pruning and Renormalization**:
  `PCFGrammar.from_model(parser_model, nt_labels, vocab_labels, start_symbol="S", prune_threshold=0.01, temperature=1.0, renormalize=True)` drops every production with raw mass $P(r) < \tau_{\text{prune}}$. Pruning destroys the distribution invariant, so the remaining productions are **renormalized per left-hand side** ($\sum_\alpha P(A \to \alpha) = 1$ again) unless `renormalize=False` is requested for diagnostics. Skipping this step was the second distributional defect of the previous implementation (post-pruning masses measured up to $1.998$).
- **Grammar Sanity and Derivability**:
  - `production_mass_per_lhs()` / `is_valid_pcfg(tolerance=1e-6)`: numerical check of the invariant on the extracted grammar.
  - `productions_by_lhs()`: discrete production index used by the verifier.
  - `derive(sequence)`: **discrete CYK** membership decision that returns the derivation tree (nodes as `{"type": ..., "rule"/"token": ..., "children": [...]}`) or `None`. It is the engine behind corpus coverage, negative-control rejection and witness search — a yes-answer is a constructive proof, not a probabilistic estimate.
- **Export Formats**:
  - `to_json(...)`: Structured JSON grammar serialization.
  - `to_yaml(...)`: Clean YAML configuration format.
  - `to_gf(...)`: Abstract and concrete grammar definitions for **Grammatical Framework** (`.gf`).
  - `to_lark(...)`: EBNF specification for Lark parser validation.

### 1.3 `trainer.py` - Training and Optimization
- **Dyck-2 Generator and Phrase-Level Split**:
  `DyckDataset` generates balanced sentences over parentheses `()` and brackets `[]` with bounded recursion depth and de-duplicated samples. The generator draws from its own `random.Random(seed)` instance instead of reseeding the module level generator, so the corpus of a run is fixed by its own seed and cannot be perturbed by whatever else consumed or seeded global randomness. `split(test_fraction=0.25, seed=42)` returns **disjoint sentence sets** (no shared string between train and test), so hold-out metrics are not contaminated by memorization.
- **Regularized Objective** (mixture entropy, consistent with the joint gate of §1.1):
  $$\mathcal{L}(\theta) = -\frac{1}{|D|} \sum_{X \in D} \log P(S \stackrel{*}{\Rightarrow} X \mid \theta) + \lambda_1 \sum_{A \in V_N} H(A) + \lambda_2 \|\theta\|_2^2$$
  $$H(A) = H_b(\pi_A) + \pi_A\, H\!\left(P(A \to \cdot\,\cdot)\right) + (1-\pi_A)\, H\!\left(P(A \to \cdot)\right)$$
  The penalty pushes the parameters toward low-entropy, near-deterministic productions; penalizing $H_b(\pi_A)$ as well prevents the model from hiding probability mass in the family gate.
- **Optimization**: AdamW with L2 weight decay, batches grouped by sentence length (homogeneous CYK charts), gradient clipping at `max_grad_norm = 1.0` (`clip_grad_norm_` after `backward()`). Linear **temperature annealing** $\tau : \tau_{\text{start}} \rightarrow \tau_{\text{end}}$ is applied per epoch by `synthesize.py`, and the final $\tau$ is the one passed to extraction, so the pruned grammar reflects the distribution that was actually optimized.
- **Validation Metrics** (returned by `evaluate()`):
  | Key | Definition |
  | :--- | :--- |
  | `mean_nll_per_symbol` | $-\frac{1}{N}\sum_X \log P(S \Rightarrow^\ast X)$, summed over the sentences the parser can derive, with $N$ = total symbols of those sentences. A sentence with no derivation contributes neither a log-probability nor symbols to the denominator, so the average stays well defined when `model_coverage` is below 1.0 instead of being diluted by a floor value. |
  | `ppl_per_symbol` | $\exp(\text{mean\_nll\_per\_symbol})$: **marginal** perplexity per symbol. It is *not* an autoregressive conditional perplexity ($P(x_i \mid x_{<i})$ is not available from a chart parser), and cross-entropy on a corpus has no upper bound — so no closed-form PPL cap may be asserted. |
  | `model_coverage` | Fraction of sentences with non-zero inside probability (a *dense* PCFG gets 1.0 on any bracket string, so this measures nothing about selectivity). |
  | `rule_sparsity` | Fraction of the $K^3 + K|V_T|$ possible productions with mass below $10^{-4}$. |
  | `max_lhs_mass_error` | $\max_A |\sum_\alpha P(A \to \alpha) - 1|$: the distribution invariant of §1.1. |
  
  The former `perplexity` / `parsing_f1` keys were removed: `parsing_f1` equalled `model_coverage` and was therefore vacuous. Selectivity is now measured by `reference.generate_negative_controls` + `GrammarVerifier.verify_negative_controls`, and structural quality by `reference.gold_rule_f1`.

### 1.4 `reference.py` - Ground Truth and Negative Controls
- `GOLD_RULE_TRIPLES` / `gold_dyck2_grammar()`: the ground-truth Dyck-2 CNF with **5 non-terminals**
  $$S \to S\,S \mid O_R C_R \mid O_S C_S,\quad C_R \to S\,C_R \mid \texttt{)},\quad C_S \to S\,C_S \mid \texttt{]},\quad O_R \to \texttt{(},\quad O_S \to \texttt{[}$$
  The previously shipped 4-non-terminal "prior" was **not** a Dyck-2 grammar: it forced one closing non-terminal to emit both `)` and `]`, so it generated `(]`. That is why the induced grammar could never be sound.
- `apply_gold_prior(parser, nt_labels)`: soft-logit initialization used by `--init prior` (logit $3.0$ on gold rules, `family_logits` $\pm 4.0$). It is a disclosed inductive bias, not a hidden oracle for the metrics: gold rule F1 is computed afterwards against the same gold set, and `--init random` is reported as an ablation (§4.4).
- `generate_negative_controls(positives, max_controls=200, seed=17)`: perturbations of corpus sentences (bracket-type swaps, insertions, deletions, reversals, random words), each filtered by `is_not_in_dyck` so only genuinely out-of-language strings enter the control set.
- `rule_set(grammar, probability_floor)` and `gold_rule_f1(induced, probability_floor=1e-6)`: precision / recall / $F_1$ of the induced rule set against the gold CNF, maximized over the **injective assignments of induced non-terminals into gold non-terminals**
  (`permutations(GOLD_NON_TERMINALS, len(induced.non_terminals))`, exhaustive: $5! = 120$ for $K = 5$;
  when $K_{\text{induced}} > K_{\text{gold}}$ it falls back to all assignments and refuses above
  $4 \times 10^{5}$ combinations). The alignment direction matters: permuting only the induced names —
  as an earlier revision did — makes the metric collapse to $0$ whenever the induced labels differ from
  the gold ones. `tests/test_reference.py::test_gold_rule_f1_alignes_renamed_non_terminals` locks it: an
  isomorphic copy of the gold CNF with renamed non-terminals must score $F_1 = 1.0$.

### 1.5 `verification.py` - Formal Testing and Model Checking
- `verify_lark_compilation()`: the exported EBNF compiles as a Lark Earley grammar. **Scope: compilability only** — it proves nothing about the generated language, and the old claim "zero syntactic hallucinations" derived from it was unfounded.
- `verify_pcfg_distribution()`: distribution invariant of the extracted grammar (mass $= 1$ per LHS within `1e-6`).
- `verify_corpus_coverage(sequences, engine="cyk")`: for each sentence, `PCFGrammar.derive` builds a derivation proof; `engine="lark"` keeps the Earley recognizer as a cross-check.
- `verify_negative_controls(sequences)`: rejection rate of the negative controls (a string is rejected iff `derive` returns `None`).
- `find_counterexample(max_length)`: exhaustive enumeration of all words up to `max_length` over $V_T$, generated-by-$G$ (with derivation tree) and ill-bracketed → the strongest possible refutation, an observable counterexample.
- `verify_language_soundness(search_bound)`: **grammar-level** soundness, two phases.
  1. *Witness search* (as above). A hit returns `STATUS_REFUTED` with the word and its tree.
  2. *Inductive certificate over a counter abstraction*. For each non-terminal $A$, ask Z3 for a signature $(\delta_r, \delta_s, m_r, m_s)_A$, where $\delta_r/\delta_s$ are the net round/square bracket deltas and $m_r/m_s$ the minimum prefix balance produced by $A$. Transfer constraints mirror the grammar:
     - $A \to a$: $\delta = e(a)$, $m = e(a)$ with $e$ the one-token effect ($e(\texttt{(})=(1,0)$, $e(\texttt{)})=(-1,0)$, $e(\texttt{[})=(0,1)$, $e(\texttt{]})=(0,-1)$);
     - $A \to B\,C$: $\delta = \delta_B + \delta_C$ and the prefix-minimum transfer $m = \min(m_B, \delta_B + m_C)$ (encoded as a conditional `If` that takes the true minimum).
     If the system is satisfiable and the start symbol satisfies $\delta = 0 \wedge m \ge 0$, no sentential form derivable from $S$ can violate the Dyck prefix invariant — by induction on derivation depth, for **arbitrary** length — hence $L(G) \subseteq \mathrm{Dyck}\text{-}2$ and the report is `STATUS_PROVED` (`UNSAT`).
  3. If no certificate exists and no bounded witness was found, the verdict is `STATUS_INCONCLUSIVE`: the certificate is *sound but incomplete* (a single signature per non-terminal under-approximates the set of contexts; some correct grammars admit none). It can never yield a false `PROVED`.
- `counter_signature(tokens)` / `is_well_bracketed(tokens)`: the counter abstraction and its invariant, shared by the certificate and the witness check.
- `check_word_balance_z3(tokens)`: diagnostic only, for a single string. The prefix invariant sits in the **thesis** and premise consistency is guarded (`INCONSISTENT_PREMISES`), because the previous encoding put the invariant among the *premises*: for `())`, `)(` and `][` the premise set was inconsistent, so `UNSAT` was returned vacuously and the check reported "sound" for malformed strings. `tests/test_verification.py` locks this regression.

### 1.6 `tokenizer.py` - Vocabulary Learned From the Corpus, Not Imported

The model track needs a subword vocabulary that is **trained on this corpus** with no
pretrained artifact anywhere.
`tokenizer.py` implements that vocabulary, format id `lingologos-bpe-1`, in plain Python: no
`from_pretrained` call exists in this repository and the file has no dependency outside the
standard library.

- **Special tokens**: `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`, `<RULE_START>`, `<RULE_END>`, the six
  entries of `SPECIAL_TOKENS`; ids are reserved first so that they never collide with learned pieces.
- **Hybrid (protected-atom) byte-pair encoding**. Pre-tokenization is the reversible split
  `_UNIT_PATTERN = \w+ | \s+ | [^\w\s]`, so `" ".join(pre_tokenize(text)) == text` holds by
  construction and no character is ever dropped or invented. A unit is **atomic** when it is a
  whitespace run, a run of digits, one of the four algebra brackets, a declared operator or leaf
  name, or any other unit observed in the corpus that the caller declared atomic. Atomic units are
  put in the vocabulary whole and are **never touched by a merge**: merges only ever combine pieces
  inside one word unit. This keeps the formal alphabet exactly one token per symbol, which is what
  the decoding mask of section 1.7 assumes.
- **Vocabulary construction**: specials, then the four brackets, then the declared atomic symbols
  and every atomic unit observed in the training texts, then the base characters (space, newline,
  carriage return, tab, digits). Merges are then greedy and deterministic: the pair with the highest
  frequency, ties broken by the pair itself in ascending order, is appended repeatedly until the
  target size is reached, no mergeable pair is left, or the best pair falls below `min_frequency`.
  `stop_reason` records which case happened.
- **Measured behaviour on the multilingual corpus** (the 13,490 texts published as the dataset
  `tailot/lingologos-life`; gate output recorded during the vocabulary training run): 72,840 training
  texts and 5,214,389 pre-tokenized units give 1,578 word types and 3,040,076 atomic units (268 atomic
  types), and the
  vocabulary **saturates at 3,921 entries with 3,578 merges** (`stop_reason: no mergeable pair
  left`). A target of 8,000 to 32,000 pieces, as usually written for text models, is not reachable
  on this corpus: the requested range is above saturation, so the honest number is the saturation
  point. Gates `T1` reversibility, `T2` zero unknown tokens (`0` over 5,786,067 produced tokens),
  `T3` every formal symbol atomic (267 of 267), `T4` algebra symbols of the held-out splits already
  in the vocabulary, `T5` bracket-word round trip (`13,490` checked, `0` broken) all pass.
- **Serialization**: `save` / `load` write and read a single UTF-8 JSON document with the format id,
  the vocabulary, the merge list and the statistics; `load` refuses a document whose format id is
  not `lingologos-bpe-1`, so a foreign vocabulary cannot be mistaken for this one.

### 1.7 `masking.py` - The Symbolic Constraint That Replaces the Penalty Term

The specification asks for a symbolic term in the loss and for masked logits
$L_{t,i} = -\infty$ when token $i$ is not admissible after prefix $t$. `masking.py` makes that
constraint *exact* rather than soft, and it is deliberately **model-free**: it contains no neural
module, so it is importable and testable before any network exists.

- **Two levels.** `AlgebraMask` is a stack automaton over the *symbol* alphabet (four brackets, the
  53 operator names, the leaf tags and leaf payloads). `TokenStreamMask` lifts it to the vocabulary
  of section 1.6, emitting the canonical protocol `<RULE_START> s1 s2 ... sn <RULE_END> <EOS>` with
  exactly one space token between two symbols.
- **Why the automaton is prefix-deterministic.** The arities live in the operator registry
  and every operator name has fixed arity, so after the symbol that follows `(` the number of
  remaining children is known and with it every closing bracket of that subtree. A leaf is `[`
  followed by a tag and payload tokens whose admissible lengths come from a *shape profile* learned
  from the corpus, so the position of `]` is decidable from the prefix alone. Consequence: the set of
  admissible next symbols is a function of the prefix, no backtracking needed, and legality can be
  decided in one left-to-right pass.
- **Admissible language.** A stream is accepted exactly when it is the canonical serialization
  `logic_map.bracket_ast(tree)` of a well-typed tree: root is always a round node, brackets are
  properly matched (Dyck-2 with `(` `)` and `[` `]`), a round node holds exactly `arity(name)`
  children, a leaf never nests, and the leaf payload length is in the observed profile. `validate_stream`
  returns the tree, so acceptance is constructive; `sample_stream` draws uniformly over the legal
  continuations with a depth budget, which yields guaranteed-legal training data.
- **Token-level mask.** `mask_logits(logits, prefix_ids)` fills the rows outside the admissible set
  with $-\infty$ and leaves the admissible scores untouched, so `softmax` is a distribution over the
  legal choices only and the entropy of the policy is measured on real alternatives. A vector that is
  narrower than the vocabulary, or a batch of logits, is a hard error rather than a silent slice.
  `<RULE_END>` is offered *only* when the automaton is complete, and after it only `<EOS>`; the
  automaton never offers a second root.
- **Measured behaviour on the same corpus** (gate output recorded during the mask specification run):
  mask alphabet 53 operators, 136 leaf tags,
  75 payload tokens, leaf length profile `{1: 135, 2: 1}`, 268 vocabulary tokens for the masked
  alphabet. `M1` held-out algebra: 1,350 of 1,350 accepted. `M2` negative controls: 16,350 mutated
  streams, 16,350 refused against an **independent** oracle that reuses `logic_map.is_well_bracketed`,
  the registry arities and the reader of `logic_map` instead of the mask itself; mutations the oracle
  judges legal are discarded instead of being counted, which is why `unknown_leaf` reports 0 kept out
  of 2,700 attempts (the held-out leaves are all inside the training alphabet). `M3` 300 sampled
  streams, 300 valid trees and 300 well bracketed. `M4` 52 distinct operator/arity pairs observed in
  the corpus agree with the registry, 0 mismatch (of 53 registered operators, one never occurs in the
  corpus). `M5` token protocol: 67,190 gold decisions on the held-out split, 67,190 accepted, closing
  marker forced at completeness 1,350 times, premature closing marker offered 0 times. The refinement
  pass adds the extra restriction "which child kind sits at which position", learned from the training
  split only (83 refined `(operator, position)` pairs); the held-out split is still fully accepted, so
  the refinement is sound and not over-fitted to the test data.
- **The constraint is portable.** `to_spec()` serializes the automaton: operator arities, the leaf forms
  with their payload token ids, the leaf tag tokens, the observed child kinds keyed `NAME <position>`,
  and the leaf length bound. `AlgebraMask.from_spec` rebuilds an identical automaton from that JSON and
  refuses a specification that is missing a key or that carries a malformed child-kind key, so
  `mask_spec.json` in a release reconstructs the same mask, token ids included, without the templates
  and without the corpus.
- **Consequence for the loss.** With the hard mask in place during both training and inference, the
  symbolic term $\lambda L_{\mathrm{Symbolic}}$ of the specification becomes redundant rather than
  wrong: the invalid region of the output space has zero probability mass by construction, so the
  cross-entropy alone already operates on legal continuations. The mask is therefore the primary
  mechanism, and a soft penalty stays optional.

### 1.8 `model.py` - The Network, Written From Scratch

`model.py` is the whole neural side of the pure-model track: one `ModelConfig`, four layer classes and
one `EncoderDecoderModel`. There is **no** `from_pretrained` call, no external weight, no tokenizer or
embedding imported from a hub; the checkpoint metadata states `"external_weights": "none"` and the
test suite asserts that an archive whose format name is not `lingologos-transformer-1` is refused.

- **Geometry** (the specification, kept): 6 encoder blocks plus 6 decoder blocks, 8 heads of
  $d_{head} = 64$, $d_{model} = 512$, $d_{ff} = 2048$, dropout 0.1, learned absolute positions capped
  at 96 in both directions (measured maxima 68 encoder and 92 decoder protocol tokens, so nothing is
  ever truncated). `ModelConfig.__post_init__` rejects a vocabulary smaller than 2, non-positive
  widths or position budgets, $d_{model}$ not divisible by the head count, fewer than one layer on a
  side, and dropout outside $[0, 1)$, raising `ModelError` rather than letting a shape error surface
  300 lines later; `from_dict` refuses unknown or missing keys, so a checkpoint cannot quietly carry a
  renamed hyperparameter.
- **Blocks.** Pre-norm (LayerNorm before attention and before the feed-forward, residual after),
  attention through `F.scaled_dot_product_attention` with the causal or padding mask passed as an
  additive float mask and dropout applied only in training mode. The decoder block carries an optional
  cross-attention sub-layer against the encoder memory.
- **Embeddings.** Encoder and decoder keep **separate** token tables (the encoder reads free text, the
  decoder emits the protocol alphabet), each scaled by $\sqrt{d_{model}}$, with `padding_idx` on the id
  of `<PAD>` and that row pinned to zero. The decoder input table is tied to the output projection,
  which saves exactly $V \cdot d_{model} = 2{,}007{,}552$ parameters. Total measured count:
  **48,253,952** trainable parameters, from `parameter_breakdown`: encoder blocks 18,914,304, decoder
  blocks 25,224,192, token tables 4,015,104, position tables 98,304, final layernorms 2,048.
- **Initialization, per the specification and measured.** `apply_initialization(model, seed)` is
  deterministic in the seed: LayerNorm gains 1 and biases 0; embeddings and position tables
  $N(0, 0.02)$; every linear matrix gets Kaiming (He) if it is the ReLU-side inner projection of a
  feed-forward block and Xavier otherwise, biases uniform in $\pm 1/\sqrt{fan_{in}}$; the projection is
  re-tied afterwards. In PyTorch 2.14 the He branch applies the ReLU gain, so the measured bound is
  $\sqrt{6/fan_{in}}$ (0.3062 at $fan_{in} = 64$) and not the smaller $\sqrt{5}$-adjusted bound; the
  tests encode the measured distinction. `initialization_report` at the shipped configuration returns
  100 matrices, standard deviation 0.044993, no non-finite parameter, matrix rows 96 to 3,921.
- **Masks are shapes, not conventions.** `causal_mask(T)` is $[1,1,T,T]$ and `additive_padding_mask`
  is $[B,1,1,S]$, both additive with $-\infty$; the tests assert those shapes and assert that the
  decoder output at position $t$ does not change when a later position changes (causality checked in
  `eval()` mode, where dropout cannot mask the effect).
- **Persistence for training.** `save_model` writes a `torch.save` archive with the state dict, the
  config dict, the initialization statistics, the mask and vocabulary reports, the hardware probe and
  the training settings; `load_model` reads it with `weights_only=True` and refuses an archive from
  another track. That archive remains the internal working format, because it also carries the optimizer
  state a resumed run needs.
- **Persistence for release: `safetensors`.** Published weights ship as `model.safetensors`, written by
  `save_model_safetensors`. It hands the whole `nn.Module` to `safetensors.torch.save_model`, so a tied
  tensor is stored **once**: at the shipped configuration the file holds 260 tensor entries for the 261
  names declared by `state_dict`, and the write path raises when the file does not contain exactly as
  many tensors as the model has distinct storages. The header carries four string fields: the format tag
  `lingologos-transformer-1`, the configuration as JSON, the padding id, and caller metadata.
  `load_model_safetensors` reads that header, rebuilds the architecture, and loads with `strict=True`,
  which re-establishes the tie; `read_model_safetensors_header` exposes the header without the weights
  and rejects a file whose tag is not this track or that has no configuration. Measured: 193,044,672
  bytes for 48,253,952 distinct parameters, and a reload that reproduces every tensor and every logit of
  a fixed probe batch exactly.
- **Tests**: `tests/test_model.py`, 20 checks (config guards, config round trip, forward shapes, budget
  refusal, causality, mask shapes, invariance to encoder padding, zero `<PAD>` row, tying and the
  untied variant, seed determinism of initialization, LayerNorm neutrality, the He versus Xavier
  distinction, bias bounds, gradients on every parameter, the parameter breakdown identity, save and
  load round trip with `torch.equal`, and refusal of a foreign archive).

### 1.9 `training.py` - Masked Supervision, Schedules and Constrained Decoding

`training.py` connects the corpus, the automaton and the network. It holds no hyperparameter policy of
its own: a training driver owns the command line, this module owns the arithmetic.

- **Examples and labels.** `AlgebraExample(identifier, source_text, symbols, language, domain,
  logic_family)` is one supervised pair; `protocol_of` builds `<RULE_START> ... <EOS>`;
  `label_allowed_sets` walks the automaton **once** per target and returns the admissible token set of
  every predicted position, so a target of length $n$ yields $n-1$ labels, $n-1$ admissible-set rows
  and the boolean `free` flag telling which of those positions had a real choice. On the shipped
  corpus that share is **0.1966**: 80.3 percent of supervised positions are singletons the automaton
  forces (spaces, the closing marker, `<EOS>`, the payload continuation of a leaf).
- **Admissible sets as a table, not a loop.** `AllowedSetTable` interns every distinct admissible set
  into an integer row (the corpus needs **13** rows: widest 136 tokens, narrowest 1, 8 single-choice
  rows) and materializes one dense boolean matrix $[13, V]$ on the device. Batching gathers the rows
  for the recorded states, so masking costs one `masked_fill_` over $[B, T, V]$ instead of $B \cdot T$
  automaton calls. Padding writes `rule_start_row` and the start marker so a padded label never
  receives an all-$-\infty$ row; `position_mask` removes those positions from the loss.
- **The loss and its metrics.** `masked_logits` clones the logits and fills inadmissible entries with
  $-\infty$, so cross-entropy is computed over legal alternatives only and perplexity is perplexity
  over those alternatives. `score_batch` reports loss, perplexity, exact target-sequence accuracy
  computed on the **masked** argmax, free-position accuracy, the count of generated sequences, and
  `illegal_unmasked_argmax_rate`: how often the raw, unmasked argmax falls outside the admissible set.
  The last number is not a bug report but a measurement of the division of labour: at convergence the
  model scores an inadmissible token highest at 83.4 percent of positions while its masked accuracy is
  99.9 percent, because masked cross-entropy never penalizes an inadmissible logit.
- **Optimization.** `build_optimizer` is AdamW with $\beta_1 = 0.9$, $\beta_2 = 0.98$,
  $\epsilon = 10^{-9}$, weight decay 0.01 on weight matrices and zero on biases and layernorm gains
  (two parameter groups, asserted by the tests). `cosine_schedule` is a `LambdaLR` that ramps linearly
  over the warmup steps and then decays to `final_fraction` of the peak rate; a warmup longer than the
  total is repaired rather than producing a zero learning rate.
- **Constrained decoding.** `generate_batch` decodes a whole batch under the automaton: each row keeps
  its own prefix, the position of the next symbol is `len(prefix) - 1`, the encoder memory is gathered
  by the active rows, and every emitted token is drawn from the admissible ids of that row's state, so
  an illegal continuation is unreachable rather than improbable. Greedy and temperature sampling are
  both seeded; `max_steps` is checked against the decoder position budget instead of silently
  truncating. The mechanical part of each step is batched: one keep matrix and `masked_fill` over the
  active rows, one softmax and one argmax for the greedy branch, and a persistent device-side
  decode-plan buffer that replaces the per-row rebuild of the decoder input; the lockstep invariant
  (all active prefixes share a length) lets the scored row be the zero-cost `logits[:, -1, :]` view.
  Sampling deliberately keeps one `torch.multinomial` call per row in active-slot order, because
  batching the draws would change the random stream: seeded outputs are byte-for-byte identical to
  the unbatched implementation.
- **Tests**: `tests/test_training.py`, 19 checks, including a **non-vacuous** overfit: 12 sentence and
  stream pairs trained for 130 epochs (390 updates) reach loss below 0.05, exact-sequence accuracy 1.0,
  and greedy constrained decoding reproduces all 12 streams byte for byte. Legality of generated
  prefixes is re-checked with `AlgebraMask.replay` on untrained weights, and every corrupted stream is
  refused by `validate_stream`.

### 1.10 `asic_chip/` - The Hardware Track

The same three formal mechanisms the software induces and verifies are also described as a
chip: a fixed function ASIC in SystemVerilog targeting the SkyWater `sky130A` PDK through
OpenLane. The tree is not hand written where it can be generated. Three JSON artifacts under
`asic_chip/artifacts/` hold the design data, and `asic_chip/scripts/lingologos_compiler.py`
is the only description of the datapath: it emits the three generated modules, the golden
vector table, the core self test table and a manifest with the digest of every file. The
RTL is checked in, so the checkout is readable, and `--check` re-derives every byte of it
from the artifacts, which is what makes a hand edited generated file fail instead of drift.

| Artifact | Holds | Feeds |
| --- | --- | --- |
| `model_weights.json` | a 4 by 4 matrix of signed 8 bit weights, schema `lingologos-weight-mesh-1` | the constant weight mesh |
| `gf_rules.json` | field polynomial `0x11D`, initial state, state budget 255, and the four bracket symbols with their multipliers | the bracket automaton |
| `smt_constraints.json` | eight input bits mapped to variables `A` to `H`, four result lanes, and the clause list in the constraint DSL | the combinational clause evaluator |

**The weight mesh.** The weights are compile time constants, so a product `w * X_c` is never
a multiplier: it is a shift-add tree built from the non-adjacent form of `w`, which has the
fewest non-zero digits and no two adjacent ones, so the tree alternates additions and
subtractions of shifted copies of the single operand. Each row sums four such trees into a
signed 20 bit accumulator. The generator attaches to every product a partial-sum bound of
the form `B * |X_c|` and gate `H1` proves the accumulated bound of a row fits the
accumulator: measured maximum shift 7, worst row bound 35072 against the limit 524287,
headroom ratio 14.95. Every wire carries that bound in its comment, and the gate suite
recomputes the bound from those comments and compares it with the datasheet.

**The bracket automaton.** Bracket matching is a product in `GF(2^8)` modulo the irreducible
polynomial `0x11D`: an opener multiplies the state by `0x02`, a closer by its inverse `0x8E`,
and the word is balanced exactly when the state returns to the initial value. With one state
byte the machine has 255 reachable non-zero states and order 255 for the generator `0x02`, so
the transition table is total: 255 states times 4 alphabet symbols is 1020 defined arms plus
one default arm that resets. The generator expands the whole table into
`case` arms of a single combinational block, which makes the step one clock with no
multiplier and no iteration, and the limitation is a property of the one byte budget rather
than of the table: round and square brackets share the same two multipliers, so the machine
recognizes the commutative image of Dyck-2 and accepts `(]`.

**The clause evaluator.** The constraint DSL has prefix `NOT`, prefix and infix `MUX`, and
`AND`, `OR`, `XOR` as named functions, with precedence `MUX` lower than `OR`, `OR` lower than
`XOR`, `XOR` lower than `AND`. `select ? set : clear` is the semantics of `MUX`, and each
clause compiles to a mask over the 8 input bits, so it becomes a pure tree of one bit gates:
wires only, no `always` block, no latch, no clock. Depth is a property of the tree, measured
on the dependency graph of the generated wires: 3 levels maximum for the shipped clause set,
with 3, 2, 4, 3 nodes per clause.

**The core.** An RV32E machine, embedded variant, single cycle, with the minimal implemented
subset documented in the header of `rtl/core/rv32e_core.sv` and in section 6.1 of the
integration guide: `LUI`, `AUIPC`, `JAL`, `JALR`, the six branches, the five loads and three
stores, the immediate and register arithmetic, logic and shift forms, and `FENCE` as a no-op.
The coprocessor is reached through the custom-0 opcode `0b0001011` with five instructions,
`LLSMT` for the four clause results of a byte, `LLGFS` for one field step, `LLRDM` for a
signed readback of a mesh row, `LLCTL` for the access counter and the sticky illegal flag,
and `LLHALT`; each one drives the request for a single cycle and takes its result in the same
cycle, which is what zero wait states means here. Anything the subset does not implement
traps: a 5 bit register field of 16 or above, which is the RV32E register-space rule, any
64 bit operation, any system or privileged instruction, `FENCE.I`, and a load or store that
is not naturally aligned. The trap is sticky and reaches bit 4 of the coprocessor status
word. The firmware is 97 words assembled into the instruction ROM as an initializer, word 79
is a deliberate illegal probe `ADDI x1, x16, 0`, and the self test writes the mesh result, the
clause lane word and the GF state back through the window. There is no bus and no external
memory: program and data live in on-chip arrays, 128 instruction words and 64 data words.

**Reproducibility.** `rtl/generated/MANIFEST.json` records the schema id, the digest of each
input artifact, the digest of each generated file, and the measurements of the five generator
gates `H1` to `H5`. The generator writes LF line endings and UTF-8 without a byte order mark
on every platform, so the recorded digest of a generated file equals what `sha256sum` prints
for the file in the checkout, and gate 7 of the suite verifies exactly that over the raw
bytes. `.gitattributes` pins `text eol=lf` for the whole `asic_chip/` tree, because a Windows
checkout with `core.autocrlf` would otherwise rewrite the input artifacts, the generated RTL and
the memory images to CRLF: the digests would stop matching the bytes on disk and the generated
files would look stale on that host alone.

**Status of this track, stated without inflation.** Python carries the generator, its five
gates, and 23 tests that recompute the datapath, the field, the clause masks and the
instruction semantics from an independent model. Verilator 5.054, run from the image
`verilator/verilator:latest`, linted the design clean under `-Wall` and replayed all 304
golden rows plus the core self test in two independent paths, 0 mismatches, and along the way
it reported defects in the RTL and in the checkers, items 7 to 16 of section 4 of the report,
all fixed. The first place and route attempt, on 2026-11-09, reached the 25th step of the
OpenLane 2 Classic flow: Yosys mapped the design into `sky130_fd_sc_hd` at 11,015 cells on
10,938 nets and 149,098 square micrometers of cell area, the lint, the checkers, the floorplan,
the tap and cap rows, the power distribution network, the global placement and the pin placement
completed, and the step that places the pins from `openlane/pin_order.cfg` stopped the run on a
file written in the format of OpenLane 1. That step reads the file with a grammar of its own,
which has no comment token and matches anchored regular expressions against the bit level names
of the netlist, and section 5 of `asic_chip/doc/build_instructions.md` now records that grammar
and the rewritten file. After that file was rewritten, the same command ran all 78 steps of the
same flow twice more on the same day, in 16 min 59 s and in 12 min 12 s, and both produced a layout:
three GDSII files, a DRC report at zero violations in Magic and in KLayout, an LVS report reading
`Final result: Circuits match uniquely.`, a static IR drop report, and a static timing report over nine
corners. The first of those two, at the 8.0 ns bring-up period then in force, left a signoff summary
line saying `Antenna Failed` on 54 pins and 46 nets, and worst setup slack of -4.4409 ns in the typical
corner and -15.7205 ns in the slow one. The second, at a 30.0 ns gate, is the run whose manufacturability
report reads `Antenna Passed`, `LVS Passed` and `DRC Passed`; it still exited non zero, on setup in one
corner at -0.4906 ns in `max_ss_100C_1v60` and on hold in seven corners at a worst -0.1540 ns, every
violating path from an input port to a register. The hold side of that second run is what moved two
resizer margins: the resizer closed hold at +0.100201 ns in `nom_tt_025C_1v80` and the same corner read
-0.058548 ns at signoff, because detailed routing and extraction took about 0.16 ns out of those paths
and the Classic flow repairs hold nothing after them. No second simulator has been run, no run here has
closed signoff, and no maximum operating frequency is
claimed anywhere in this tree: the 4.0 ns clock period in the SDC is a declared budget, and what is
measured is the slack a layout produced at a stated period and corner. The section 5 script runs a
second, deliberately looser constraint set by default, 32.0 ns in `config.bringup.json` and
`lingologos.bringup.sdc` with `PL_RESIZER_HOLD_SLACK_MARGIN` and `GRT_RESIZER_HOLD_SLACK_MARGIN` at
0.40 ns, selected against the declared one with `LL_OPENLANE_CONFIG`, and a one
command setup script installs the toolchain that makes any of that runnable. Three things those
complete runs taught about the configuration files, and all three are corrected in them: `PNR_SDC_FILE` and
`SIGNOFF_SDC_FILE` were undefined, which sends the placement and routing steps to a generic
constraint file instead of this design's, and both files now name the design constraint file under
those keys; `QUIT_ON_TIMING_VIOLATIONS` and `RUN_CVC` are keys OpenLane 2.3.10 does not read at all,
so they never gated anything and are gone, while what does gate timing is the corner list, and both
files now set `SETUP_VIOLATION_CORNERS` and `HOLD_VIOLATION_CORNERS` to every corner instead of
inheriting the `["*tt*"]` that the PDK compatibility layer installs; and the OpenLane 1
`DIODE_INSERTION_STRATEGY` key is accepted, deleted and recompiled into the native antenna knobs,
which for the value 3 these files carried disabled the heuristic diode insertion and the diodes on
ports the same files asked for, so the native knobs are written directly now. That script also selects the interpreter the toolchain is installed on, 3.12 at
best, because the published wheel sets of the two compiled dependencies of the `openlane` package
stop at cp313 for `klayout` 0.29.12 and at cp312 for `libparse` 0.3.1, and both source
distributions failed to compile here. When the package manager cannot provide such an interpreter
the script obtains one itself, first from the archive Ubuntu defers to for older Pythons and then
as a standalone build under `~/.local/share/lingologos`. That interpreter is also required to
import `tkinter`, which the `openlane` package imports while starting up and which Debian and
Ubuntu package apart from the interpreter. The flow entry point then looks for the installed
`openlane` in `LL_OPENLANE_BIN`, in `~/openlane-venv/bin` and on `PATH`, in that order, and invokes
one it finds in that virtual environment with `--dockerized`, because the package brings no tools
of its own and the container image does. `asic_chip/doc/verification_report.md`
separates executed from declared claim by claim.

---

## 2. Step-by-Step Configuration and Training Guide

### 2.1 System Requirements and Dependencies
- Python 3.10+ (tested up to Python 3.12).
- Core packages:
  - `z3-solver >= 5.0.0`
  - `lark >= 1.2.0`
  - `pyyaml >= 6.0`
  - `numpy >= 1.24.0`
  - `httpx >= 0.24.0` - client of the federated HTTP transport of section 5.5, used only when a node
    declares `"transport": "http"`
  - `pytest >= 8.0.0`
  - `tomli >= 2.0.0`, marked `python_version < "3.11"` - the reader of `pyproject.toml` used by
    `tests/test_workbench_isolation.py`. `tomllib` is standard library from 3.11 on, and the declared
    floor of this project is 3.10, so on that interpreter the gate imports `tomli` instead; on 3.11 and
    newer the marker resolves away and nothing is installed
- The neural engine, installed with `pip install -e ".[engine]"`:
  - `torch >= 2.0.0` - the runtime the parser, the trainer and the decoder are written against
  - `safetensors >= 0.4.0` - release format of the pure-model weights, section 1.8

  It is an extra because it is heavy and because most of the surface does not need it: the CLI,
  the daemon, the tokenizer and the formal verifier import none of it. Three moves make that true
  rather than aspirational. `neuro_symbolic/grammar.py` imports torch inside
  `PCFGrammar.from_model()`, the one method that reads a model's parameters, so a grammar built
  from JSON or YAML costs nothing; `neuro_symbolic/__init__.py` resolves its public names through
  a module level `__getattr__` (PEP 562) instead of re-exporting them eagerly, so
  `import neuro_symbolic` pulls in no submodule until a name is read; and `verification.py` names
  `PCFGrammar` only in an annotation, which `from __future__ import annotations` makes lazy.

  The consequence worth stating on its own: the formal Z3 verification runs without the engine,
  so a reader can prove a grammar sound without downloading a neural runtime.

  The one path that does need it is the dataset grammar, which decodes with learned weights. It
  checks for the engine before importing any neural module and raises `TextRoutingError` naming
  `pip install "lingologos[engine]"`, so a missing engine reads as a remedy rather than as a
  crash. The generic grammar, the default when nothing more specific is asked for, decodes with
  the built-in alphabet of the node and never touches torch.

  `tests/test_engine_optional.py` pins the contract from the syntax trees, and the job
  `test-light` of `.github/workflows/ci.yml` installs the base package alone and runs the suite
  that must pass without the engine.
- The federated Git transport of section 5.5 shells out to `git`, an external program that must be on
  the `PATH` for a node declaring `"transport": "git"`; no other Python package is involved.
- Optional, used only when publishing: `huggingface_hub >= 0.23.0`, installed with
  `pip install -e ".[publish]"`. The dataset publishers under `datasets/*/tools/publish_dataset.py`
  import it inside the upload step and nowhere else, so building a release folder needs no Hub
  package and no network access.
- The `asic_chip/` track of section 1.10 adds no dependency at all: its generator uses only the Python
  standard library and its gates run inside `pytest`. The tools that would take it further, Verilator,
  Icarus Verilog, Yosys and the sky130A PDK, are external programs and none is installed in the
  checkout where this track was written. OpenLane is the exception in form: `pip install openlane`
  gets version 2, which drives the tools of every step inside containers, and its compiled
  dependencies limit the interpreter of that environment to 3.12 or older on this platform. None of
  them is installed here. Section 2.4 gives the commands and marks what was actually run.

Installation:
```bash
pip install -r requirements.txt   # dev + publish + engine, the full checkout
pip install -e .                  # the package alone: CLI, daemon, tokenizer, Z3 verifier
pip install -e ".[engine]"        # the neural decoding runtime, only when weights are decoded
```

### 2.2 Running Training and Synthesis Pipeline
To train the model, extract the discrete grammar, and run the four acceptance gates:
```bash
python3 src/neuro_symbolic/synthesize.py
```
This command generates the following files in `artifacts/` (the directory is resolved against the
repository root, so the command also works from a different working directory):
1. `artifacts/grammar_weights.pt`: PyTorch checkpoint of `rule_logits`, `term_logits`, `family_logits` and the run configuration.
2. `artifacts/grammar.json`: JSON CNF grammar specification (with `probability` and `probability_pre_pruning`).
3. `artifacts/grammar.yaml`: YAML grammar specification.
4. `artifacts/DynamicGrammarIta.gf`: Grammatical Framework abstract/concrete code.
5. `artifacts/metrics.json`: machine-readable report with sections `config` (all hyperparameters and seeds),
   `metrics_train` / `metrics_test`, `grammar` (rule counts, `valid_pcfg`, `lhs_masses`, `lark_compiles`),
   `language` (coverage, negative-control rejection, gold rule precision/recall/$F_1$),
   `soundness` (status, certificate, counterexample, search bound, human-readable English `notes`) and `gates` (`G1`–`G4` booleans).

**Acceptance gates** (`G1` grammar validity, `G2` 100% corpus coverage, `G3` negative-control rejection
plus gold rule $F_1$, `G4` Z3 soundness `UNSAT`): the process exits with a **non-zero code** if any gate
fails, which is what CI enforces; `--lenient` downgrades that to a warning. `--list-only` re-loads an
existing checkpoint/artifacts and re-runs verification without training. All hyperparameters are
exposed as flags (`--init`, `--epochs`, `--lr`, `--tau`, `--tau-start`, `--entropy-penalty`,
`--prune`, `--search-bound`, `--num-nt`, `--test-fraction`, `--seed`, …); the full matrix is in
`README.md` §5 and `--help` is authoritative. Every piece of runtime prose is English ASCII, as
required by `AGENTS.md` §2: the `--help` text, the progress lines, the gate labels (`G1a` Lark
compilation, `G1b` valid PCFG, `G2` corpus coverage, `G3` negative controls, `G3b` gold rule $F_1$,
`G4` SMT inclusion check) and the final verdict line `FINAL VERDICT: PASS|FAIL`. The `SoundnessReport`
notes and the assertion messages of the test suite follow the same rule (formal operators are spelled
out, for example `P AND NOT G`, so that Python sources stay ASCII only).

### 2.3 Running Regression Tests and CI
Execute all unit and integration tests locally:
```bash
pytest -v tests/
```
The repository includes `.github/workflows/ci.yml` running pytest and the synthesis pipeline on GitHub Actions across Python versions 3.10, 3.11, and 3.12.
That floor is the reason the isolation gate has two readers: `tomllib` is standard library only from 3.11 on, and the gate parses `pyproject.toml` on every interpreter in the matrix, so it falls back to `tomli` under the marker `python_version < "3.11"`.
Section 8.6 records the other thing that matrix needs, the native libraries Qt loads on Linux and the `QT_QPA_PLATFORM=offscreen` the workbench tests run under.

### 2.4 Building and Checking the `asic_chip/` Track

Every command runs from the repository root, because the file lists in `asic_chip/config.json`,
in `asic_chip/Makefile` and in `sim/sim_main.cpp` are relative to it.

| step | command | tool | status in this checkout |
| --- | --- | --- | --- |
| regenerate the generated RTL, both vector tables and the manifest | `python asic_chip/scripts/lingologos_compiler.py` | CPython, standard library only | EXECUTED, `FINAL VERDICT: PASS` |
| prove the checked in files are the current ones | `python asic_chip/scripts/lingologos_compiler.py --check` | same | EXECUTED, adds the `RTL_matches_artifacts` gate |
| run the gate suite required by `AGENTS.md` | `pytest -v tests/` | pytest | EXECUTED, 464 passed, 10 skipped |
| lint and infer latches | `verilator --lint-only ... -DLL_DEBUG_PORTS --top-module lingologos_top` | Verilator 5.006 or later | EXECUTED in the image `verilator/verilator:latest`, Verilator 5.054, through `make -f asic_chip/Makefile lint`: exit 0, no warning left. NOT RUN on the host, where there is no Verilator and no `make` |
| replay the 304 golden rows against Verilog | `verilator --cc --exe --build ... sim/sim_main.cpp` | Verilator and a C++ compiler | EXECUTED in that image, through `make -f asic_chip/Makefile sim-verilator`: 304 rows plus the core self test, 0 mismatches, `FINAL VERDICT: PASS`, 91 clock cycles for the self test, VCD written |
| run the SystemVerilog testbench | `verilator --binary --timing ...` | Verilator | EXECUTED in that image, through `make -f asic_chip/Makefile sim-tb`: same checks, same verdict |
| run the testbench in a second simulator | `iverilog -g2012` plus `vvp` | Icarus Verilog | NOT RUN, Icarus is not installed |
| place and route, first attempt | `sh asic_chip/scripts/build_gds.sh` | OpenLane 2.3.10 plus the sky130A PDK | EXECUTED in WSL Ubuntu with Docker Desktop, 24 of 78 steps, stopped at the custom I/O placement step on `pin_order.cfg`, exit 65 |
| place and route, second attempt of the same day | the same script, after the pin plan file was rewritten | the same | EXECUTED end to end, all 78 steps in 16 min 59 s: three GDSII files, DRC zero in Magic and KLayout, LVS circuits match uniquely, IR drop and nine corner static timing reports, `Antenna Failed` on 54 pins and 46 nets, exit non zero on deferred setup and hold violations at the 8.0 ns gate of that run |
| place and route, third attempt of the same day | the same script, with the antenna knobs written natively and the bring-up period at 30.0 ns | the same | EXECUTED end to end, all 78 steps in 12 min 12 s: three GDSII files, DRC zero in Magic and KLayout, LVS circuits match uniquely, and a manufacturability report reading `Antenna Passed`, `LVS Passed` and `DRC Passed`; exit non zero on deferred setup violations in one corner at -0.4906 ns and hold violations in seven corners at a worst -0.1540 ns, all of them input port to register |

The three Verilator rows ran in the official container image with the checkout mounted at
`/work`, the route `asic_chip/doc/build_instructions.md` documents for a host that has no
Verilator: that image carries its own `make` and a C++ compiler, so the make targets work
there unchanged. Section 2.4 of `asic_chip/doc/verification_report.md` quotes the output those
runs produced, and section 1 of the same report lists which tools were present where.
The three place and route rows ran in WSL Ubuntu 26.04 with Docker Desktop, from the copy of this
tree that the setup script writes under `/home/<user>/LingoLOGOS`, with openlane 2.3.10 on the host
inside `~/openlane-venv` and its steps executed in the image
`ghcr.io/efabless/openlane2:2.3.10`; section 2.5 of the same report gives the three run directory
names and the reports each run left. The numbering of the steps inside a run directory changes
between runs, because the configuration enables steps, so the reports are named by step kind and not
by number.

The generator refuses to emit RTL when one of its own gates fails: `H1` the shift-add trees fit
the 20 bit accumulator, `H2` the field table is closed and irreducible, `H3` the clause network
is latch free with no unused lane, `H4` every vector row is in range, `H5` the core self test
agrees with the engines. `--lenient` reports the failing gate instead of stopping, and the final
verdict stays `FAIL`, so an experiment can inspect the numbers without producing RTL that
silently violates the contract. `--out-dir` and `--sim-dir` write to a scratch directory, which
is how the reproducibility gate regenerates without touching the checkout.

The tool chain beyond Python is external and is not a package dependency of this project: the
generator imports nothing outside the standard library, and the gate suite needs only the
`pytest` already declared in `requirements.txt` and `pyproject.toml`. That is why the ASIC gates
run in CI on Python 3.10, 3.11 and 3.12 even though no runner has an HDL tool. `requirements.txt`
and `pyproject.toml` are unchanged by this track, and `.gitignore` now ignores the build products
`asic_chip/sim/obj_dir`, `obj_dir_tb`, `obj_dir_vvp`, `*.vcd`, `*.vvp` and `asic_chip/openlane/runs`
while keeping `asic_chip/rtl/generated` versioned on purpose.

---

## 3. Mathematical Demonstrations and Concrete Proofs

This section provides clear, step-by-step mathematical proofs demonstrating that the parser computations and SMT verifier deliver exact, non-hallucinated results.

### Example 1: Manual Trace of Inside Soft Semiring on String `()`

Consider string $X = (\text{"("}, \text{")"})$ with length $N = 2$.
Vocabulary: $x_0 = \text{"("}$ (index 0), $x_1 = \text{")"}$ (index 1).
Non-terminals: $V_N = \{S, NT_1, NT_2\}$ ($K=3$).

Suppose the grammar parameters in log-space are configured as:
- Family gates (§1.1): $\pi_S = 1$ (only binary productions for $S$), $\pi_{NT_1} = \pi_{NT_2} = 0$ (only terminal emissions).
- Binary production: $\log P(S \to NT_1 \ NT_2) = \log(1.0) = 0$
- Terminal emissions:
  - $\log P(NT_1 \to \text{"("}) = \log(1.0) = 0$
  - $\log P(NT_2 \to \text{")"}) = \log(1.0) = 0$
All other productions have negligible probability ($\to -\infty$).

With the joint gate of §1.1 this parameterization satisfies the distribution invariant exactly:
$1.0 + 0 = 1.0$ for $S$, and $0 + 1.0 = 1.0$ for $NT_1$ and $NT_2$. Under the previous
independent-softmax encoding the same logits gave mass $2$ per non-terminal, and the likelihood
computed below would have been inflated by $2^{3} = 8$ (one factor per derivation node).

#### Step 1: Base Case Initialization ($L = 1$)
For each substring of length 1:
- Substring $x_0 = \text{"("}$ ($i=0, j=0$):
  $$I(0, 0, NT_1) = \log P(NT_1 \to x_0) = \log(1.0) = 0$$
  $$I(0, 0, S) = -\infty, \quad I(0, 0, NT_2) = -\infty$$
- Substring $x_1 = \text{")"}$ ($i=1, j=1$):
  $$I(1, 1, NT_2) = \log P(NT_2 \to x_1) = \log(1.0) = 0$$
  $$I(1, 1, S) = -\infty, \quad I(1, 1, NT_1) = -\infty$$

#### Step 2: Recursive Inside Step ($L = 2$)
We compute the log-probability for the full sequence ($i=0, j=1$, length 2) under start symbol $S$.
The only valid split point is $k = 0$.
The differentiable Inside equation is:
$$I(0, 1, S) = \mathrm{LogSumExp}_{B, C} \left( \log P(S \to B \ C) + I(0, 0, B) + I(1, 1, C) \right)$$

Evaluating for pair $(B, C) = (NT_1, NT_2)$:
$$\text{term} = \log P(S \to NT_1 \ NT_2) + I(0, 0, NT_1) + I(1, 1, NT_2) = 0 + 0 + 0 = 0$$

For any other pair $(B, C)$, at least one term is $-\infty$.
Therefore:
$$I(0, 1, S) = \log(e^0) = 0$$

The marginal sequence probability under the model is:
$$P(S \stackrel{*}{\Rightarrow} \text{"()"}) = \exp(I(0, 1, S)) = \exp(0) = 1.0$$
This demonstrates that the differentiable soft semiring reproduces exact symbolic likelihood without numerical deviation.

---

### Example 2: Grammar-Level Soundness Proof via Z3 (Inductive Counter Certificate)

We prove that **every** word generated by the induced grammar is a balanced bracket word, i.e.
$L(G) \subseteq \mathrm{Dyck}\text{-}2$. This is a property of the grammar, not of one string.

#### Counter abstraction
For a word $w$ over $V_T$, let $r(i)$ / $s(i)$ be the running round/square counters after reading the
first $i$ tokens, starting from $r(0) = s(0) = 0$. Define the **signature**
$$\sigma(w) = \big(\Delta_r,\ \Delta_s,\ \mu_r,\ \mu_s\big), \qquad \Delta_r = r(|w|),\ \Delta_s = s(|w|),\ \mu_r = \min_i r(i),\ \mu_s = \min_i s(i)$$
so that $w$ is well bracketed iff $\Delta_r = \Delta_s = 0$ and $\mu_r = \mu_s \ge 0$
(`is_well_bracketed`). Composition of counters is associative:
$$\Delta(uv) = \Delta(u) + \Delta(v), \qquad \mu(uv) = \min\big(\mu(u),\ \Delta(u) + \mu(v)\big)$$

#### Certificate and transfer constraints
`verify_language_soundness()` asks Z3 for one signature per non-terminal,
$(\delta_r, \delta_s, m_r, m_s)_A$, constrained to be a **valid over-approximation** of everything $A$
can generate:
- terminal production $A \to a$: $\delta = e(a)$ and $m = e(a)$, with $e(\texttt{(}) = (1,0)$,
  $e(\texttt{)}) = (-1,0)$, $e(\texttt{[}) = (0,1)$, $e(\texttt{]}) = (0,-1)$;
- binary production $A \to B\,C$: $\delta_A = \delta_B + \delta_C$ and
  $m_A = \min(m_B,\ \delta_B + m_C)$, encoded in Z3 as a conditional transfer so the solver selects the
  true prefix minimum:
  ```python
  solver.add(d_r == b_r + c_r, d_s == b_s + c_s)
  solver.add(m_r == z3.If(b_mr <= b_r + c_mr, b_mr, b_r + c_mr))   # A -> B C
  solver.add(m_s == z3.If(b_ms <= b_s + c_s,  b_ms, b_s + c_s))
  ```
  where $(b_r, b_s, b_{m_r}, b_{m_s})$ is the signature of $B$ and $(c_r, c_s, c_{m_r}, c_{m_s})$ that of $C$.

#### Theorem (soundness of the certificate)
If such a signature exists for every production of $G$ and the start symbol satisfies
$$\delta_S = (0, 0) \quad \wedge \quad m_S \ge (0, 0)$$
then $L(G) \subseteq \mathrm{Dyck}\text{-}2$.

*Proof.* By induction on derivation depth $d$: for $d = 1$ (production $A \to a$) the constraint sets
$\sigma(a) = (e(a), e(a))$, which is exact. For $A \Rightarrow a_1 \dots a_n$ through $A \to B\,C$ with
depths $< d$, the induction hypothesis gives $\sigma(\mathrm{yield}(B)) \ge_{\text{ovx}} (\delta_B, m_B)$
and likewise for $C$; by the composition law above, the yield of $A$ has
$\Delta = \delta_B + \delta_C = \delta_A$ and $\mu = \min(m_B, \delta_B + m_C) = m_A$. Hence
$\sigma(\mathrm{yield}(S)) = (\delta_S, m_S)$, and the hypothesis on $S$ gives $\Delta = 0$ and
$\mu \ge 0$, i.e. the yield is well bracketed. $\blacksquare$

The Z3 query answers `UNSAT` precisely because no derivation can witness $\neg G$; the report status is
`STATUS_PROVED` and the certificate is written to `artifacts/metrics.json`.

#### Certificate of the shipped grammar (seed 42 run)
| Non-terminal | $\delta_r$ | $\delta_s$ | $m_r$ | $m_s$ | reading |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `S` | 0 | 0 | 0 | 0 | balanced, never below the starting depth |
| `OPN_R` | 1 | 0 | 1 | 0 | opens a round pair |
| `CLS_R` | -1 | 0 | -1 | 0 | closes one round pair |
| `OPN_S` | 0 | 1 | 0 | 1 | opens a square pair |
| `CLS_S` | 0 | -1 | 0 | -1 | closes one square pair |

Every production of the 9-rule extracted grammar satisfies the transfer constraints, and
$\delta_S = (0,0)$, $m_S = (0,0) \ge (0,0)$: the grammar is provably sound at any derivation depth.

#### Refutation path (what happens when the grammar is wrong)
Before asking for a certificate, the verifier enumerates all words up to `--search-bound` tokens and
checks them with the discrete CYK. For the 4-non-terminal grammar shipped before this revision, which
forced one closing non-terminal to emit both `)` and `]`, the search returns the witness **`(]`**
together with its derivation tree, and the status is `STATUS_REFUTED`. The same case is locked by
`tests/test_verification.py::test_overgenerating_grammar_is_refuted`.

#### Completeness caveat
A signature per non-terminal is an *under-approximation*: some grammars generate only balanced words
but admit no such signature (the context in which a non-terminal occurs matters). The verifier then
answers `INCONCLUSIVE` rather than `UNSAT`. The failure mode is therefore conservative — it can never
produce a false "sound" verdict, which is exactly the bug the previous encoding had. A solver that
answers `unknown` on the signature premises is likewise reported as `INCONCLUSIVE`, with a note
naming the unknown answer: `z3.unknown` and `z3.unsat` are distinct verdicts, and only the latter
points at a grammar defect.

#### Note on the single-string diagnostic
`check_word_balance_z3(tokens)` encodes one word with integer states $R_0, \dots, R_n$, premises
$R_0 = 0$ and $R_{i+1} = R_i \pm 1$, and the goal **in the thesis**:
$$\big(R_n = 0\big) \wedge \big(\forall i,\ R_i \ge 0\big)$$
The old encoding placed $\forall i, R_i \ge 0$ among the **premises**; for `())`, `)(` and `][` those
premises are unsatisfiable on their own, so `check(P ∧ ¬G)` returned `UNSAT` trivially and the tool
reported "sound" for malformed words. The current version guards premise consistency
(`INCONSISTENT_PREMISES`) and returns `INVALID` for those inputs, as asserted by the regression tests.
The same distinction applies to the single-string guard: a premise set the solver cannot decide
reports `UNKNOWN`, never `INCONSISTENT_PREMISES`.

---

## 4. Maintenance and Extension Procedures

To maintain high engineering and academic standards:

### 4.1 Extending to New Languages (e.g. Dyck-$k$, Arithmetic Expressions)
1. **Extend Vocabulary**: Update `VOCAB` and `VOCAB_MAP` in `DyckDataset`, or implement a new dataset generator in `trainer.py`.
2. **Dimension Non-Terminals**: Adjust `--num-nt`. For Dyck-$k$ in CNF the minimal skeleton needs $K = 1 + 2k$ non-terminals (one start symbol, $k$ openers, $k$ closers); Dyck-2 therefore needs $K = 5$, which is the default. A too-small $K$ cannot express the language (the previous 4-symbol "prior" could not, and generated `(]`).
3. **Mirror the Ground Truth**: Add the new CNF to `reference.py` (`GOLD_*` constants) so `--init prior`, the negative controls and `gold_rule_f1` stay meaningful; extend `BRACKET_EFFECT` / `counter_signature` in `verification.py` with the new symbol effects.
4. **Regenerate Artifacts**: Run `python3 src/neuro_symbolic/synthesize.py` to retrain and export the updated PCFG.
5. **Formal Verification**: Ensure gates `G1`–`G4` pass, i.e. `verify_lark_compilation()` + `verify_pcfg_distribution()`, 100% `verify_corpus_coverage()`, `verify_negative_controls()` and `verify_language_soundness()` returning `UNSAT`. (`verify_lark_syntax()` and `verify_smt_soundness()` no longer exist.)

### 4.2 Monitoring Training Dynamics
- `avg_entropy` is the mixture entropy $\sum_A H(A)$ of §1.3, bounded by
  $K\big(\log 2 + \max(2\log K,\ \log|V_T|)\big)$ — $19.6$ nats for $K = 5$, $|V_T| = 4$. It should decrease monotonically; if it plateaus above $\approx 8$ nats, raise `--entropy-penalty` ($0.05$ was too weak: it left the grammar dense, `rule_sparsity` $= 0$, and the extracted grammar still accepted non-Dyck words).
- `rule_sparsity` and `max_lhs_mass_error` are the health signals of the extracted distribution: target sparsity $\gtrsim 0.9$ and mass error $< 10^{-5}$.
- `grad_norm` is measured **after** `clip_grad_norm_`, so it is capped by `max_grad_norm = 1.0`; it is a diagnostic of how often clipping fires, not a stability criterion. Do not chase a threshold such as $< 10^{-4}$ on this quantity.
- Temperature annealing (`--tau-start` $\rightarrow$ `--tau`) matters more than the epoch count: a sharpened final $\tau$ with a weak entropy penalty leaves the gate diffuse, and extraction then prunes rules that the optimized distribution still needs.

### 4.3 Repository Hygiene
- Never commit `*.pyc` bytecode or `__pycache__/` folders.
- Store trained weights strictly under `artifacts/grammar_weights.pt`; keep `artifacts/metrics.json` next to the grammars so every exported artifact stays auditable. `artifacts/` is version-controlled and is overwritten by each `synthesize.py` run. `tests/test_grammar_artifacts.py` locks that state: it runs the synthesis into a temporary folder and refuses a checkout whose committed grammar JSON, YAML or GF module no longer equals what the current code exports, and it checks the four gates of the report rather than its measured digits, since two runs with the same seed differed there in the eighth significant digit. The folder is load-bearing beyond that track: gate 3 of the ASIC suite reads `artifacts/grammar.json` for the terminal set it compares with the alphabet of the generated automaton.
- **The two user-facing folders are ignored by default, with the shipped material re-included.** `datasets/` and `topologies/` are the places where a user writes their own material: a corpus folder for a new federated node, a topology document saved by the workbench canvas. The `.gitignore` therefore excludes both folders wholesale (`datasets/*`, `topologies/*`) and brings the shipped material back one entry at a time with negation patterns (`!datasets/agente_alfa/`, `!datasets/agente_beta/`, `!datasets/arbitro_logico/`, `!topologies/federated_mesh.json`). This is the exclusion technique: the default answer for a new path is "not tracked", so a new dataset or topology never reaches `git status` from the moment it is saved, and a missing negation is a visible omission instead of an accidental commit. One ordering constraint follows from the last-matching-pattern-wins rule and must be preserved when the file is edited: the negations come after the two folder patterns, because a pattern placed later in the file overrides an earlier one. Shipping a new dataset or topology therefore takes one extra negation line; a new user dataset or topology takes none. Already tracked files are unaffected by ignore rules, and `tests/test_federation.py` keeps reading `topologies/federated_mesh.json` as before. What ships in the two folders is **example material**, and the documentation says so rather than implying it: the three node payloads are the fixed sample a federated node has to provide, the two topology documents are sample routing matrices over those nodes and not a recommended deployment, and a dataset track kept under `datasets/` documents itself in the `README.md` inside its own folder, with its own commands, its measured numbers and its declared limits. Section 7 of `README.md` states the same for the reader of the repository, and a track that is documented that way can be moved, republished or dropped without anything outside its folder noticing.

### 4.4 Known Limitations (measured, not asserted)
1. **Induction from random initialization is not yet solved.** With `--init random` (120 epochs, same optimizer
   and annealing schedule, `--seed 42`) the model fits the corpus but converges to an **over-generating** grammar:

   | Signal | Value |
   | :--- | :--- |
   | Extracted rules | 10 (3 binary + 7 terminal) over `S, NT_1..NT_4` |
   | Rule set | `S -> NT_4 NT_2`, `NT_4 -> S NT_4`, `NT_4 -> NT_1 S`, `NT_1 -> '(' \| '['`, `NT_2 -> ')' \| ']'`, `NT_3 -> '['`, `NT_4 -> '(' \| '['` |
   | `ppl_per_symbol` (test) | 3.864 |
   | `rule_sparsity` | 0.890 |
   | Corpus coverage | 100% |
   | Negative-control rejection | 98.5% (`(]`, `[)`, `(()]()` wrongly accepted) |
   | Gold rule $F_1$ | 0.421 ($P$ 0.400 / $R$ 0.444) |
   | Z3 verdict | `SAT`, witness `(]` derived by `S -> NT_4 NT_2` (gate `G4` **FAIL**) |

   The latent symbols collapse onto “openers/closers that mix bracket types” instead of the gold
   $O_R/C_R/O_S/C_S$ partition, which is exactly the failure mode the corrected soundness gate now catches
   (the same shape of error the shipped 4-symbol prior had). Unsupervised grammar induction on Dyck-2 within
   this budget is therefore an open problem; the passing default run relies on a disclosed structural prior.
2. **Perplexity target unmet.** Hold-out `ppl_per_symbol` is $2.86$ against the $\le 1.25$ goal inherited from the original specification; that target was reported as met previously only because the mass-$2$ bug deflated the likelihood.
3. **Certificate incompleteness.** The per-non-terminal signature proves soundness but is not complete (`INCONCLUSIVE` is possible); witness search is bounded by `--search-bound`.
4. **Model class.** A CNF PCFG with $K$ latent symbols cannot represent languages whose CNF needs more symbols, and the inside objective does not encourage disambiguation: several grammars fit the corpus, and only the extracted one is verified.
5. **No bit-exact reproducibility.** No global `torch` seed or deterministic algorithm setting is enforced inside the library; only `synthesize.py` seeds `random`/`torch`, so artifacts are reproducible per machine/build, not across PyTorch releases.
6. **The hardware track has layout evidence and no silicon evidence.** Verilator 5.054 ran in the container image `verilator/verilator:latest`, and linted and simulated the design: the RTL elaborates clean under `-Wall`, runs latch free, and reproduces all 304 golden vector rows plus the core self test with 0 mismatches in two independent paths. OpenLane 2.3.10 with the sky130A PDK completed two place and routes on 2026-11-09, all 78 steps each, which is why this tree now quotes post-layout numbers: three GDSII files per run, DRC at zero violations in Magic and in KLayout, LVS circuits match uniquely, area and utilization measured, static IR drop measured, and static timing reported over nine corners. What is still missing is a run that closed: both of them exited non zero on deferred setup and hold violations, the first also failed its antenna check on 54 pins and 46 nets while the second reported `Antenna Passed`, and both were constrained to a bring-up period, not to the declared one. There is no Icarus here and no second simulator has seen this RTL, and there is no Calibre and no signoff of that kind. The 4.0 ns period in `asic_chip/openlane/lingologos.sdc` is a declared budget and has never been routed; the layout of the first run misses setup by 4.4409 ns in the worst typical corner and by 15.7205 ns in the worst slow corner at an 8.0 ns period, and the layout of the second is 0.4906 ns short of a 30.0 ns period in that same slow corner while losing hold by up to 0.1540 ns on input paths. Power is a tool estimate under a default activity model, not a rating, and the datasheet labels every one of those figures with what it is.
7. **The hardware bracket tracker recognizes the commutative image of Dyck-2.** With one state byte, round and square brackets must share the same two multipliers, so the automaton accepts `(]` and `][`. This is the same over-generation the software soundness certificate was built to catch, and it is declared in `asic_chip/artifacts/gf_rules.json` and in the datasheet instead of being papered over.
8. **The core implements a documented subset, not a profile.** Every 64 bit operation, every system and privileged instruction, `FENCE.I`, any register field of 16 or above and any unaligned access are reported as illegal rather than performed; the 97 word firmware is an instruction-set self test of that subset, not an application.
9. **No electrical characterization.** Absolute maximum ratings, supply current ranges and junction temperature limits are not characterized, and the package entry in `asic_chip/config.json` is a declared body chosen to fit 146 signal bits plus the declared power pins, not a purchased part.

### 4.5 Coverage of the Test Suite
`tests/` (530 tests collected, 504 of them outside the two ASIC files of section 1.10) locks,
in particular: the distribution invariant for the parser and for the
extracted grammar; inside vs Viterbi agreement; post-pruning renormalization against
`probability_pre_pruning`; disjoint train/test split; the corrected semantics of
`check_word_balance_z3` (regression: `())`, `)(`, `][`, `((`, `[(]`, `(()[]` must be `INVALID`);
refutation of an over-generating grammar with the witness `(]`; the `gold_rule_f1` alignment on an
isomorphic copy of the gold CNF with renamed non-terminals; and the negative-control generator
(every control must be outside Dyck-2).

The model modules add two suites. `tests/test_tokenizer.py` (16 tests) locks determinism of the
learned vocabulary, losslessness of the pre-tokenization, the no-merge rule on protected atoms, a
byte-exact round trip, zero unknown tokens including invisible whitespace and digit runs, one token
per algebra symbol, rejection of a symbol that only looks atomic (`SCHEDULEX`, `review`), the two
stop conditions of the merge loop, `encodable_symbols`, and `save` / `load` identity plus refusal of
a foreign format id. `tests/test_masking.py` (40 tests) locks the reader/writer inverse property,
refusal of fourteen malformed trees (missing and extra child, crossed brackets, leaf where an
operator name belongs, leaf shape too short or too long, unknown operator or leaf tag, payload
without a leaf, truncated stream, second root, nested leaf), the fact that the operator name alone
fixes every later closing bracket, the round-node-only root, the leaf shape profile, progress on
every proper prefix of a legal stream, seed reproducible sampling whose 200 draws are all legal
Dyck-2 trees, that the learned child-kind refinement strictly narrows the mask, and at token level
the gold protocol step by step, the closing marker available only at completeness, the forced single
space separator, `-inf` on every inadmissible logit with admissible scores untouched and zero
probability mass outside the allowed set, and hard errors on a narrower logits vector or a missing
alphabet symbol.

The node wrapper adds `tests/test_lllayer_text_routing.py` (27 tests): the generic alphabet with and
without the modifier word, the parity between the turn harness and the query path, the topology
binding read from `config/topology.json`, mention order deciding which endpoint is the source,
refusal of a route a restricted routing matrix does not declare, refusal of a sentence naming one node
only, the `--route` edge ride whose sentence names nothing and whose refusal lists the declared
routes, a corpus sentence decoded into a stream the algebra automaton revalidates symbol by symbol, the
package that reports what a folder is missing, and the command line contract checked in a separate
interpreter: tree output, the envelope that comes back when an envelope was piped in, the dataset
report, `--show-topology`, exit code 2 with a single English line on stderr and empty stdout, the
query that needs no `--node-id`, the turn that still does, the stderr warning of the silent generic
fallback, and the turn path unchanged when no query flag is present.

The interactive session adds `tests/test_lllayer_repl.py` (53 tests): the routed session with the
topology banner, the `/routes` and `/nodes` listings, the refusal that suggests the closest declared
name, the runtime `/format` switch, the clean exit on end of stdin, the unknown command that keeps the
session serving, the help listing, the generic session without a topology, the missing topology refused
before the first sentence, the five `/reply` tests (the routed target envelope, its JSON shape, the
honest refusal without a route, the explicit node answered before any route, the usage error), the
five `/ask` tests (the usage error, the honest refusal on a topology that declares no gateway, the
real genesis answer `5/6` shown in-process, the optional language prefix answered end to end, and the
language-prefix parsing unit test), the nine default gateway tests of section 7.11 (the expression
extraction, the exact arithmetic, the marked approximation, the honest refusal, the expression without
a value, the SMT-LIB block checked by the built-in verifier, and the three REPL-level tests), the three
`/status` tests (the status without a topology, with a topology, and after an ask), the four answer
receipt tests of section 7.10 (the stable copyable block, the receipt on an answered ask, the receipt
in JSON format, and the receipt on a refusal), the eight history tests (the record-and-export unit, the
history empty at first, the listing of routes and asks, `/again` replaying a route, `/again` replaying
an ask, `/again` with nothing to repeat, the JSON Lines export and its usage error), the five micro-UX
tests (the completion stems, the closest-command hint, the unknown command that suggests the closest
one, the plain hint when none is near, and the help examples), and the two gate
tests: piped stdin without
`--interactive` never opens the REPL, and `--one-shot` keeps the classic query behaviour.

The daemon adds `tests/test_lllayer_daemon.py` (16 tests): the listen address parse that accepts
`HOST:PORT` and bracketed IPv6 literals and refuses everything else, the loopback judgement that counts
only what is provably local, the capability parse that always keeps `route`, the start-up refusals (the
bad address, the unknown capability, the flags that never combine, the network bind without a token),
the two session unit tests (route and ask without a topology, route with a topology and the answer to
the target node), and the nine listener tests driven against real spawned daemons over real sockets:
the handshake-ping-bye-shutdown cycle that ends with exit code 0, the route and ask over a socket, the
topology session that declares itself in the hello, the foreign protocol refused at the handshake, the
token flow (absent, wrong and right), the malformed requests that keep the session usable, the
capability gate that refuses what `--allow` did not name, and the idle sweep.

The in-process gateway bridge adds `tests/test_gateway_bridge.py` (11 tests, one of them `slow`): ten
fast tests drive a fake bundle built in a temporary folder that carries the capability contract and
nothing else — discovery by capability, the walk that anchors at the topology folder when the declared
executable resolves nowhere, the two honest discovery refusals, the direct ask answered
in-process through the adapter tool, the `--in-process` adapter that prefers the tool and forwards the
language, the foreign outcome shape that falls back to the bundled subprocess ask, the stratum path that
is never inlined, inline off keeping every ask the subprocess, and the pipeline outcome returned whole —
plus one slow golden test on the real bundle: an in-process ask and the bundled subprocess ask return the
same `status`, `assurance`, `answer_text` and `problem` for the same sentence.

The hardware track adds two suites and one helper. `tests/asic_reference_model.py` is not a test file:
it is an independent model of the chip, with its own dot product, its own `GF(2^8)` arithmetic over
`0x11D`, its own shunting-yard parser and mask evaluator for the clause DSL, and its own RV32E
emulator. It never imports the generator, which is what makes the cross-check non-circular.
`tests/test_asic_compiler.py` (17 tests) evaluates the generated wire netlist with a small interpreter
and compares it with that plain dot product; recomputes all 1020 automaton arms with field arithmetic
and checks the alphabet against the grammar artifact and the single default arm; derives each clause
lane word three ways, through the model masks, through the generator parser and through the generated
netlist text, for all 256 input bytes, and proves the network is latch free and that the depth quoted
in the configuration equals the depth of the generated wire dependency graph; recomputes every column
of all 304 golden vector rows without the generator; regenerates into a scratch directory and requires
byte-identical output plus a passing `--check`; recomputes the manifest digests over the raw bytes on
disk; checks the self test memory against the engines; checks that the literals baked into the
testbench and into the C++ harness equal the memory file and that the 400 cycle harness budget covers
the run, 89 cycles in the emulator and 91 as the harness itself measures, and that the row count the
testbench states equals the number of data lines in the vector file; checks that the harness touches
only declared top level ports and that the
debug group lives inside `LL_DEBUG_PORTS`; reconciles the port list, the bit counts, the datasheet pin
table and all 37 lines of the pin order plan; reconciles the SDC and the OpenLane configuration with
`asic_chip/config.json`; recomputes every quantitative claim of the datasheet including the switching
activity over the 303 transitions of the vector file and the three artifact digests it quotes; enforces
the ASCII, English and LF policy over the whole `asic_chip/` tree; and locks the `select ? set : clear`
semantics of `MUX` after a wrong mask identity in the reference model was caught by the cross-check.
`tests/test_asic_core_firmware.py` (6 tests) checks that the instruction ROM is complete and matches
the configuration, that every executed encoding is inside the documented subset, that the illegal
encoding is the documented `x16` probe, that the emulated run reproduces every entry of
`asic_chip/sim/core_self_test.mem`, that the run fits the harness cycle budget, and that data memory
readback matches the model.

---

## 5. Distributed Multi-Instance Orchestrator (RFC LingoLOGOS-MULTI-ORCH-v1)

### 5.1 Mathematical and Formal Formulation

The communication network is formalized as a directed graph:

$$G = (V, E)$$

where:
- $V = \{v_1, v_2, \dots, v_n\}$ is the finite set of autonomous node instances, each identified by an arbitrary identifier string (e.g., `agente_alfa`, `agente_beta`, `arbitro_logico`).
- $E \subseteq V \times V$ represents the directed routing relations declared in the adjacency matrix `routingMatrix`. A transmission from node $u$ to node $v$ is admissible if and only if:

$$(u, v) \in E$$

If a node $u$ attempts to route an envelope to a recipient $w \notin \{v \in V \mid (u, v) \in E\}$, the centralized message broker intercepts the payload and aborts with a `RoutingError`.

### 5.2 Volatile State and Temporal Invariants

Time in the multi-instance network is modeled as a strictly discrete, volatile tick counter:

$$\tau_k = k, \quad k \in \{1, 2, \dots, \text{maxTurns}\}$$

- **Zero Timestamp Persistence Invariant**: Envelopes and request payloads are forbidden from persisting fixed wall-clock timestamps (`created_at`, `timestamp`). All temporal context is propagated exclusively through volatile state variables:

$$\mathcal{S}_{\text{volatile}}^{(k)} = \langle \tau_k, \dots \rangle$$

- **Isolation Invariant**: Each node $v_i \in V$ runs as an isolated OS process via the CLI interface `lllayer`. No node implementation code is imported as an in-process module. Inter-process communication is performed strictly over standard I/O streams using JSON-encoded envelopes. The runner builds the environment of the node process explicitly and prepends the absolute folder that holds the `lingologos_orchestrator` package to `PYTHONPATH`: the node runs in its own working directory, where a relative entry inherited from the caller would not resolve, and a value the caller already had is kept behind that entry so an installed deployment is unaffected.

### 5.3 Formal SMT Verification with Z3

For each transmission turn $k$ from node $u$ to node $v$, the orchestrator gathers:
1. Node ontology declarations and axioms $\mathcal{O}_u$ from `datasets/{u}/ontology.smt2`.
2. SMT declarations $\mathcal{D}_k$ and assertions $\mathcal{A}_k$ from the message envelope `smtConstraints`.

The combined theory is evaluated under the Z3 SMT solver:

$$\mathcal{T}_k = \mathcal{O}_u \cup \mathcal{D}_k \cup \mathcal{A}_k$$

Before submission to Z3, symbol declarations in $\mathcal{D}_k$ are deduplicated against sort and function signatures in $\mathcal{O}_u$ to prevent re-declaration errors. The satisfiability verdict is computed:

$$\mathrm{Check}(\mathcal{T}_k) \in \{\mathrm{sat}, \mathrm{unsat}, \mathrm{unknown}\}$$

### 5.4 Termination Invariants

The orchestrator evaluates termination condition $\mathcal{C}$ at each turn $k$:

- **UNSAT Breaker**: If $\mathrm{Check}(\mathcal{T}_k) = \mathrm{unsat}$ and $\mathcal{C} \in \{\text{UNSAT\_BREAKER}, \text{Z3\_SAT\_CONVERGENCE\_OR\_UNSAT\_BREAKER}\}$, execution aborts immediately to prevent propagation of contradictory or safety-violating state transitions.
- **SAT Convergence**: If $\mathrm{Check}(\mathcal{T}_k) = \mathrm{sat}$ continuously across all active edges $|E|$, consensus is certified and the session terminates successfully with `SAT_CONVERGENCE`.
- **Turn Bound Exhaustion**: If $k = \text{maxTurns}$ is reached without convergence or breaker trip, the session halts with `MAX_TURNS_REACHED`. Whether this halt reports success depends on the declared policy: a convergence-armed policy that exhausts its budget never converged and reports failure, while a pipeline policy that completes its budget has run the execution it declared and reports success.
- **Termination taxonomy**: the reasons are the members of the `TerminationCondition` enum of `schema.py` (`SAT_CONVERGENCE`, `UNSAT_BREAKER`, `Z3_SAT_CONVERGENCE_OR_UNSAT_BREAKER`, `MAX_TURNS`, `FIXED_PIPELINE`). The enum is total for every shipped topology: the genesis gateway topology declares `FIXED_PIPELINE`, the policy that runs a fixed pipeline of nodes to the end of its turn budget. The orchestrator arms the breaker and the convergence check from the enum member instead of a substring test, and `TerminationCondition.parse` keeps a legacy substring fallback so an older reason string still resolves.
- **Honest verdict**: `ExecutionResult.success` is derived from the termination reason and the declared policy, never set by hand: `SAT_CONVERGENCE` always reports success, and `MAX_TURNS_REACHED` reports success only when the policy does not arm SAT convergence (a fixed pipeline or a plain `MAX_TURNS` policy completing the execution it declared). An UNSAT breaker trip, a budget exhausted under a convergence-armed policy, and an empty routing matrix therefore report failure, and the CLI maps the flag to `Verdict: PASS|FAIL` with exit code 0 or 1. Transcript, verdict line and process status cannot disagree.
- **Session Transcript**: the `ExecutionResult` of the session is serialized to `runtime_state/<sessionId>_transcript.json`. The transcript is a governance artifact and not an optional debug dump, so a failure to write it (missing folder, permission error, or a record that cannot be serialized) is reported on stderr and the session still returns its result: the verdict of the run has already been computed and must not be lost because an auxiliary file could not be produced.

### 5.5 Federated Infrastructure and Universal Transport Resolver

The orchestrator supports universal federation across heterogeneous execution environments. A
federated node adds four fields to the topology entry: `transport`, `remote_source`, `branch`,
`local_cache_path`, plus the `specs` folder holding `grammar.gf`, `ontology.smt2`, and
`seed_payload.json`.

1. **Local Transport (`local`)**: `local_cache_path` names the folder of the specification, resolved
   against `--workspace`, so the same configuration is valid from any working directory. Without the
   field the node falls back to `datasets/<node_id>/`.
2. **Git Transport (`git`)**: the cache folder, again anchored on the workspace and by convention
   `cache/nodes/<node_id>` (kept out of the index by `.gitignore`), is synchronized by Phase 01: a
   shallow clone `git clone --branch <branch> --depth 1 <remote_source> <cache>` on first use, an
   incremental `git -C <cache> pull origin <branch>` afterwards. The specification is then read from
   `<cache>/<specs.ontology>`. Because the synchronization runs inside `validate_static`, a node
   whose remote cannot be reached stops the session before a single turn is dispatched. Every git
   invocation is bounded by `GIT_TIMEOUT_SECONDS` (120 seconds), and every transport failure -- a
   timeout, a non zero exit of `git`, or a missing `git` executable -- is re-raised as
   `OrchestratorError` with an English message naming the remote, instead of leaking a raw
   `subprocess` traceback out of Phase 01. Transport safety is enforced before any git process is
   started: a declared source is accepted only when it is a plain local filesystem path or a URL
   whose scheme belongs to the allowlist `https://`, `ssh://`, `git://`, `file://`; the `name::`
   transport prefixes of the `ext::` family, values beginning with `-` or `!`, the ambiguous scp
   style `host:path` spelling, and any other scheme are refused outright with a `GitTransportError`
   naming the rejected form, because git reads them as instructions rather than as the location of
   a repository. The schema applies the same rule when the topology is parsed, so an unsafe value
   never reaches the resolver. Synchronizing a source that names a network host is opt-in: the
   shipped `topologies/federated_mesh.json` keeps its `https` source uncloned until the operator
   passes `--allow-remote` or sets the boolean `allow_remote_clones` key of the federation file to
   true, and a refused node reports the URL together with the switch it needs. Local paths and
   `file://` URLs are unaffected and stay available by default.
3. **HTTP Transport (`http`)**: the node is executed by `HttpNodeRunner`, which POSTs the input
   envelope to `endpoint_url` and parses the envelope of the response. When `auth_method` is
   `bearer_token` the request carries `Authorization: Bearer <token>`, and the token is read at
   Phase 02 from the environment variable named by `auth_token_env`; the token itself never appears
   in a topology file. A transport failure -- connection refused, an HTTP status outside the 2xx
   range, or a response body that is not valid JSON -- raises `OrchestratorError` and aborts the
   session. A reply that is valid JSON but violates the envelope schema keeps its
   `SchemaValidationError` type instead: the remote node broke the protocol, which is a different
   fault from an unreachable endpoint, and the session log reports the two cases differently.

`NodeResolver.resolve` turns those fields into absolute paths: `grammar_path`, `ontology_path`,
`seed_path`, and `node_dir`, the folder of the ontology that Phase 02 passes to the node process as
`--node-dir`. The folder is configurable, the file names are not, because the node CLI contract of
section 5.3 requires the three specification files to sit in one directory. The seed payload of a
federated node must declare `sender` equal to the node id; a consolidated macro node is the one
exception, since the seed of its representative is relabelled to the macro id.

Phase 02 keeps its node processes and its solver warm. A local node is no longer paid for with a
fresh interpreter per turn: `NodeProcessRunner` holds one resident process per node, speaking a
line delimited JSON protocol over its standard streams. The process announces the protocol version
in a handshake line before accepting any request, each turn is one request line answered by one
reply line, and a process that died between two turns is started again and the turn is retried
once, so the turn loop never observes the death. The resident process is also replaced by itself
when the specification files of the node change on disk, which the runner detects from a
fingerprint of the node folder, so an edited ontology is never served by a stale process. Shutdown
is deterministic: the runner asks the node to leave through the protocol, escalates to terminate
and then kill for a process that ignores the request, and releases the streams and its reader
threads; `close` and `atexit` keep a registry of live runners so no child outlives the session.

Not every node script speaks that protocol, and none has to: the node folders shipped by the
dataset tracks predate resident mode and implement the older contract of one request per process.
The runner detects them at start-up instead of refusing them. It starts the probe process with the
resident flag and waits `HANDSHAKE_GRACE_SECONDS` for the handshake line; a wrapper emits it as
soon as its interpreter is up, so the grace covers interpreter start-up only, never the work of a
turn. Silence, or a death before the handshake, switches the runner to the single shot contract for
that node: one short lived process per turn, the envelope written as JSON on stdin, stdin closed
so the node sees the end of its request, and the reply envelope parsed from the JSON object on
stdout. A non-zero exit or unparseable stdout becomes a `ProcessExecutionError` with the captured
streams. The decision is cached per command line, because a track topology runs one launcher for
every node of its folder, so one probe settles the whole session. A process that announces a
different protocol version is a genuine mismatch and stays a `NodeHandshakeError`; only silence
falls back.
The Z3 verifier reuses one solver per ontology session instead of rebuilding every assertion of
the theory on each turn, refreshing only the per turn assertions of section 5.3; a reused session
reports the verdicts the from scratch path reports, including the broken ontology error, and the
reuse is one constructor switch (`reuse_sessions`) that tests compare against the from scratch
path. `HttpNodeRunner` holds no local process, so closing it only marks it closed.

### 5.6 Infinite Node Scalability ($N \to \infty$)

To scale beyond static $N$-node configurations:
- **Event-Driven Message Bus (`EventBus`)**: the turn loop publishes the output envelope of every
  executed turn on the topic `channel/<sender>/<recipient>`, so a streaming subscriber observes the
  dialogue without being a routing endpoint. A subscriber on `*` receives every envelope, and
  `get_history()` returns exactly one envelope per executed turn. Delivery is isolated: the
  publisher snapshots the handler list under the lock and runs every handler under its own
  exception guard, so a subscriber that raises neither stops the other subscribers nor the turn
  loop; the fault is printed to stderr and the bus keeps running.
- **Dynamic Node Spawner**: planned, not shipped. The scaffolding that would emit the metadata of a
  sub-agent (`spawn_sub_node`: generated node id, role, transport, parent id, task, and
  specification folder) never entered the session lifecycle, so it is not part of the production
  package; the reference scaffolding lives in `tests/test_federation.py`, marked as
  planned-not-shipped. The orchestrator does not spawn a node in the middle of a running session.
- **Centralized SMT Solver Pool (`SMTSolverPool`)**: Phase 01 queues one `SolverTask` per node
  ontology and dispatches them through `verify_batch`, so the ontology precheck of $N$ nodes runs on
  the pooled workers instead of sequentially. Each worker binds its verifier to a dedicated
  `z3.Context()` and hands the solver the `timeout_ms` budget declared on the task (10000 ms by
  default): the implicit Z3 main context is shared process wide and is not safe to parse into
  from several threads at once, which the isolation avoids, and the budget keeps a pathological
  assertion set from holding a worker -- and therefore a session turn -- forever, since the node
  process timeout of section 5.3 only protects nodes that run as separate processes. A bounded
  search that does not finish reports `unknown`, never a wrong verdict. `run_session` shuts the
  pool down in a `finally` block, so the worker threads never outlive the session.

### 5.7 Model Consolidation

The `ModelConsolidator` contracts complex $N$-node federated or multi-agent topologies. Every node is
mapped by the role classifier $\mu$ to a functional category, searching the role text for the
validator, opponent, and proponent keyword families and defaulting to proponent:
$\mu(v) \in \{\text{proponent}, \text{opponent}, \text{validator}\}$.

- **Triad Consolidation**: collapses $N$ nodes into the macro-nodes
  `macro_proponent`, `macro_opponent`, and `macro_validator`, with the projected edge set
  $E_M = \{(\mu(u), \mu(v)) : (u, v) \in E,\ \mu(u) \neq \mu(v))\}$. A category with no member is
  dropped, which degenerates the contraction to a dyad, and when the projection leaves no edge at all
  the surviving macro-nodes are wired into a cycle so the session still has a dialogue to run. Each
  macro node records a representative $r(m)$, the first physical node of its category, and runs on
  the specification folder of that node, so `--consolidate triad` needs no dataset of its own and
  stays end to end executable on any topology whose nodes have datasets.
- **Unified Consolidation**: collapses the entire topology into a single unified local execution
  macro-engine (`unified_macro_engine`). A single engine has no peer to exchange a turn with, so the
  projected routing matrix is empty and a session over it terminates immediately with
  `EMPTY_ROUTING_MATRIX`. Unified mode is the contraction used to inspect the compressed model, while
  triad mode is the consolidation that actually runs a dialogue.

---

## 6. Edge-NSAC Dynamic Board Topology (Single-Chip vs Multi-Chip)

The hardware infrastructure and routing architecture configure the computation topology dynamically, preserving and extending the neuro-symbolic engine (RTL synthesis, Z3 SMT solver, and GF grammar verification) to multi-dataset processing via partitioning, dynamic loading, and parallel mapping.

### 6.1 Operational Modes
- **Single-Chip / Single-Dataset (Standalone Mode)**:
  - External SerDes and high-speed transceivers are placed into low-power clock gating.
  - Internal loopback routes `tx_local` directly to `rx_local`.
  - The node executes SMT validation and GF syntax pipelines locally on the primary dataset.
- **Multi-Chip / Multi-Dataset (Distributed Mode)**:
  - An array of $N$ interconnected chips processes partitioned or parallel dataset shards.
  - Each chip acquires physical identity from hardware strapping pins `HARDWARE_NODE_ID[3:0]`.
  - Compute roles are allocated dynamically (e.g., Agente Alfa proponent, Agente Beta opponent, Arbitro Logico validator).

### 6.2 Hardware Router Module: `lingologos_topology_router.sv`
The switch of each die lives in `asic_chip/rtl/core/lingologos_topology_router.sv`: one
instance per die, a registered single hop switch, configured by four of the five fields of
`TOPOLOGY_CTRL` as those fields are decoded by the control and status layer.

```systemverilog
module lingologos_topology_router #(
    parameter int unsigned NODE_ID_WIDTH = 4,
    parameter int unsigned DATA_WIDTH    = 64,
    parameter int unsigned MAX_NODES     = 1 << NODE_ID_WIDTH
)(
    input  logic                                   clk,
    input  logic                                   rst_n,
    // Fields of TOPOLOGY_CTRL.
    input  logic                                   standalone,
    input  logic [NODE_ID_WIDTH-1:0]               node_id,
    input  logic [3:0]                             total_nodes,
    input  logic [MAX_NODES-1:0]                   routing_mask,
    // Injection and receive ports of the local core, valid and ready on both.
    input  logic                                   tx_valid,
    output logic                                   tx_ready,
    input  logic [NODE_ID_WIDTH-1:0]               tx_dest,
    input  logic [DATA_WIDTH-1:0]                  tx_data,
    output logic                                   rx_valid,
    output logic [DATA_WIDTH-1:0]                  rx_data,
    input  logic                                   rx_ready,
    // One channel per node id of the board, wired point to point by the board wrapper.
    output logic [MAX_NODES-1:0]                   link_tx_valid,
    input  logic [MAX_NODES-1:0]                   link_tx_ready,
    output logic [MAX_NODES-1:0][NODE_ID_WIDTH-1:0] link_tx_dest,
    output logic [MAX_NODES-1:0][DATA_WIDTH-1:0]    link_tx_data,
    input  logic [MAX_NODES-1:0]                   link_rx_valid,
    input  logic [MAX_NODES-1:0][NODE_ID_WIDTH-1:0] link_rx_dest,
    input  logic [MAX_NODES-1:0][DATA_WIDTH-1:0]    link_rx_data,
    output logic [MAX_NODES-1:0]                   link_rx_ready,
    output logic                                   routing_error
);
...
```

Four decisions are worth stating, because they are what the module does not do:

- **One hop, no relay.** `ROUTING_MASK` is a set of direct neighbours, not a path table, and
  16 bits cannot carry one. A frame whose destination is not named by the mask is refused by
  the injection port of the die that injected it, and the die reports it with one cycle pulse
  on `routing_error`. This is only sound when every destination a die can be asked to reach
  is wired to it directly, which is the case for the board `config/topology.json` declares;
  `tests/test_topology_router.py::test_every_link_the_config_declares_is_a_direct_channel_of_the_switch`
  reads the routing matrix and the negotiated masks and fails if a declared link ever stops
  being a direct channel, so a board that would need a relay cannot be introduced without
  turning that gate red.
- **A mask bit and a channel index are the same thing.** Channel $i$ of a die is the wire to
  node $i$, and the destination of a frame travels with the frame, so a link carries no
  protocol state and a board wrapper is only a wire between identically configured dies.
- **Loopback is a mode, not a mode of the mask.** With `STANDALONE` set, or with
  `TOTAL_NODES` at one, an injected frame goes to the local receive register and no link
  channel moves, whatever the destination field says.
- **`DATASET_ID` is deliberately absent from this module.** It selects the corpus shard the
  firmware of the die loads; it never reaches a datapath, and giving it a wire in the switch
  would suggest the fabric can act on a shard number.

The path from the injection port to `rx_valid` is two clock cycles when the way is free. The
fabric buffers four frames in front of a stalled destination (the receive register of the
destination die, the capture register of the channel, the send register of the source die,
the injection stage of the source die) and only the fifth frame is refused by the injection
port, which is back pressure rather than an imaginary always ready port.

What has been done to this module and what has not: it lints clean under `-Wall` and it is
simulated, in the container, through `make -f asic_chip/Makefile lint-topology` and
`make -f asic_chip/Makefile sim-topology`, whose bench drives four dies over the six wires of
the declared board and reports `FINAL VERDICT: PASS` over 42 assertions (section 2.4 of
`asic_chip/doc/verification_report.md`). It is not instantiated in `lingologos_top.sv` and it
appears in the `VERILOG_FILES` list of neither OpenLane config, so it has never been
synthesized, placed or routed: no timing, no area and no power number in this tree describes
it. `tests/test_topology_router.py::test_the_switch_is_linted_and_simulated_but_not_synthesized`
locks that boundary in both directions.


### 6.3 CSR Control Register: `TOPOLOGY_CTRL`
The 32-bit `TOPOLOGY_CTRL` register controls the router and dataset routing configuration:

| Bit Range | Field Name | Access | Description |
| :--- | :--- | :--- | :--- |
| **0** | `STANDALONE` | R/W | **1:** Internal loopback; **0:** External inter-chip mesh links. |
| **4:1** | `NODE_ID` | R | Physical node identifier read from strapping pins. |
| **8:5** | `TOTAL_NODES` | R/W | Total chips detected on board (1 for standalone, N for cluster). |
| **15:9** | `DATASET_ID` | R/W | Logical dataset shard index assigned to this chip. |
| **31:16** | `ROUTING_MASK` | R/W | Forwarding mask for adjacent nodes. |

The register exists today as a definition and a packer in `src/lingologos_orchestrator/topology_ctrl.py`,
which the orchestrator packs and hands to each `lllayer` process through
`--topology-ctrl-reg`, and as four decoded inputs of the switch described above. There is no
control and status block in `asic_chip/rtl/top/lingologos_top.sv` that holds these bits and no
strapping pin that carries `NODE_ID`, so the field layout is a contract between the software
and the switch, not a memory mapped register of the chip that was placed and routed.
`tests/test_topology_router.py::test_switch_is_sized_by_the_register_it_is_wired_to` compares
the widths of the two sides, which is where a silent disagreement would start.

### 6.4 Software Auto-Discovery and Handshake Flow (`lllayer`)
When `lllayer` initialises on a node:
1. **Strapping Read**: Obtains `NODE_ID` from hardware pins.
2. **Board Network Probing**: Sends probing packets over external links.
   - **Timeout (0 peers)**: Fallback to Standalone Mode (`TOPOLOGY_CTRL.STANDALONE = 1`, `DATASET_ID = 0`, local autonomous validation).
   - **Responses from $N-1$ peers**: Multi-Chip Mode (`TOPOLOGY_CTRL.STANDALONE = 0`, `TOTAL_NODES = N`, partition dataset shards across `DATASET_ID`, assign distributed roles).

### 6.5 Developer Environment Automation: PowerShell & WSL Bridge
The script `Activate.ps1` (`.venv-train/Scripts/Activate.ps1` and `scripts/Activate.ps1`) establishes an idempotent bridge from Windows PowerShell into the WSL Ubuntu environment:
1. Converts the Windows project path to WSL format via `wslpath -u`.
2. Checks for and idempotently creates `.venv-wsl` if missing.
3. Activates `.venv-wsl` and installs Python dependencies from `requirements.txt`.
4. Launches an interactive bash login shell ready for `lllayer` and Verilator execution.

---

## 7. In-Memory Constrained Decoding and AST Pruning Engine (`lllayer`)

### 7.1 Mathematical Formulation of Constrained Autoregressive Decoding

Let $\mathcal{V}$ be the vocabulary with cardinality $|\mathcal{V}| = N$. At each autoregressive step $t$, the runner model computes scoring function $\mathbf{z}_t = f_\theta(y_{<t}) \in \mathbb{R}^N$.

Given abstract typed formal grammar $\mathcal{G} = (\Sigma, N, S, P, \mathcal{T})$, the incremental runtime maintains state $s_t \in \mathcal{S}$ with deterministic transition function:

$$\delta: \mathcal{S} \times \mathcal{V} \to \mathcal{S} \cup \{\bot\}$$

where $\bot$ indicates an invalid transition that violates formal grammar $\mathcal{G}$ or logical constraints $C_{\text{SMT}}$ evaluated on Z3.

### 7.2 Zero-Copy In-Memory Vector Masking ($\mathcal{O}(1)$ Allocation)

The set of admitted tokens at state $s_t$ is:

$$\mathcal{A}(s_t) = \{ v \in \mathcal{V} \mid \delta(s_t, v) \neq \bot \}$$

Volatile masking vector $\mathbf{m}_t \in \mathbb{R}^N$ allocated in RAM:

$$m_{t,i} = \begin{cases} 0.0 & \text{if } i \in \mathcal{A}(s_t) \\ -\infty & \text{if } i \notin \mathcal{A}(s_t) \end{cases}$$

Logits transformation prior to Softmax is computed in-place via Hadamard addition:

$$\mathbf{\hat{z}}_t = \mathbf{z}_t + \mathbf{m}_t$$

$$\lim_{m_{t,i} \to -\infty} P(y_t = i \mid y_{<t}, s_t) = \frac{\exp(z_{t,i} + m_{t,i})}{\sum_{j=1}^N \exp(z_{t,j} + m_{t,j})} = 0, \quad \forall i \notin \mathcal{A}(s_t)$$

### 7.3 Deterministic AST Tree Pruning Operator

Given an AST $T_A = (V_A, E_A)$, deterministic synthesis $T_B = \pi(T_A)$ applies projection operator $\pi$:

$$\pi(v) = \begin{cases} v & \text{if } \mathrm{Type}(v) \in \mathcal{T}_{\text{essential}} \\ \emptyset & \text{if } \mathrm{Type}(v) \in \mathcal{T}_{\text{ancillary}} \end{cases}$$

When encountering a node whose semantic salience is not essential (such as `OPTIONAL_MODIFIER`), the engine transitions into terminal closing state $\mathcal{S}_{\text{terminal\_closing}}$, masking all tokens except closing parenthesization tokens.

### 7.4 C-FFI Native Accelerator and Pure Vector Fallback

- **C-FFI Kernel (`src/lingologos_orchestrator/native/masker.cpp`)**: Exports `masker_init`, `masker_update_allowed`, `masker_apply_in_place`, and `masker_free`. Reuses contiguous RAM float buffer across steps with zero allocations inside the loop.
- **Python Bridge (`src/lingologos_orchestrator/lllayer_masker.py`)**: `NativeASTLogitsProcessor` manages C pointers, zero-copy contiguous numpy array pass-through, and graceful fallback to numpy in memory.
- **Incremental Engine (`src/lingologos_orchestrator/lllayer_engine.py`)**: `IncrementalASTEngine` drives step-by-step decoding, AST stack tracking, and subtree pruning triggers.
- **Routing Core (`src/lingologos_orchestrator/lllayer_text.py`)**: `route_text` selects the grammar source (built-in alphabet, declared topology, trained package), scores the tokens the sentence actually mentions, decodes under the mask, and verifies the result. `route_topology_edge` is the same topology route with the endpoints taken from the caller instead of from the sentence. Section 7.8 states the invariants.
- **CLI Flag (`lllayer`)**: `--constrained-decoding` activates the in-memory AST-guided logits masker for node execution. `--data` and `--data-file` activate the text query path of section 7.8, `--route SOURCE TARGET` rides a declared edge without naming it in the sentence, and `--show-topology` prints the declared binding. `--node-id` is mandatory in turn mode only. `--interactive` forces the interactive query REPL of section 7.9 even from a pipe, and `--one-shot` forbids it: on a terminal the REPL is the default, and piped stdin never reaches it.

### 7.5 Host Support for the Masking Kernel

The masking layer runs on Linux and on Windows, and the selection between the two kernels never
goes through a shell:

- `library_filename(os_name, sys_platform)` maps the host to the shared object name of the kernel:
  `masker.dll` on Windows, `libmasker.dylib` on macOS, `libmasker.so` on every other POSIX system.
  `native_library_path()` resolves that name inside `src/lingologos_orchestrator/native/`.
- `compiler_candidates()` collects GCC compatible compilers with `shutil.which`, preferring `c++`,
  `g++`, and `clang++`, and additionally the `x86_64-w64-mingw32-g++` and `aarch64-w64-mingw32-g++`
  triplets on Windows. No shell is spawned and no external probe utility is invoked, so the lookup is
  valid in PowerShell and in CMD exactly as in bash.
- `build_command()` produces the single GCC flavored invocation
  `-O3 -shared -fPIC -std=c++17 <source> -o <target>`, and the compiler output is captured to
  `DEVNULL` instead of being inherited, because the orchestrator parses node stdout as JSON and the
  node stderr must stay empty.
- `find_or_build_native_library()` returns the located or freshly compiled kernel, or `None`. Returning
  `None` is a supported outcome rather than an error: `NativeASTLogitsProcessor` then keeps the
  persistent numpy buffer and applies the identical mask.
- `LINGOLOGOS_DISABLE_NATIVE_KERNEL=1` forces the numpy branch on any host. Deployments use it to
  suppress the on-the-fly compilation, and the parity tests use it to pin the two branches.
- MSVC `cl` is not a candidate, because the invocation above is GCC flavored. Windows acceleration
  therefore needs MinGW-w64 `g++` or LLVM `clang++`; without one the numpy branch runs and the decoded
  output does not change.

| Host | Kernel actually used | Evidence measured on this checkout |
| --- | --- | --- |
| WSL Ubuntu, `c++` and `g++` present | compiled `libmasker.so` | `is_native` is `True`; over `(2.0, 1.0, 5.0, 3.0, 4.0)` with admitted set `{1, 3}` the mask yields `[-inf, 1.0, -inf, 3.0, -inf]`; the masker test file runs `12 passed` |
| Windows PowerShell, no C++ compiler installed | numpy buffer | `is_native` is `False`; the same mask vector is produced; masker file `11 passed, 1 skipped`; whole suite `243 passed, 1 skipped`, zero failures |
| Windows with MinGW-w64 or LLVM clang | `masker.dll` | Expected by symmetry with the Linux branch. Not exercised on this machine: no C++ compiler is installed on the Windows side, and the WSL distribution cannot take the sudo password needed to install a cross toolchain |

Both branches satisfy the same equivalence gate of section 7.2: `test_native_kernel_matches_numpy_reference`
compares the C kernel against the numpy buffer over six admission sets on a 64 wide vocabulary and
requires `np.array_equal`, and `test_reference_decoding_is_identical_on_both_kernels` requires the
decoded AST to be identical whichever branch decoded it. Generated binaries stay untracked, because
`.gitignore` lists `*.so`, `*.dylib`, and `*.dll` in agreement with the zero binary rule of `AGENTS.md`.

### 7.6 Cross-Platform Test Contract

`tests/test_lllayer_masker.py` must be green on both hosts, and its assertions are written so that
they are:

- `test_library_filename_matches_every_supported_host` pins the three names and checks that the host
  executing the test receives exactly the file name its loader can open.
- `test_compiler_lookup_stays_free_of_posix_shell_probes` is the regression gate for the previous
  implementation, which shelled out to `which(1)` with a redirection onto the POSIX null device. That
  probe always failed on Windows and wrote two error lines onto stderr, which a node protocol must
  never emit. The gate rejects those constructs in the module source and asserts that every resolved
  candidate is a real file.
- `test_lllayer_cli_constrained_decoding_flag` mirrors `NodeProcessRunner._child_environment`: it
  prepends the absolute folder holding the package to `PYTHONPATH` for the child interpreter and pins
  `cwd` to the checkout root, so the relative `datasets/agente_alfa` path resolves from any starting
  directory. It also asserts that the child stderr is empty. The earlier version relied on the pytest
  `pythonpath = ["src", "."]` ini option, which pytest injects into its own process only, so the child
  aborted with `ModuleNotFoundError` on every platform.
- `test_environment_switch_selects_the_numpy_branch` validates the documented switch on any host.
- The only conditional test is the native versus numpy comparison, which reports an explicit skip
  reason naming the compilers it searched for. Everything else runs identically on both platforms.

Recorded status: Windows host `243 passed, 1 skipped, 0 failed`. Linux, checked inside WSL Ubuntu with
a temporary environment holding `numpy`, `pytest`, `z3-solver`, and `httpx`: masker test file
`12 passed`, including the native comparison that skips on Windows. The `.venv-wsl` environment stored
in the checkout still holds no installed dependencies, so a Linux session run needs the setup command
of section 6 that installs `requirements.txt`.

### 7.7 Integration Boundary of the Introduced Engine

The current engine is a reference harness rather than the production decoding path, and the boundary
matters when the flag is evaluated against topologies and datasets.

- **Fixed reference grammar**: `run_constrained_ast_decoding(incoming_ast)`
  is now a thin call into `route_text(incoming_ast, grammar="generic")` of section 7.8, which builds
  the same hard-coded eight token micro-grammar (`ROOT`, `(`, `Transition`, `StateA`, `StateB`, `)`,
  `END`, `MODIFIER`). The incoming AST reaches `run_session` as `prompt` and is never consumed, and
  the node folder (`grammar.gf`, `ontology.smt2`, `seed_payload.json`) is never read. Measured on the
  three shipped datasets, the payload AST is the same string
  `( Transition StateA StateB ) (Node <node_id>)` for `agente_alfa`, `agente_beta`, and
  `arbitro_logico`, regardless of the AST carried by the envelope: the helper returns the tree and the
  reply builder of `generate_node_response` appends the `(Node <node_id>)` suffix.
- **Pruning stays dormant through the CLI**: `MockRunnerModel.get_logits` returns a constant vector
  and `sample` takes the greedy argmax, so at `NODE_TRANS` the lower indexed essential token wins over
  `MODIFIER` and the ancillary projection $\pi$ of section 7.3 is never triggered. Only the dedicated
  unit test, which restricts `NODE_TRANS` to the modifier token, exercises that branch.
- **Dataset turn payloads bypass the masker**: a folder holding `turn_<n>_payload.json`
  short-circuits `generate_node_response` before the masking branch, so recorded payloads take
  precedence over constrained decoding. No such file ships under `datasets/` today.
- **Topology handling is unaffected**: the flag changes only the payload content. `topologyCtrl` and
  `datasetId` are still attached after generation, verified with
  `--hardware-node-id 3 --probe-peers 2 --dataset-id 1`, which yields
  `standalone=0`, `node_id=3`, `total_nodes=3`, `dataset_id=1`, `raw_hex=0x00000266`.
- **Multi-node sessions cannot activate it**: `NodeProcessRunner.execute_turn` composes the fixed
  flag list `--node-id`, `--role`, `--node-dir`, `--hardware-node-id`, `--probe-peers`,
  `--dataset-id`, plus optional `--topology-ctrl-reg`, with no pass-through, and the orchestrator CLI
  exposes no equivalent switch. A session over `config/topology.json` completes with
  `Termination reason: SAT_CONVERGENCE`, `Verdict: PASS`, and no turn of the transcript carries the
  constrained decoding payload, so `--constrained-decoding` is currently an isolated single-node
  capability.
- **Masking stacks are folded on the dataset route**: grammar driven masking for the learned model
  lives in `src/neuro_symbolic/masking.py` through `AlgebraMask` and `TokenStreamMask`, which walk the
  bracket algebra over the tokenizer ids. `DatasetGrammarRouter` of section 7.8 asks
  `TokenStreamMask.allowed_next_ids(prefix)` for the admitted ids at each step and passes that set to
  `NativeASTLogitsProcessor.update_mask_from_ast_state`, so the algebra automaton now drives the same
  zero copy kernel of section 7.2 instead of a parallel mechanism. `TokenStreamMask` decodes
  incrementally: it caches the automaton cursor of each growing prefix and steps a copy of the
  state over the appended tokens only, with identity and content validation and a full replay
  fallback on any mismatch, so routing a long sentence never re-walks the whole prefix at every
  step. The turn path described above still runs its own eight token alphabet, and that is the
  smaller surface a future change is expected to replace.

### 7.8 Text Routing: One Sentence In, One Validated Tree Out (`--data`)

Until this section the node only answered envelope turns, and no path accepted a sentence. `--data
TEXT` and `--data-file PATH` add a query mode: the sentence is routed to a grammar source, decoded
under the in-memory mask of section 7.2, and returned as a tree. The turn protocol is untouched, the
wrapper without those flags is byte for byte what it was, and the harness of section 7.7 is now one
call into the same core with `grammar="generic"`.

**Grammar sources.** `route_text(text, grammar, topology_config, model_package, dataset_root,
node_dir, device, max_steps)` in `src/lingologos_orchestrator/lllayer_text.py` owns the routing;
`lllayer.py` keeps only argument plumbing and envelope conversion.

| `--grammar` | alphabet | admissible set $\mathcal{A}(s_t)$ built from | prerequisites |
| :--- | :--- | :--- | :--- |
| `generic` | the eight token micro-grammar of section 7.7 | `SimpleASTGrammar` transitions of `lllayer_engine` | none |
| `topology` | `(`, `Transition`, the node ids of the topology, `MODIFIER`, `)` | `TopologyConfig` instances and its `routingMatrix` | `--topology-config` |
| `dataset` | the learned tokenizer of a release package | `TokenStreamMask` and `AlgebraMask` of `src/neuro_symbolic/masking.py` | a package holding `tokenizer.json`, `mask_spec.json`, and `model.safetensors` or `model.pt` |
| `auto` | first source that resolves: explicit `--model-package`, a package inside `--node-dir`, `--topology-config`, then `generic` | | default |

**Evidence scoring.** On the `generic` and `topology` routes the runner is a scoring function over the
sentence rather than a language model, because a declared symbol the sentence never mentions must not
be selectable. With $\Sigma_{\text{structure}}$ the structural tokens, $p_i$ the position of the first
mention of token $i$, $p_{\max}$ the largest such position and $u \geq 1$ the number of mentioned
symbols:

$$z_i = \begin{cases} 1.0 & i \in \Sigma_{\text{structure}} \\[4pt] 1 + \dfrac{p_{\max} - p_i}{u} & i \in \Sigma_{\text{mentioned}} \\[4pt] 0 & \text{otherwise} \end{cases}$$

The greedy argmax of $\mathbf{\hat{z}}_t = \mathbf{z}_t + \mathbf{m}_t$ never picks a declared symbol
absent from the sentence, and among mentioned symbols the earlier mention wins, which is what reads
"from X to Y" with X as the source. Mention matching uses `fold_text` (NFKD, combining marks dropped,
lowercase, non alphanumerics collapsed to spaces), so `agente_alfa`, `Agente Alfa` and `alfa` are the
same mention, in ASCII insensitive form.

**Routing matrix inside the mask.** For the topology grammar the transition relation is constructed
from the declared edges, so at the route state

$$\mathcal{A}(s_{\text{ROUTE}}) = \{ \mathrm{id}(n) \in \mathcal{V} \mid (s_{\text{source}}, n) \in E\}$$

with $E$ the routing matrix. An undeclared edge is not penalised, it is unrepresentable: no decoding
path reaches it, and the model cannot invent an endpoint.

**The four checks that close every route.** They run after decoding because the mask guarantees
well-formedness while grounding is a property of the scores, not of the automaton:

1. **Well-formedness**: `validate_parentheses` on the parenthesis algebra for `generic` and
   `topology`; `mask.validate_stream(symbols)` for `dataset`, the same oracle the `M` gates use.
2. **Grounding**: every non structural symbol of the tree has a mention in the folded sentence.
3. **Declaration**: on the `topology` route, every node symbol is a declared instance and the decoded
   pair is a declared edge.
4. **Refusal**: a violation raises `TextRoutingError`, the CLI prints one English line on stderr,
   exits with code 2, prints nothing on stdout, and the line lists the declared alternatives, so the
   caller can retry with a valid sentence instead of parsing an invented tree.

**Measured on this host** (CPU; the C kernel of section 7.4 is unavailable here, so the numpy
fallback of `is_native=False` runs):

```bash
export PYTHONPATH=src
python -m lingologos_orchestrator.lllayer --node-id agente_alfa --node-dir datasets/agente_alfa \
  --data "notifica l utente in caso di allarme urgente" --format tree
( Transition MODIFIER )

python -m lingologos_orchestrator.lllayer --node-id agente_alfa --node-dir datasets/agente_alfa \
  --topology-config config/topology.json \
  --data "passa da agente alfa ad arbitro logico" --format tree
( Transition agente_alfa arbitro_logico )
```

The `dataset` route (`--model-package` or `--dataset-root`) is the one a clean checkout cannot run as
it is: it needs a release package — a tokenizer, a mask specification and weights — under the package
folder, and no weights are published with this repository. The multilingual corpus it was trained on
lives outside the versioned tree, published as the dataset `tailot/lingologos-life`, and the route
runs against a package built locally from the engine modules of sections 1.6 to 1.9.

**Envelope compatibility.** In query mode stdin is read only when it is not a terminal, so an
interactive shell does not block. If an envelope arrives on stdin, the answer is an envelope:
`payload.naturalLanguage` carries the sentence, `payload.abstractSyntaxTree` the decoded tree,
`volatileState.grammarSource` the grammar name, and `volatileState.grammarRoute` the full evidence
dictionary (mentioned symbols with positions, candidate routes, the decoded route, package
statistics). `topologyCtrl` and `datasetId` propagate as before. `--format auto` picks `envelope`
when an envelope came in and a human readable report otherwise; `--format tree` prints the tree only,
which is the form meant for scripts. `--show-topology` prints the binding as JSON: session id,
declared nodes, the routing matrix as adjacency, and the `TOPOLOGY_CTRL` register of section 6.3.

**Riding a declared edge without naming it (`--route`).** The topology route of the table above asks
the sentence itself to name a source and a destination, which is the right rule for a natural sentence
and friction for a script that already knows the edge it wants. `--route SOURCE TARGET` together with
`--topology-config` and `--data` calls `route_topology_edge`, which takes both endpoints from the
command line: the grounding check of the four checks below is replaced by the caller, the declaration
check still applies (an unknown node or an undeclared edge raises `TextRoutingError` and lists the
declared routes), and the decoded tree must name exactly the requested pair. The evidence carries
`routeSource: "command line (--route)"`. `--route` without `--topology-config`, or with `--grammar`
neither `auto` nor `topology`, exits with code 2 and one English line on stderr.

**The honest fallback.** With `--grammar auto` the resolution order of the table ends in the generic
alphabet, and a query that passes `--model-package`, `--dataset-root`, `--node-dir` or
`--topology-config` but finds nothing usable there would decode silently through the built-in
alphabet. The fallback stays valid, but the CLI now prints one warning line on stderr naming the
built-in generic grammar, so the choice is never invisible. A query with no path flags keeps the
silent generic route, because there nothing was asked for.

`tests/test_lllayer_text_routing.py` locks all of this: the three routes, the two refusal messages,
mention order, the envelope round trip through `Envelope.from_dict`, and the fact that the turn path
still replies exactly as before when no `--data` flag is present.

**Which arguments query mode actually needs.** `--node-dir` stays mandatory in turn mode, because
`generate_node_response` reads `seed_payload.json` and any recorded `turn_<n>_payload.json` from that
folder. In query mode it is optional: the grammar source is a release package, a topology file, or the
alphabet built into the wrapper, so none of them needs a node folder. `--node-id` follows the same
rule: turn mode signs every envelope with it and the argument parser exits with code 2 without it,
while a query needs no identity at all and defaults the sender to `query` when an envelope answer is
requested. A missing `--node-dir` in turn mode exits with code 2 through the argument parser, before
any process work starts. `tests/test_lllayer_query_without_node_dir.py` (6 tests) locks both halves
of that rule: three queries with no folder at all, the envelope identity fields they still carry, the
refusal of a turn without a folder, and the fact that a `--data-file` written by a Windows editor
starts without its byte order mark, so the same sentence decodes to the same tree either way.

### 7.9 Interactive Query REPL: One Session, Many Sentences

The one-shot query of section 7.8 answers one sentence and exits. On a terminal that is friction for
whoever is exploring: `--topology-config`, `--grammar` and the sentence would be rewritten on every
line. `src/lingologos_orchestrator/lllayer_repl.py` adds an interactive session (`run_interactive_repl`)
that loads the chosen grammar once, keeps the process alive, and routes every sentence typed at the
prompt through the same `route_text` entry point the one-shot query uses. The REPL is a shell around
the router, never a second router: the mask of section 7.2, the four checks of section 7.8 and the
refusal rules are byte for byte the same, and no edge is ever inferred.

**The gate.** The session opens only when all of these hold: no `--serve`, no `--daemon` (section
7.12), no query flag (`--data`, `--data-file`, `--route`, `--show-topology`), no `--one-shot`, and either a real terminal
(`sys.stdin.isatty()`) or an explicit `--interactive`. Piped stdin is the orchestrator, the scripts and
CI, so `NodeProcessRunner`, the serve protocol and the turn path never see the REPL and keep the
classic behaviour untouched; `--one-shot` opts out explicitly from a terminal, and `--data` or
`--route` with their parameters still win over `--interactive`. The gate sits in `main()` before any
topology negotiation, and in REPL mode neither `--node-id` nor `--node-dir` is required.

**Session contract.** The banner names the requested grammar, the answer shape and, when
`--topology-config` loads, the session id with the node and route counts; a topology that does not
load is a start-up error (one English line on stderr, exit code 2) rather than a per-line one. When
no topology is declared the banner says `/ask` is served by the built-in default gateway (section
7.11). The
internal commands are `/help`, `/routes` (the declared edges, aligned), `/nodes` (the declared ids),
`/reply` (the envelope the target node answers with, below), `/ask` (the real answer of the gateway
bundle, section 7.10),
`/status` (what the session loaded and which gateway serves `/ask`),
`/history` (what this session routed and asked, in order), `/again` (repeat the last routed sentence
or asked question) and `/export PATH` (write the session history out as JSON Lines),
`/format tree|report|json` (the answer shape switches at runtime; `tree` is the REPL default),
`/pkg` (the package manager of the hub, below) and
`/esc`. End of stdin and Ctrl+C exit with code 0, the same rule as the serve protocol. The prompt is
printed only on a real terminal, so a scripted session that pipes its lines gets clean answer-only
output. A sentence goes to stderr as one `lllayer:` line when refused, and the session keeps serving.

**Suggestions instead of silence.** When a refusal happens inside a topology session, every word that
is not already a declared name is compared against the declared names and their matchable variants
with `difflib.get_close_matches` (standard library, cutoff 0.8, at most three hints), and the near
misses are printed as `lllayer: hint: did you mean <spelling> (<node id>)?` lines. The user retypes a
correct sentence instead of guessing which of ten node ids was meant.

**The node answers: `/reply`.** Routing shows where the sentence goes; `/reply` shows what the target
says. After a successful route the session keeps that sentence and its result, and `/reply` (with an
optional explicit node id) builds the incoming envelope from the routed sentence — sender the route
source, recipient the target, no SMT assertions — and hands it to `generate_node_response`, the same
function the turn mode and the resident serve mode call, so the answer is not a REPL invention. The
output is the answer envelope itself: `naturalLanguage`, `abstractSyntaxTree`, the recipient and the
verdict the node computed on the assertions that actually reached it. A free sentence carries no
assertions, so the honest verdict is `no_assertions`; the node never fabricates a SAT verdict nobody
ran. `/format json` emits the full envelope, `/reply <node_id>` names any node and, before any route,
the node answers an empty message from the session.

The response generator lives in `src/lingologos_orchestrator/node_reply.py` together with
`check_assertion_status`, `load_seed_payload`, `run_constrained_ast_decoding` and
`NO_ASSERTIONS_STATUS`, and `lllayer.py` re-exports all of them, so the turn path, the serve protocol
and the tests reach the same names as before. The module exists because `lllayer.py` imports the
REPL: keeping the generator inside the REPL would have closed the import cycle. Its `node_dir`
argument is optional — an abstract topology node with no dataset folder skips the pre-recorded turn
payload lookup and gets the deterministic answer.

**The session record: `/history`, `/again`, `/export`.** Every routed sentence and every asked question
is recorded in order, each as one flat entry: kind (`route` or `ask`), input (the sentence or the
question), the language of an ask, and a one-line result (the tree of a route, the answer of an ask or
its state when it carries none). `/history` shows the record, `/again` repeats the last entry by
rebuilding its input line and running the exact same code as typing it again, and `/export PATH` writes
the record out as JSON Lines, one object per line. The history lives in the session and is never
persisted on its own: keeping a session log is the user's to decide, and the tool only writes it when
asked to. The record lives in `src/lingologos_orchestrator/session_history.py`.

**The refusals teach.** The session's three small kindnesses. A mistyped command comes back with the
internal command it most likely meant — `difflib.get_close_matches` against the one command list,
cutoff 0.6, and a token far from every command keeps the plain `try /help` hint — so a typo costs one
retype instead of a look-up in the help. `/help` shows a block of generic examples under the command
list, so a first session sees the shape of the commands; no example names a dataset, a package or a
node. And Tab completes the commands on terminals whose host Python carries `readline`: the wiring is
guarded (`enable_command_completion` returns false when the module is missing or the build rejects the
binding), so a platform without it simply runs without completion, never the worse. The command list
itself is one tuple, `INTERNAL_COMMANDS`, from which the banner, the completion and the closest-command
hint all draw, so the three can never drift apart.

**The package manager: `/pkg`.** The session's other door is the hub. `/pkg` is the REPL face of
`src/lingologos_orchestrator/pkg_manager.py`, a module that fetches the published packages of the
project the way a package manager fetches them: `list`, `search`, `info`, `install`, `remove` and
`status`, plus the optional `--refresh` flag that reads the catalog past its cache. The catalog is
the repositories of the namespace (the `tailot` datasets by default, overridable with
`LINGOLOGOS_PKG_NAMESPACE`) whose names match the naming rule — `lingologos-*` or `*-stratum` — and
every installable package carries a `lingologos-pkg.json` manifest: `name`, `version`, `kind`
(`engine`, `stratum`, `topology` or `corpus`), an optional `disabled` flag, `deps`, `entry` and a
`smoke` list of commands run after the download with the folders of the declared dependencies on PYTHONPATH, so a dependency is simply a dependency. Installed packages live under
`~/.lllayer/datasets/<name>/` (the home moves with `LINGOLOGOS_PKG_HOME`), the catalog is cached for
an hour in `~/.lllayer/pkg-cache/catalog.json`, and a hub that cannot be reached is served from the
stale cache with an honest warning instead of a crash. The rules are strict: a package the publisher
disabled stays off `list` and an install that needs it is refused by name; dependencies resolve
transitively, arrive before the package that needs them, and a cycle is refused by naming the chain;
a repository outside the naming rule is listed nowhere yet installs by its exact name as a dependency
of a catalog package. The module is imported at the call, so a session that never installs anything
pays nothing for it, and the single HTTP seam (`_http_get`, over `httpx`, which the package already
carries) is what the tests replace with a fake hub. `tests/test_pkg_manager.py` (22 tests) locks all
of this without a network.

`tests/test_lllayer_repl.py` (53 tests) locks all of this, including the five `/reply` tests, the
`/ask` tests of section 7.10, the nine default gateway tests of section 7.11, the three `/status`
tests, the four answer receipt tests of section 7.10, the eight history tests of this section, the five
micro-UX tests, and the two gate tests that a piped envelope still answers as an envelope and that
`--one-shot` keeps the one-shot output.

### 7.10 The In-Process Gateway Bridge: `/ask`

Routing and `/reply` answer with the topology node's own envelope. `/ask` is the other half of a
session: it asks the *gateway bundle* a question and shows the answer its engines really computed — for
example `quanto fa 1/2 + 1/3` returns `5/6 (= 0.833333333333)` with the verdict the bundle reached. The
bridge lives in `src/lingologos_orchestrator/gateway_bridge.py` and answers one question without
launching a single process and without naming a single bundle.

**The optional language prefix.** `/ask [lang:] <question>` names the language the question travels in:
`/ask en: what is the square root of 625` is read with the English lexicon of the bundle and returns
`25`. The prefix is two or three letters and a colon; the code goes to the bridge, which already carried
a `lang` parameter to the bundle's `pipeline.run`, and from there to the readers. Without the prefix the
question travels in the gateway default (`it`), so every unprefixed ask keeps its old behaviour byte for
byte and every bundle that accepts `lang` keeps its contract. No list of varieties is hardcoded in
`src/`: a code the gateway does not read comes back as that bundle's own honest verdict, never as a
crash.

**Discovery by capability, never by name.** Nothing in `src/` hardcodes a dataset, a package or a domain.
The topology JSON declares the executables of its instances; the first one is resolved against the
topology folder, its parents and the working directory, and the walk looks at every folder from there up
(`MAX_ROOT_HOPS = 4`, a probe, not a crawl). At each folder every package that lives directly inside it
is probed against the capability contract `GATEWAY_CAPABILITY = ("pipeline.run", "agents.run_step",
"bridge.ask", "bridge.verdict_of", "bridge.ADAPTERS")`. The first package that carries the whole contract
is the gateway of this topology; when none does, `GatewayBridgeError` names the folder it walked up from
and the session keeps serving. When the executable resolves nowhere from those three places, the walk
anchors at the folder of the topology itself: a published package keeps the topology it was written
with, and the folder it arrives under can carry another name, but its gateway lives next to the
topology or above it, so an installed engine is discovered by capability like any other. When the
session declares no topology at all the walk never runs:
the built-in default gateway of section 7.11 serves `/ask` instead, and a topology that is declared but
whose discovery fails is still refused as before, never silently served by the fallback.

**The inline dispatcher.** With inline on (the default), `open()` wraps the bundle's `bridge.ask` for the
session. Every ask of the `direct` path first tries the in-process ways the adapter folder offers, in the
order the adapter `argv` suggests: an argv that carries `--in-process` means the bundle itself flags the
cheap path, so the adapter tool's `solve` callable goes first; otherwise the folder's package `pipeline.run`
is the quieter way and the tool is the second chance. Each candidate is resolved lazily and cached, and a
candidate that raises, returns a non-dict or a foreign shape is disabled for the session with a reason and
the next one is tried. The `stratum` path is never inlined: the strata read the sentence with their own
readers and their verdict shape is the business of their own bundles.

**The shape guard and the honest fallback.** An in-process outcome becomes a verdict only when it carries
the direct shape — a `final` dict with a `status` — and then it is mapped through the bundle's own
`verdict_of`, with `code = None` because no program ran. That mapping is what makes an in-process answer
and a subprocess answer carry the same shape, key for key. When no candidate can serve, the bundled
subprocess ask runs unchanged; the fallback is declared on stderr, never hidden. `--no-gateway-inline`
turns the whole thing off and every ask stays the bundled subprocess ask.

**Trade-offs, stated plainly.** An inline call has no timeout, because there is no program to kill: a hung
engine hangs the session and the honest way out is Ctrl+C. The delegation chains inside the bundles (a
domain asking another as a separate process) are the design of those bundles and stay exactly as the
subprocess ask leaves them, so "process-free" is the common case, not a promise. The verdict the bridge
returns is never mutated; the provenance (which way served, in how long) lives in the bridge report and in
the `/ask` output, not in the verdict.

**The copyable receipt.** Every `/ask` answer carries, right below it, a fixed record built by
`src/lingologos_orchestrator/answer_receipt.py`: question, lang, answer, state, engine, assurance, seconds
and gateway, between two dashed rules. The block is a record, not a verdict: it restates the fields the
answer printer already computed and never recomputes them, it prints for a refused question too, and
`/format json` carries it as the `receipt` key of the same answer object. Two honest fallbacks keep the
record complete on every bundle: the question is the outcome's own when it carries one and the question
the session asked otherwise, and the engine state falls back to the verdict's own status, because a bundle
whose pipeline answers without engine asks carries neither in its outcome. The route line above the
receipt tells the same story in three honest states: it names the way every engine that answered
in-process was called, says so when the asks ran the bundled subprocess ask, and says so when the bundle
answered in this process without any engine ask at all. A user can copy the whole block into a report as
it is.

`tests/test_gateway_bridge.py` (11 tests, one `slow`) locks all of this against a fake bundle built in a
temporary folder, and the slow golden test checks the real bundle: the in-process ask and the bundled
subprocess ask return the same `status`, `assurance`, `answer_text` and `problem` for the same sentence.

The contract a new standalone bundle must satisfy to be discovered by this bridge: the package layout, the
adapter table, the verdict shape and the verification checklist are specified in section 10, the author
guide for a genesis-like dataset.

### 7.11 The Built-in Default Gateway: `/ask` Without a Topology

A session started without `--topology-config` has no bundle to discover, and `/ask` used to refuse it
with one line on stderr. `src/lingologos_orchestrator/default_gateway.py` is the fallback the REPL
resorts to in exactly that case, and one resolution rule is the whole policy: no topology declared, the
built-in gateway serves; a topology declared with its own gateway always takes over; a topology whose
discovery fails is refused as before, never silently served by the fallback.

**What it serves.** Exact arithmetic first. The question is rewritten where spoken forms carry meaning
no symbol can show (`square root of 625` and `radice quadrata di 625` become `sqrt(625)`, `50% of 200`
and `50% di 200` become `(50/100)*200`), then the runs of math tokens are extracted — a run qualifies
only when it holds a number and at least one operator or the `sqrt` word, so a bare number in an
unrelated sentence is never answered — and the first run that parses is evaluated exactly over
`fractions.Fraction`: integers, decimals, fractions, `+ - * / ^`, parentheses, unary signs, `sqrt` and
percents. A square root whose parts are not both perfect squares, or a power with a non-integer
exponent, comes back as a float marked `(approximate)` with `engine_status: PARTIAL` and assurance 1,
never as a silent rounding. SMT-LIB comes next: declarations and assertions are collected by a balanced
scan that ignores the prose around them, and checked by the repository own Z3 verifier — the one that
runs the formal SMT verification of section 5.3 — imported lazily, so a plain arithmetic question never
pays the solver import. Everything else is `NOT_UNDERSTOOD`, and an expression that parses but has no
value (division by zero, a square root of a negative number, a negative base with a fractional
exponent) is `NOT_ANSWERABLE` with the reason stated.

**Shape compatibility.** The gateway exposes the same surface the REPL uses for any gateway:
`run(question, lang)` returns the outcome dict the answer printer consumes (`question`, `path`,
`reply`, `final`, `detected`), `report` carries the session and per-ask notes, and `inlined` says the
engines served in-process, so `print_gateway_answer` is untouched and a default gateway answer prints
exactly like a bundle answer. The engines are symbolic, so the optional `<lang>:` prefix is accepted
for shape compatibility and never changes what is computed; the verdict states come from the same
vocabulary a bundle uses (`ANSWERED`, `NOT_UNDERSTOOD`) plus the one honest `NOT_ANSWERABLE` of its
own.

**What it is not.** It is not a bundle: it names no dataset, carries no adapter table and is not found
by the capability walk of section 7.10. Capability-never-names holds, because the fallback is selected
by the resolution rule above and not by a registry. The assurance ceiling is 2, the same a bundle
direct path carries with a single reader and a single engine.

`tests/test_lllayer_repl.py` locks all of this with nine tests: the extraction rules, the exact
arithmetic including the spoken forms, the marked approximation, the honest refusal, the expressions
without a value, the SMT-LIB block checked by the built-in verifier (SAT, UNSAT and the prose around
the block), and the three REPL-level tests (the banner announcement, the served answer end to end and
the refused non-question).

### 7.12 Daemon Mode: The Resident Listener for Web Services (`--daemon`)

`--serve` is the resident face of `lllayer` for the orchestrator: one process per node, JSON lines over
standard streams, protocol `lllayer-serve-v1`. A web service cannot sit on the other end of a pipe, so
`src/lingologos_orchestrator/lllayer_daemon.py` adds the network face: `lllayer --daemon` binds a
socket (loopback by default, `127.0.0.1:8765`) and stays up, answering every connected client through
the same router, the same gateway and the same honest refusals the REPL uses. It is a shell around the
router, never a second router, and it is its own protocol line: `lllayer-daemon-v1` never touches the
serve protocol, whose bytes stay as they were.

**The protocol, client first.** Lines of JSON in both directions, one request answered by one response
line, and the client speaks first: a client connects and opens the session with a handshake line naming
the protocol version (and the shared token when the daemon requires one), the daemon answers with a
hello line carrying the protocol, the capabilities, the token state, the declared topology when one is
loaded, and the gateway kind. The daemon says nothing before the client says something, so a port scan
that only connects learns nothing. A client that names another protocol gets one honest error line and
the connection closes; a malformed line (broken JSON, a non-object, an unknown request type) comes back
as an error line and the connection stays usable, because a confused client is not a hostile one.

**What a session serves.** `route` sends a sentence and gets the `RoutedTree` back whole (grammar,
tree, skeleton, symbols, steps, evidence, model, validity) through the same `route_text` entry point
the REPL and `--data` use. `ask` sends a question, optionally with a language, and gets the gateway
answer with its routing notes. `reply` answers a node with the envelope the node produces, built
exactly like the REPL `/reply` builds it, on the last routed sentence or on a named node. `ping`
answers `pong`, `bye` closes that one connection, and `shutdown` acknowledges and ends the daemon with
exit code 0. Every failure is an error line that says what happened; the session keeps serving.

**Capabilities, decided at start-up.** `route` is always served; `ask` and `reply` are exposed unless
`--allow` narrows them to a named list, and a request for a capability the daemon does not expose
comes back as an honest error naming `--allow`. An unknown name in `--allow` is refused at start-up by
name, so a typo never silently narrows the session. The daemon never configures itself from inside a
session: one topology per daemon process, loaded once at start-up, and a topology that does not load
is a start-up error (one English line on stderr, exit code 2) rather than a per-request one.

**Security, two independent closures.** A token, set with `--token`, is required in the handshake
whenever the daemon listens on a non-loopback address; the check happens before the bind, so a network
facing daemon never opens a socket without the token that would guard it, and the comparison is
constant time. Loopback means `localhost` and the loopback addresses; anything the daemon cannot prove
local, including `0.0.0.0` and hostnames, counts as network facing and demands the token. Requests are
served one at a time in a single selector thread, so the reused Z3 solver is never observed by two
clients at once. Idle connections are swept after 300 seconds, a request line is capped at 1 MiB so a
client that never sends a newline cannot grow the buffer without bound, and Ctrl+C or a shutdown
request ends the daemon deterministically.

**The start-up contract.** The flags are `--daemon` (the mode), `--listen HOST:PORT` (the address,
port 0 picking an ephemeral port, IPv6 literals in brackets), `--token` (the shared secret) and
`--allow` (the capability list). They own the whole process: `--daemon` cannot combine with `--data`,
`--data-file`, `--route`, `--show-topology`, `--serve`, `--interactive` or `--one-shot`, and
`--listen`, `--token` or `--allow` require `--daemon`; every conflict is a clean message and exit
code 2. When the bind succeeds the daemon emits one `listening` JSON line on stdout (the real address,
the capabilities, the token state) and the human announcement on stderr, so a script can read the real
port and a person can still see what started; a bind failure exits with code 2. In daemon mode neither
`--node-id` nor `--node-dir` is required, and the dispatch happens before the turn-mode checks of
section 7.7, exactly as the REPL dispatch does.

`tests/test_lllayer_daemon.py` (16 tests) locks all of this: the parse rules at unit level, the
session behaviour with and without a topology, and the listener driven end to end over real sockets by
real spawned daemons on ephemeral ports.

---

## 8. Desktop Workbench (`src/gui`)

The workbench is an optional PyQt6 desktop application over a checkout. It is a viewer and a launcher: it reads files from the workspace, it starts commands as separate processes, and it never imports the project it sits in. It loads no web resource (no CDN, no remote font or icon, no embedded browser); the style sheet is a local string and the icons are the standard pixmaps of the Qt style.

### 8.1 Modules

One tab of the shell window per module:

1. **Topology canvas** (`views/canvas.py`, `model/topology.py`): a generic node graph on `QGraphicsScene`. A node is an identifier, a kind string, a port stack and attributes, all taken from the input document, from the shape of a mixed dataset or from the user. Links are Bezier curves, and validation reports cycles and isolated nodes.
2. **Lllayer** (`views/lllayer.py`, `model/stream.py`, `workers/session.py`): model assignment per node, transcript replay with the recorded pacing, and live sessions through a command.
3. **Board viewer** (`views/hardware.py`, `model/hardware.py`, `model/exportdoc.py`): the schematic is derived from the files found in the workspace, so a board with N dies renders without the interface knowing N.
4. **Dataset manager** (`views/dataset.py`, `model/dataset.py`): paged `QTableView` over `.json`, `.jsonl` and `.txt` payloads.
5. **SystemVerilog analyzer** (`views/sv.py`, `model/svdoc.py`): symbols, mesh masks, tasks, verdict lines, and the Verilator hand off.
6. **Datasets chat** (`views/chat.py`, `model/chatlog.py`, `workers/query.py`): a text box that asks the question tools the workspace exposes and shows the answer. Discovery reads the profile pattern `query_tool_glob`, so the module offers one choice per `datasets/*/tools/ask.py` found on disk without knowing those names. Ask runs the tool as a separate process of the workbench interpreter with the machine readable flag `query_json_flag` and a bounded wait of `query_timeout_seconds`; the whole output comes back on one signal, the log lines above and the JSON record after. An "Extra arguments" line under the question takes free flags (`--lang it`, parsed with `shlex`), which go before the question so it stays the positional argument, and the string is saved with the exchange and shown in the history, so a re-read conversation also says how each answer was produced. `parse_answer` reads the record defensively, from the first brace, and `answer_text` and `status_of` pull the answer line and the final state out of it whatever the tool calls them. The conversation is stored by the Qt free `ChatLog` at `runtime_state/chat/conversations.json`, recorded at once so closing the window loses nothing, bounded to `MAX_EXCHANGES` (400) exchanges, and a broken history file is reported on a chip instead of raising. While a question is open the row is disabled and Stop kills the process group.

The layers are strict. `model/` is Qt free and holds every parser. `workers/` is the only place that drives threads. `views/` holds the widgets. `paths.py` scans the workspace and assigns each file the role of its location. The scan is bounded: the walk stops at the depth limit of each role instead of enumerating whole subtrees, it never enters environments and caches (`.venv*`, `site-packages`, `__pycache__`, `.git`), and it never walks a link to a directory nor lists one as an artifact, so a workspace holding a published dataset with a hundred thousand witness files stays rescannable in the background worker.

The workbench holds at most a bounded window of any one payload file. The workspace profile key `dataset_max_rows`, whose default is 50000, sets how many rows of a single dataset document are read into memory, and 0 switches the bound off. The loader reads jsonl and text row by row and stops at the bound, leaving the rest of the file on disk, and records the fact on the document as `row_bound` and `truncated_at` together with a note that the file continues past it; a single JSON document still has to be parsed whole but is held to the same row count. The dataset module states the outcome in its log line and in the records chip, which reads as `N rows loaded, file longer than the bound of M` and turns amber when the bound was reached, so the rows on screen are never mistaken for the whole file, and paging, filtering and editing work unchanged on the loaded window. Canvas edge animation is governed by one switch: the check box in the canvas toolbar is the only way to turn the moving packets off, and while it is off no edge timer is created or restarted, whatever a stream pulse asks for; a canvas that is not on screen stops all of its edge timers in its hide event and restarts them in its show event only while that check box is still on. Painting repeats nothing either: one shared cached brush per palette tone serves the whole board, and a chip is polished again only when its tone actually changes. Finally, no worker thread outlives the panel or window that started it: every worker is parented to the widget that owns it, and one helper in `gui.workers`, `shutdown_thread` and `shutdown_threads` with a default wait of 3000 ms, asks a worker to interrupt what it is doing, asks its thread to leave its loop, waits with a timeout and terminates only as a last resort. The main window takes every module through this rule in its close event and waits for its own workspace scan with a bound of 2000 ms, so closing the workbench never leaves a running thread without a parent. One runner constant, `NO_WINDOW_FLAGS`, carries the console hiding creation flag on platforms that have consoles: a workbench started without a console of its own never pops one open for each program it runs, and the value is `0` everywhere else.

The workbench package is organised so that the shared behaviour of a module lives in one place and the geometry of a drawing lives in another. Every module panel derives from a single base class, `gui.views.base.PanelBase`, which owns the workspace handle, the log console and its one-line say helper, the status chip and the chip strip, the root layout, and the registry of the worker threads that module started: `claim_workers` names the slots before any thread exists, `own_worker` records a thread the moment it starts, and the default `stop_worker` hands all of them to the shutdown helpers of the worker layer, so a panel can no longer forget to stop something it started. The two largest views are split along their natural seam. The canvas is `views/canvas_items.py` (the node, port and link items and their geometry) plus `views/canvas_view.py` (the scene, the view, its zoom and animation), with `views/canvas.py` holding only the panel; the board module is `views/schematic.py` (the painted die layout, its zoom and its pulse) plus `views/hardware.py` (the artifact tree, the derived fault plan, the export card and the runners). Nothing moves: every public class and constant stays importable from the module path it always had, so the tests and the shell keep saying `gui.views.canvas` and `gui.views.hardware`. The isolation rule is enforced by a wider guard: the identifiers of the host project now include the export folder, the Verilator object directory and the make targets, and none of them appears in a code literal outside the workspace profile. The interface asks the profile for a build step by role (lint, simulate, testbench) and for the artifacts folder by key, and the card titles and tooltips name whatever the workspace profile actually declares.

### 8.2 Closed package rule

Let `G` be the set of modules under `src/gui` and `P` the set of every other module of the project. The workbench maintains two invariants:

- no module of `P` imports a module of `G`;
- no module of `G` imports a module of `P`, at module level or inside a function, and none edits `sys.path` or imports dynamically except relative to its own package (`views/__init__.py` loads its panels lazily that way).

The project is reached only through files read and commands launched. The names of the host project (`lingologos_orchestrator`, `asic_chip`, the engine package) may appear in code string literals only inside `model/profile.py`; docstrings and comments may still describe the project. `tests/test_workbench_isolation.py` checks all of it from the syntax trees.

### 8.3 Workspace profile

`model/profile.py` is the single place that names the host project. A profile is a mapping; the built in defaults describe this repository, and an optional `workbench.json` at the workspace root is merged over them.

| Key | Default | Meaning |
|---|---|---|
| `name` | `lingologos` | Label shown in the console. |
| `directories` | see below | Folders relative to the root. Keys: `config`, `topologies`, `datasets`, `artifacts`, `hardware`, `rtl`, `sim`, `runtime_state`, `sources`, `factory`, `visualization_board`, `system_board`, `netlists`, `gds_dir`, `lef_dir`, `def_dir`, `sdc_dir`, `reports_dir`. A key left out keeps its default. |
| `session_module` | `lingologos_orchestrator.cli` | Module run with `python -m` for a live session. Empty: no live session. |
| `session_python_path` | `["src"]` | Folders put first on `PYTHONPATH` for that session. |
| `export_script` | `asic_chip/scripts/export_artifacts.py` | Script behind the export button. Empty: export unavailable. |
| `openlane_runs` | `asic_chip/openlane/runs` | Folder where OpenLane run directories are searched. |
| `makefile` | `asic_chip/Makefile` | Make file behind the make targets. Empty: make plans unavailable. |
| `simulation_cwd` | `asic_chip` | Working directory of a direct Verilator run. Empty: the workspace root. |
| `verilator_objdir` | `asic_chip/sim/obj_dir_tb` | Object directory of a direct Verilator run. |
| `make_targets` | four targets | Target name to label, for the target list. |
| `query_tool_glob` | `datasets/*/tools/ask.py` | Pattern under the root where the chat module finds its question tools. Empty: chat unavailable. |
| `query_json_flag` | `--json` | Flag the chat appends so the tool answers with a machine readable record. |
| `query_timeout_seconds` | `180` | Bounded wait the chat gives one question. |

Default `directories`: `config` is `config`, `topologies` is `topologies`, `datasets` is `datasets`, `artifacts` is `export_artifacts`, `hardware` is `asic_chip`, `rtl` is `asic_chip/rtl`, `sim` is `asic_chip/sim`, `runtime_state` is `runtime_state`, `sources` is `src`, `factory` is `export_artifacts/factory`, `visualization_board` is `export_artifacts/visualization_board`, `system_board` is `export_artifacts/visualization_board/system_board`, `netlists` is `export_artifacts/visualization_board/netlists`, `gds_dir` is `export_artifacts/factory/gds`, `lef_dir` is `export_artifacts/factory/lef`, `def_dir` is `export_artifacts/factory/def`, `sdc_dir` is `export_artifacts/factory/sdc`, `reports_dir` is `export_artifacts/factory/reports`. Every default spells its full path, so overriding `artifacts` alone does not drag the export subtrees along.

Rules:

- **Discovery**: a directory is a workspace root when it holds `workbench.json`, or both `pyproject.toml` and `src`. The scan of section 4 of the interface contract (`factory/`, `visualization_board/`, `system_board/`, `netlists/` and the GDS, LEF, DEF, SDC and report folders) follows the profile directory keys above, so `workbench.json` can relocate the whole export tree.
- **Switching off**: an empty string for a command or a script disables the feature. The plan stays visible, `available` is false and the reason names `workbench.json`.
- **Failure**: a file that cannot be read, is not an object, or carries a wrong type or an unknown key never stops the workbench. The defaults stay in force for what could not be used, and each reason is printed to the console as a warning at start up.

### 8.4 YAML topology documents

`load_graph_file` and `save_graph` choose JSON or YAML by suffix (`.json`, `.yaml`, `.yml`); the dialect is still detected from the document shape. The top level must be a mapping. PyYAML is imported inside the function that needs it, so JSON sessions never require it; without it a YAML document fails with a message that names `pip install PyYAML`. The workspace scan keeps to the JSON family on purpose, since the other modules that consume a topology file read JSON only; the canvas dialogs and the file drop route accept YAML.

### 8.5 Source panel parse requests

Each `load_path` call of the SystemVerilog panel takes a serial number, and a parse result is applied only if its serial is still the newest. Two consequences: a slow older parse cannot overwrite a newer request, and the automatic first load that follows a workspace scan runs only when nothing was ever requested, so it cannot overtake a file the user already chose.

### 8.6 Tests

`tests/test_workbench_*.py` run headless with `QT_QPA_PLATFORM=offscreen`, which the GUI test modules set themselves before importing Qt and which `.github/workflows/ci.yml` also sets for the whole job. On Linux the Qt wheels need native libraries that a bare runner does not carry (`libegl1`, `libgl1`, `libglib2.0-0`, `libfontconfig1`, `libxkbcommon-x11-0`, the `libxcb-*` pieces), so the pipeline installs them in a step before the dependencies: without them importing `PyQt6.QtWidgets` fails with `libEGL.so.1: cannot open shared object file`. A host that still cannot load Qt must not abort the gate: the modules that build widgets (`test_workbench_shell.py`, `test_workbench_layout.py`) wrap their Qt imports in a module level `pytest.skip` naming the failure, and the two modules that need Qt only at one point (`test_workbench_paths.py`, `test_workbench_offline_guard.py`) ask for `gui.app` and `gui.theme` inside the tests that use them, so the filesystem tests and every source scan of the offline gate run even where Qt is unusable.
`test_workbench_profile.py` covers the profile (defaults, overrides, switched off features, bad files, discovery) and YAML topologies; `test_workbench_isolation.py` covers section 8.2; `test_workbench_shell.py` covers the six modules, their routes and the parse request rule; `test_workbench_chat.py` covers the chat module (discovery, answer parsing, saved history, the query plan and the worker end to end against stub tools that answer, fail and hang); `test_workbench_layout.py` covers section 8.7.

### 8.7 Liquid panels, node cards and view navigation

The room a module shows is shared out, never fixed by a `setFixedHeight`.

**Folding cards.** `widgets.Card` (`src/gui/widgets.py`) is an accordion. Its body is a single container widget (`_shell`) held by a `QVBoxLayout` of the group box, so `set_expanded(False)` hides the whole body, body widgets, nested layouts and anything added afterwards, leaves the card at `CLOSED_HEIGHT` (30 px, title bar only), sets the `folded` dynamic property the style sheet polishes on, turns the native style arrow of `fold` from down to right, emits `toggled(bool)` and calls `updateGeometry()`. A click on the title band (`title_zone()`) toggles as well as the button; `set_body_stretch(row, factor)` lets one body row absorb the height the card is given. `widgets.share_column(layout, card, weight)` adds a card to a column with a stretch factor and rewires that factor to `0` while the card is folded, which is how the height of a closed card reaches the cards left open. The canvas side column, the Lllayer side column, the payload editor card and the right column of the hardware module use it; the `setFixedHeight` and `setMaximumHeight` caps those columns carried are gone, replaced by minimums and body stretch.

**Measured node cards.** `views/canvas.py` sizes a card from its own content: `NodeItem.content_height()` is `HEADER_HEIGHT` (26) + `LABEL_BAND` (22) + `port_row_count() * PORT_ROW` (19) + `footer_height()` (`FOOTER_BAND` 16 plus 4 px when the node carries attributes or a validation flag, 6 px when it carries neither), and `content_width()` clamps the widest title, label or port name to `NODE_WIDTH` (208) up to `NODE_MAX_WIDTH` (264). `boundingRect()` returns exactly that, so the header band that holds the title, the label band, the port rows and the footer never overlap; `port_anchor` places a port on its own row. Text is elided by `_fit_text` and the whole value goes to the tool tip. `TopologyScene.node_anchor`, `_free_spot` and `apply_layout` read the measured width and height, `CARD_STEP_X` (300) and `CARD_STEP_Y` (190) keep the grid open, and `model/topology.auto_layout(graph, ..., heights=...)` pushes the cards under a tall one down by `height + 30`.

**Canvas zoom.** `TopologyView` keeps `fit()` as the view the module opens with and adds `zoom_level()`, `apply_zoom(factor)`, `zoom_in`, `zoom_out`, the `zoom_changed(float)` signal, Ctrl with the wheel and Ctrl plus the plus and minus keys, clamped to `MIN_SCALE` 0.1 and `MAX_SCALE` 12.0. `CanvasPanel` shows Zoom out, Zoom in and the `zoom N pct` chip in its tool row.

**Schematic zoom and walking.** `views/hardware.py` `SchematicView` draws into a virtual area of `VIRTUAL_W` x `VIRTUAL_H` (1240 x 820) and places it with `_refresh_transform()`: translate to the centre of the usable band (`_usable()`, the widget below its `HEADER_BAND` of 30 px) plus the pan offset, scale by `_fit_scale() * zoom`, translate back by half the virtual size. With `zoom` 1.0 and no pan that is the letterboxed fit the widget always had, pixel for pixel. `die_rects()` arranges the blocks in `ceil(sqrt(n))` columns and grows the virtual area when the blocks would fall under `MIN_DIE_W` x `MIN_DIE_H` (250 x 190), never past `MAX_DIE_W` x `MAX_DIE_H` (340 x 236), so a board of forty dies still shows readable blocks at the default fit. The band above the drawing is painted in device space and repeats the zoom. `set_zoom(value, anchor)` keeps the point under the cursor still, `zoom_in`, `zoom_out`, `reset_view`, the wheel, `+`, `-`, `0`, `pan_by`, the arrow keys, `center_on` and `focus_die` cover the rest, and every change of `_pan`, `_zoom` or `_virtual` calls `_refresh_transform()` so `_pick` tests the transform that is really on screen. Pens and fonts are level of detail aware: `_line_width` never sends a pen under a hairline and `_readable_font` never leaves text below `MIN_TEXT_PT` (6.5 pt) on screen. `HardwarePanel` puts Zoom out, Zoom in, Fit board and Center selected die, with the `zoom N pct` and `canvas W x H` chips, in the strip above the drawing.

`tests/test_workbench_layout.py` locks the fold and the column share, the reserved bands and the width clamp of a node card, the layout step of a tall card, the unchanged default fit of both views, the zoom clamps and the hit test after a zoom and a pan.

---

## 9. Mathematical Problem Topology (`datasets/math`)

### 9.1 What it is and where it lives

One arithmetic and algebra question answered by seven agents: `formalizer_a` and `formalizer_b` read
the sentence independently, `solver_a` and `solver_b` answer it, `verifier` and `adversary` judge the
answers, and `arbiter` applies the decision rule and prints the verdict. The material sits in
`datasets/math` as an example dataset track in the sense of section 4.3 and section 7 of `README.md`:
81 files, self contained (`lgmath/`, `agents/`, `tools/`, `nodes/`, `problems/`, `results/`,
`topology.json`), documented by the `README.md` inside the folder, and deliberately not re-included by
a negation line in `.gitignore`, so the working copy stays out of the git history of this repository.
The same content is published as a dataset split at
`https://huggingface.co/datasets/tailot/lingologos-math`; the hub card keeps the section numbers of the
folder README, which is what the reference in `tests/test_decide_rule.py` resolves against, and gains
three sections of its own (the two corpus files, rights, citation).

### 9.2 Sentence families and dispatch

Seventeen sentence kinds, one family each, behind a lazy registry: `family_of(kind)` and
`all_kinds()` in `lgmath/families.py`, with the steps shared by several families collected in
`lgmath/famsteps.py`. Agent answers carry the key `kind`, not `type`. The written language is
extended over the original one: domains `R` and `Z`, the operators `mod`, `div` (emitted as `idiv`)
and `|` (emitted as `dvd`), matrix literals `[[1,2],[3,4]]`, and the grammar gains the `vec`, `mat`
and `row` nodes. Column vectors `[1, 2]` and the terms `dot u v` and `matvec M v` were added later
without a new kind: they expand into sums and products in `tree.expand_term`, so `evaluate`, `prove`,
`solve` and `optimize` all see them, and a bare vector is not a scalar term. Three more commands
`maxflow`, `reduce`, `sos` bring three new kinds, and they are documented in section 9.7.
`problems/corpus.jsonl` holds 220 problems with the fields `expect`, `gold`, `id`, `kind`, `text`, and
splits into 178 `VERIFIED`, 21 `SINGLE_PROVER`, 21 `UNKNOWN`. A second corpus,
`problems/shortcuts.jsonl`, holds 92 `evaluate` rows whose label is the mental route of section 9.6
rather than a verdict: 84 routed rows, six per technique, and 8 rows on which the layer abstains. Linear
programs join their constraints with `and`: a comma is a parse error, not a separator. An exponent of
zero is the constant 1 in both SMT emitters, which is what the shipped `tests/test_zero_exponent.py`
locks; Z3 5.3.3 leaves `(^ x 0.0)` unconstrained at `x = 0`, so the convention is the emitters' job.

### 9.3 The decision rule and its monotonicity invariant

`decide` in `lgmath/agents.py` is a pure function of the dossier, which is what lets the driver
recompute a verdict from a transcript it did not write. A solver answer is kept when every checker
present in the dossier confirms it and none rejects it; a checker that is present but holds no usable
judgement **blocks** the answer instead of being ignored; a role switched out of the topology is simply
absent and does not count. A sampling match can refute an answer but never confirm one, because
`UNKNOWN` is defined by a missing confirmation. Assurance 3 additionally requires the exact non-Z3
judgement, a Z3 judgement on the same answer, and the proof that the two formalizations are
equivalent.

The invariant is that weakening the evidence never raises assurance. It was swept, not asserted, over
the 77,760 dossiers of the evidence space, which the rule as written sorts into 70 `VERIFIED`, 644
`SINGLE_PROVER` and 77,046 `UNKNOWN`: ignoring a checker that could not decide moves 112 dossiers and
every one of them moves up; discounting the adversary whenever formalization B is missing moves 273,
147 up and 126 down; dropping the requirement that the two readings agree moves 70, all up. None of
the three readings is used. On the 199 supported problems of the corpus all four readings give the same
verdicts, 178 `VERIFIED` and 21 `SINGLE_PROVER`, so strictness costs no availability there; the 21
`unsupported` rows abstain under every reading because no solver answer reaches the rule. The 52 silent
errors that the adversary relaxation cost once are a historical measurement of the rule that shipped with
the families, not of the rule in this code.

### 9.4 Numbers measured on this checkout

The ablation of section 9.3 was regenerated in this checkout over the **199** supported problems of the
corpus (the `unsupported` rows are excluded) and covers **12 agent configurations**: with no faults every
configuration answers all 199 correctly, and from 5 agents on 178 come back `VERIFIED` and 21
`SINGLE_PROVER`. Under single faults the 3 agent configuration produced **56** silent errors in 724
activated runs and every configuration with 4 agents or more produced **0**; total activated runs rise to
1633 at 7 agents, where 1440 faults were caught by an independent component. Under the tolerance model
(solver faults plus one trusted fault) the full topology gives **0** silent errors in **5166** activated
runs over 44 experiments, and 5 agents give **0** in 4358 over 40; dropping either checker leaves 4
experiments that produce **110** silent errors in 796 activated runs, 107 of them from the catalogue pair
`flip_verdict` on both solvers with a rubber stamped checker. The whole sweep took about 58 minutes on
24 cores and `results/ablation.json` is what it wrote.

The regeneration also produced a real finding: 10 silent errors at 4 agents, and the same 10 with the
adversary removed, all on `maxflow` rows whose delivered answer carried an empty cut. The exact checker
refused that certificate, the Z3 checker had never read it, and the rule of section 9.3 therefore handed
out `SINGLE_PROVER` for a wrong answer. The two checkers now decide the same ground statement (weak
duality: the delivered flow is admissible, the delivered side separates source from sink, its capacity is
compared with the claimed value, and no rival flow beats it), an ill formed cut is refused before any SMT
text is built, and `fam_flow.perturb` answers the `closed_open` kind by widening the delivered side, which
is what made the gap visible in the experiment. `tests/test_flow.py` pins all of it.

The permanent tests that came from auditing the previous bundle are still there:
`tests/test_decide_rule.py` (the evidence space against an independent transcription of the rule),
`tests/test_answer_rendering.py` (printed answers read back by a separate reader, 34,713 sampled points)
and `tests/test_zero_exponent.py`.

The bundle suite gives **2687 passed**, in 70.4 s run from inside `datasets/math` and 76.7 s run from the
repository root as `python -m pytest datasets/math/tests -q`. Copied outside the repository it gives
**2676 passed and 1 skipped** in 57.5 s: the eleven end to end tests need the orchestrator package,
nothing else does. Of those 2687 tests, 1745 belong to the three files of the mental shortcut layer
described in section 9.6. The repository suite is unaffected by any of it, because
`testpaths` in `pyproject.toml` stays `["tests"]`.

### 9.5 Repository integration notes

The tools and tests of the folder resolve `src/` by walking up the ancestors of their own file, so they
run from either working directory; that probe replaced two hardcoded parent paths that broke when the
bundle moved from the repository root into `datasets/math`. No new dependency: `z3-solver` is already
required by the engine. The folder is not collected by `pytest tests` and adds nothing to
`pyproject.toml`, `requirements.txt` or the CI matrix. Publishing a change of this folder to the hub is
an explicit step with the token in the environment, never a side effect of a test run, and
`tools/publish_dataset.py` is that step. It
counts the 82 files of the staged tree and the 312 corpus rows before touching the network (81 files of
the folder plus the card that replaces its README; the package marker `lgmath/__init__.py` is kept even
though it starts with underscores, because a published library without it cannot be imported as a
package), rewrites the folder
README into the dataset card through a list of sentence pairs in which every pair has to match (a
silent miss would publish a card that contradicts the code beside it), appends the three hub-only
sections, uploads a staging copy that leaves `.git`, `__pycache__` and `.pytest_cache` behind, and then
reads the repository back and compares every file but the card by sha256; the published tree holds one
object per uploaded file plus the `.gitattributes` the hub adds. `--prune` additionally deletes from the
hub the files the folder no longer holds, which a rename needs: an upload on its own leaves the old name
behind. The working copy under
`datasets/math` also carries its own local git repository (branch `master`, no remote), which is where
a change inside the folder is committed while the repository of the project keeps ignoring the folder.

### 9.6 Mental shortcuts: a teaching layer on the evaluate path

`lgmath/shortcuts.py` answers a different question from the rest of the folder: not whether an answer is
right but how the same calculation is carried in the head. It is a generator of worked routes and never a
checker. It attaches inside the record of `solver_b`, under the additive key `shortcut`, only for a
sentence of kind `evaluate`, and it is attached after `faults.mutate_answer` so that the fault injection
experiments still see the injected value. The hook sits in a `try` that swallows every failure of the
layer, because a defect in a teaching aid must not be able to change a run. `decide` never reads the key:
it looks at the two checkers of the record and at nothing else, and `tests/test_shortcut_corpus.py`
recomputes the verdict of all 92 shortcut rows with the key removed, and again with the key replaced by a
fabricated block, and requires the verdict to be identical. The module imports nothing from the bundle,
only `fractions` from the standard library, which is what lets its traces be re-evaluated by a second
implementation in the tests.

**Traces.** A route is a list of steps written as s-expressions over exact rationals in a language of its
own, `(mul 100 (sub 97 4))`, with its own parser and evaluator. `check_trace` recomputes every step and
reports a defect when the value the step states is not the value it computes, or when a numeral has not
been earned: allowed numerals are the place values up to `10^7` and zero, the operands of the problem,
their digits, the values of earlier steps and their digits, and at most `MAX_HELPERS = 2` declared helper
numerals; anything beyond a ceiling of ten times the largest magnitude in the problem is also a defect. A
step may announce the interval its result has to land in; only five techniques do (`finger_product`,
`tens_companion`, `square_nearest`, `deficit_base`, `partial_quotients`), the other nine promise nothing,
and `tests/test_shortcuts.py` pins that exact set.

**The catalogue, with what each route rests on.** Costs are measured on the six corpus rows of each
technique: steps written down, and values held in the head.

| Technique | Applies when | The identity it leans on | Load label | Steps, carries |
|---|---|---|---|---|
| `common_factor` | two products share a factor | `c(a+b) = ca + cb` | identity only | 2, 0 |
| `multiply_by_eleven` | one factor is 11 | `11(10a+b) = 100a + 10((a+b) mod 10) + b + 100*div(a+b,10)` | digit reading | 2, 0 |
| `nines_factor` | one factor is 9, 99 or 999 | `(10^k - 1)N = 10^k*N - N` | identity | 2, 0 |
| `finger_product` | both factors from 6 to 10 | `ab = 10(a+b-10) + (10-a)(10-b)` | interpretation only | 3, 1 |
| `tens_companion` | same tens digit, units adding to 10 | `(10t+u)(10t+v) = 100t(t+1) + uv` when `u+v = 10` | side condition | 3, 0 |
| `deficit_base` | two factors near 100 | `(100-u)(100-v) = 100(100-u-v) + uv` | digit reading | 6, 3 |
| `square_nearest` | a square, from the neighbouring ten | `x^2 = (x+d)(x-d) + d^2` | identity | 3, 0 |
| `count_up` | a subtraction counted up over round boundaries | `(r1-b) + (r2-r1) + (a-r2) = a-b` | telescoping | 4, 0 |
| `compensation` | a sum or difference shifted to a round number | `a+b = (a+d)+(b-d)`, `a-b = (a+d)-(b+d)` | identity only | 3, 0 |
| `lines_product` | one digit by two digits | `(10t+u)b = ub + 10(tb)` | identity | 3, 0 |
| `columns_product` | two factors of two digits | `(10t1+u1)(10t2+u2) = u1u2 + 10(u1t2+t1u2) + 100(t1t2)` | identity | 7, 0 |
| `shrink_ratio` | the terms of a ratio share a divisor | `a/b = (a/g)/(b/g)` for non zero `g` | identity | 3, 0 |
| `decimal_scale` | the bottom of a ratio is made of 2s and 5s | `a/b = (am)/(bm)` when `bm` is a power of ten | identity | 3, 0 |
| `partial_quotients` | `div` and `mod`, taken away in blocks | `a = b*div(a,b) + mod(a,b)` with `0 <= mod(a,b) < b` | identity | 4 or 5, 0 |
| `nines_complement` | no route of its own | `100-(10t+u) = 10(9-t) + (10-u)` | domain and last digit | none |
| `digit_divisibility` | no route of its own | `100h+10t+u` leaves the remainder of `h+t+u` mod 9 and of `u-t+h` mod 11 | prerequisite only | none |

Six load labels cover the fourteen routes that derive an answer (`digit reading`, `identity`, `identity
only`, `interpretation only`, `side condition`, `telescoping`); the two entries without a route carry
`domain and last digit` and `prerequisite only`, because a divisibility fact or a complement rule decides
whether a shortcut may be used without ever computing an answer.

**Routing.** Every route that applies to a sentence is built and the minimum of (steps, carries) is taken;
the order of the catalogue only breaks a tie and across the 92 corpus rows no tie occurs, which
`tests/test_shortcut_routing.py` asserts as an empty list of ties rather than assuming it. A route that
would be one line restating the problem is not offered, so `count_up` is not suggested for `2000-1500`.
The layer abstains on 8 rows, where `selected` is false and there is no route to read. "Cheapest" is a
definition over a measured cost, not a claim that fewer written steps is always easier for a person.

**The plausibility gate.** Widening the digits of the operands into place value intervals gives a range
the result has to fall in; the gate returns the bound as exact formatted rationals, never as a float, and
stays silent when it cannot bound (a division whose interval crosses zero, a non integer or too large
exponent, a negative base under a power). Measured on the 92 rows, 91 carry a bound; on those, a value ten
times too large and a value with the sign flipped are refuted on all 91 and a value ten times too small on
86. The gate can only object: it never turns a verdict and never raises assurance, which is the behaviour
of a checker that is present but not decisive. It does not catch an off by one, and the fault test says so
out loud: with `solver_b:off_by_one` injected the layer reports `agrees: false` beside the wrong value
while the arbiter still returns `VERIFIED` on the value carried by `solver_a`.

**The obligations.** Each technique carries one SMT obligation: the identity above with its side conditions
asserted and the negation of the claim expected `unsat`. All 16 come out `unsat` through
`smt.check(..., config = "default")`, with `Int` sorts where the obligation quantifies over digits. Five
careless readings taken from the original specification cards are satisfiable and Z3 returns a witness for
each, and the tests compare those models against arithmetic done in Python: the slot reading of the eleven
rule without the carry (a = 1, b = 9; 38 x 11 is 418 and the reading writes 318), `tens_companion` with the
units left free (t = 6, u = 9, v = 3; 23 x 26 is 598 and the reading writes 618), `deficit_base` read with
no carry (u = v = 49; 88 x 78 is 6864 and the reading writes 6664), and the nines complement in two
variants (100-27 is 73 where the reading writes 72; 300-27 is 273 where it writes 173). The obligations are
what the original specification cards lacked, and they are now the part of the catalogue that is checked.

**Tests and data.** `tests/test_shortcuts.py` (462 tests: an independent tokenizer, parser and evaluator
recompute every step and every announced span, the gate, the 16 obligations, the 5 refutations),
`tests/test_shortcut_routing.py` (544 tests: cost counted from the steps actually written, determinism,
the minimum, abstention) and `tests/test_shortcut_corpus.py` (739 tests: the 92 rows through the seven
agents, `VERIFIED` and correct on all of them, the isolation of the verdict from the layer, the fault
signal) together carry 1745 of the 2687 tests of the folder. `tools/shortcuts.py --generate` rewrites
`problems/shortcuts.jsonl` and exits non zero if a row's label disagrees with what the router chooses, so
the corpus cannot drift away from the code that produced it. What the layer deliberately does not do: add
syntax (percentages, decimal literals, summation signs would touch both parsers, the grammars and the
`unsupported` threshold, so the techniques that need them are not implemented) and add evidence.

### 9.7 Answers that carry their own proof: networks, lattices, quadratic forms

Three kinds were added after the shortcut layer, each with a library module, a family module and a test
file of its own: `lgmath/flow.py` with `lgmath/fam_flow.py`, `lgmath/lattice.py` with
`lgmath/fam_lattice.py`, and `lgmath/quadratic.py` with `lgmath/fam_sos.py`. They share one design
choice, which is what makes them verifiable at all: **the answer is a witness, not a value**. The payload
carries the object that proves the claim (a flow beside a cut, a basis beside the integer change matrix
that produced it, a list of squares or a single point where the form is negative), and both checkers
re-derive the claim from that witness with their own engine. The claim itself is written once, as ground
SMT-LIB text in which every number is a literal, so the two checkers that read it are not reading a
restatement of the conclusion but a consequence of it.

**Networks (`maxflow`, kind `maxflow`, 10 corpus rows).** `maxflow [[0, 6], [0, 0]] from 1 to 2` names
nodes `1` to `n` of a capacity matrix. Fragment: 2 to 7 nodes, square matrix, closed and non negative
capacities, no arc from a node to itself, two distinct terminals. The invariant is the weak duality
inequality: for every admissible flow and every side of a partition that contains the source and not the
sink, the value of the flow is at most the capacity of that side (the sum over the arcs crossing it in the
forward direction). The `z3_confirm` query is a single disjunction with four parts: the delivered flow is
not admissible, or its value is not the claimed one, or the capacity of the delivered side is not the
claimed one, or there is an admissible rival flow with a strictly larger value than that capacity. The
first three parts are ground because the delivered flow and the delivered side are substituted into the
text as literals; only the rival carries free arc variables, which keeps the query inside linear
real arithmetic. `unsat` means admissible, correct in value, and optimal. Before any text is built the
side is read back: a payload whose `cut` is missing, empty, repeated or out of range is refused outright,
because an answer without a certificate proves nothing. The exact checker recomputes the
maximum with Edmonds-Karp and then calls `flow.check_max_flow` on the delivered pair, which checks
capacity, conservation, that the cut really partitions the nodes with the source on one side, and that the
capacity of that cut equals the claimed value; that is the same statement the SMT disjunction spells out.
The Z3 solver maximizes the flow value with `z3.Optimize`
and pairs it with a cut obtained by enumerating the splits (at most 8 nodes), refusing the answer when the
two disagree. `lgmath/flow.py` also expresses the network as a linear program (`as_lp`) and reads a cut
back out of the LP dual, a third route that `tests/test_flow.py` checks against the other two; the test
file also walks every side of each corpus network through both checkers and asserts each one is judged by
the capacity it has. `same`
compares values, and the gold records only `{"status": "flow", "value": ...}`: the delivered flow is one
of many.

**Lattices (`reduce`, kind `reduce`, 8 corpus rows).** `reduce [[1, 0], [2, 1]]` asks for a reduced basis
of the lattice spanned by the rows. Fragment: 1 to 4 linearly independent integer vectors of at most 4
coordinates, each of magnitude below `10^6`. The claim is the statement of LLL with no trace of the
algorithm: the new rows are integer combinations of the old ones through the delivered matrix `E`, the
square of `det E` is 1 (so the change is unimodular and invertible over the integers), and the new basis
satisfies the size and Lovasz conditions for `delta = 3/4`. `lattice.check_reduced` recomputes those two
conditions from the delivered basis, `lattice.same_lattice` decides whether two bases generate the same
lattice through the canonical Hermite form, and the covolume is the absolute value of the determinant of
any square sub-basis. A reduced basis is not unique, so the gold does not name one: it fixes the rank, the
covolume and the canonical Hermite form of the answer. The exact solver runs LLL over `Fractions`
(`reduce_basis`, Gram-Schmidt, Babai nearest plane); the Z3 solver searches a bounded change of basis and
deliberately abstains above rank 2, which is why the lattice sentences are `VERIFIED` at assurance 3 only
when the exact route also answers, and why `tests/test_lattice.py` contains a rank 3 sentence that is
verified with the Z3 route silent. Gram-Schmidt and the HNF stay inside `lattice.INTERNAL = 10^12`, which
is why a public coordinate is capped at `10^6`.

**Quadratic forms (`sos`, kind `sos`, 12 corpus rows).** `sos [[1, 2], [2, 1]]` asks whether the form
`sum M_ij x_i x_j` is a sum of squares of linear forms over the rationals. Fragment: a symmetric integer
matrix of at most 4 rows, coefficients below `10^6`. Over the rationals the question is the same as
"the form is never negative", so the answer carries one of two witnesses: positive weights `w_k` and
integer linear forms `L_k` with `M = sum w_k L_k L_k^T`, or one point `p` with `p^T M p < 0`. The rank of
the matrix is part of the answer and is certified by principal minors, not by elimination: `[[0, 1], [1,
0]]` has every `1 x 1` principal minor zero and rank 2, and a criterion on *leading* minors alone is wrong
on `[[0, 0], [0, -1]]`, so `quadratic.non_negative` walks all `2^n - 1` of them. The exact route
diagonalizes by congruence, keeping `E M E^T` diagonal; the linear forms are the **columns** of `E^-1` and
the weights are the pivots, which is the part of the argument that is easy to get backwards. A zero
diagonal entry is cleared by adding a row and the same column to another pair, which turns a non zero
off diagonal entry `s` into a diagonal `2 s`. The Z3 route decides the sign by the minor criterion and,
when the form is negative, asks `nlsat` for the point, refusing to answer when the model is not a rational
vector, too large to read, or does not actually make the form negative. Both checkers then re-evaluate the
witness entry by entry as ground arithmetic, and they compare the number of weights with the number of
forms because `zip` would otherwise hide a weight with no square beside it.

**What the fault catalogue does with these shapes.** `faults.mutate_answer` hands a payload whose `type` is
not one of `value`, `verdict`, `set` to `family.perturb(answer, kind)`. Each family names the kinds it can
bend and returns `(answer, False)` when a kind does not apply, rather than inventing a mutation that
happens to be wrong: nudging a witness point is not always a wrong answer, so `fam_sos` only flips the
verdict on a negative witness; a flow problem always has a maximum, so `fam_flow` does not bend a verdict
either but answers `closed_open` by widening the delivered side, which leaves the value right and the
certificate wrong. The tests for the three families assert, for every perturbation a family
admits, that **both** checkers refuse it under both Z3 configurations. `tests/test_flow.py` (13 tests),
`tests/test_vectors.py` (11), `tests/test_lattice.py` (17) and `tests/test_quadratic.py` (32) pin the
invariants on seeded random objects as well as on the shipped sentences: max flow against cut enumeration,
the certificate on random lattices and its failure on a broken one, the Hermite form as a lattice
invariant, the congruence identity and the elimination rank against the minor rank on random symmetric
forms, and the corpus rows against gold recomputed independently by the exact engine.

---

## 10. Creating a Standalone Dataset with a Gateway (the Genesis Pattern)

This section is the author guide for a new standalone dataset under `datasets/` that must behave like `datasets/genesis`: a folder that carries its own `topology.json`, its own gateway bundle package, and that the `lllayer` REPL can serve with routing and `/ask` (sections 7.9 and 7.10). Read it before creating any new topology or bundle: the contract below is what makes a bundle discoverable without a single name hardcoded in `src/`.

### 10.1 The two artifacts

A standalone gateway dataset is exactly two artifacts wired together:

1. **`topology.json`** in the dataset folder. It declares the instances of the session; the bridge reads the first `instances[].executable` and resolves it (section 10.3). Genesis declares ten instances that all point at `datasets/genesis/agents/gateway_agent`, plus a `routingMatrix`: the routing part serves the orchestrated session, the executable part serves the discovery.
2. **The gateway package**: a Python package that lives directly inside the dataset folder (or an ancestor of it, within four hops) and carries the capability contract of section 10.2. Genesis ships it as `datasets/genesis/lingologos_gateway/`.

### 10.2 The capability contract

Discovery probes dotted attributes and nothing else. The contract is the tuple the bridge module `src/lingologos_orchestrator/gateway_bridge.py` names `GATEWAY_CAPABILITY`:

| Attribute | What it must be | What the bridge does with it |
|---|---|---|
| `pipeline.run` | callable | `GatewayBridge.run()` calls it for one full session in this process |
| `agents.run_step` | callable | one node step of the pipeline; the in-process session drives the nodes through it |
| `bridge.ask` | callable | the bundled subprocess ask; the wrapper replaces it for the session and restores it on `close()` |
| `bridge.verdict_of` | callable | maps an engine outcome to the verdict shape; the bridge calls it with `code = None` for in-process outcomes |
| `bridge.ADAPTERS` | mapping | the adapter table of section 10.4 |

A package that carries the whole contract is the gateway of the topology; a package that carries part of it is not a gateway and discovery walks on. There is no registry, no config file and no name list: capability is the only registration mechanism.

### 10.3 How discovery finds the package

So an author can satisfy the contract, here is exactly what the walk does (`discover_gateway` in the bridge module):

1. The first `instances[].executable` of the topology is resolved against the folder of the topology, then every folder above it, then the working directory (`_resolve_folder`); when it resolves nowhere, the walk anchors at the folder of the topology itself, so a published package whose topology kept the paths of its repository folder is still discovered by capability.
2. From that folder the walk looks at every folder up to `MAX_ROOT_HOPS = 4` levels above: a probe, not a crawl.
3. At each folder, every package that lives directly inside it (a directory with an `__init__.py`) is probed against the contract; the folder is made importable before the probe.
4. The first package that carries the whole contract is the gateway. When none does, `GatewayBridgeError` names the folder it walked up from and `/ask` refuses honestly.

Layout consequence: put the gateway package in the topology folder itself (as genesis does, one level above `agents/`), or in an ancestor folder within four hops of the executable.

### 10.4 The required layout and the exact signatures

Genesis is the reference implementation. A new bundle must expose these names with compatible signatures:

```
datasets/<name>/
  topology.json
  agents/<agent program>          the executable the topology declares
  <pkg>/
    __init__.py
    pipeline.py    def run(question: str, lang: str = "it", path: str = "direct", ...) -> Dict
    agents.py      def run_step(role: str, incoming: Dict, node_id: str) -> Dict
    bridge.py      ADAPTERS, ask(...), verdict_of(...)
```

- `pipeline.run(question, lang="it", path="direct", ...)` runs one full gateway session in this process and returns the outcome dict. The bridge `run()` calls exactly this.
- `agents.run_step(role, incoming, node_id)` runs one node of the pipeline on one envelope; the in-process session drives the nodes through it.
- `bridge.ADAPTERS` maps `domain -> path -> {"cwd": <folder relative to the repository root>, "argv": [<program>, ...]}`. Genesis declares four domains (`math`, `physics`, `structures`, `geometry`), each with a `direct` and a `stratum` path. Two rules of the table matter to the inline dispatcher: an `argv` that carries `--in-process` flags the cheap path of the adapter, so the adapter tool is tried first inline; without the flag the folder package is the quieter way and the tool is the second chance.
- `bridge.ask(domain, path, sentence, lang="it", timeout=None)` is the bundled subprocess ask. It is the honest fallback: it must keep working exactly as the bundle ships it, because the inline wrapper restores it whenever no in-process way can serve.
- `bridge.verdict_of(outcome, domain, path, code, seconds)` is the only function of the bundle that knows what a key of another bundle is called. It must accept `code = None`: that is how an in-process outcome (no program ran) is mapped into the same verdict shape as a subprocess one.

### 10.5 The verdict shape

Every verdict the bridge shows carries the same keys, whatever served it: `domain`, `path`, `status`, `assurance`, `answer`, `answer_text`, `problem`, `reasons`, `states`, `detected`, `exit`, `seconds`, `note`, `stratum_state`, `ceiling`. The status vocabulary is the bundle `STATUS_WORDS`. An in-process outcome becomes a verdict only when it carries the direct shape: a `final` dict with a `status` key. That shape guard is what keeps a foreign bundle output from ever masquerading as a verdict; anything else is rejected with a declared reason and the subprocess ask runs.

### 10.6 Making the engines answer in-process

The `/ask` bridge answers without launching a process when the adapter folder offers an in-process way. To make a new engine inline-friendly, give its `cwd` folder either:

- a package with a callable `pipeline.run(sentence, ...)` returning the outcome dict, or
- a tool script (the first `argv` entry) with a callable `solve(...)`; the bridge passes `in_process=True` and `lang` when the signature has those parameters.

The dispatcher tries the candidates in the order the argv suggests, caches the first that resolves, and disables a candidate for the session with a declared reason when it raises, returns a non-dict or a foreign shape. The `stratum` path is never inlined. An inline call has no timeout, because there is no program to kill; the trade-off is stated in section 7.10.

### 10.7 The hard rules

1. **No hardcoded names**: nothing in `src/` may name the new dataset, its package or its domains, not even in a registry or a config file. Discovery by capability is the only mechanism, and it is what keeps the orchestrator bundle-agnostic.
2. **One direction of dependency**: the project may import from a dataset, lazily, at call time; `src/` never writes to `datasets/`, and a dataset never imports the orchestrator.
3. **The fallback is honest**: when no in-process way can serve, the bundled subprocess ask runs unchanged and the fallback is declared on stderr, never hidden.
4. **Language and hygiene**: all prose in English (AGENTS.md section 2), ASCII only in Python sources, zero committed bytecode, and the data provenance rule of AGENTS.md section 6 for any corpus or lexicon the new bundle ships.

### 10.8 The verification checklist

Before a new standalone bundle is committed:

1. **Live `/ask`**: start the REPL with `--topology-config` pointing at the new `topology.json`, ask one sentence of the target domain, and check the report: the gateway must be found by capability, the report must name the package and the way that served, and the verdict must carry the shape of section 10.5.
2. **Fake bundle tests**: mirror `tests/test_gateway_bridge.py`: build the bundle in a temporary folder and cover discovery by capability, the shape guard, the subprocess fallback and the stratum bypass, with no engine installed.
3. **Golden equivalence** (slow): on the real bundle, the in-process ask and the bundled subprocess ask must return the same `status`, `assurance`, `answer_text` and `problem` for the same sentence.
4. **Full suite**: `pytest tests/` green before the commit, per AGENTS.md section 4.

### 10.9 References

- Sections 7.9 and 7.10: the REPL command and the bridge internals.
- `src/lingologos_orchestrator/gateway_bridge.py`: the discovery, the dispatcher, the shape guard, the fallback.
- `tests/test_gateway_bridge.py`: the fake-bundle pattern this section asks a new bundle to mirror.
- `datasets/genesis/`: the reference implementation: `topology.json`, `lingologos_gateway/`, `SPECIFICATION.md` and its own test suite.
- `datasets/math/`: the same pattern applied to a single-domain bundle. Its `lingologos_math/bridge.py` declares one adapter (`math` / `direct`) whose `cwd` is `"."`, resolved against the bundle folder rather than the repository root, so the bundle works standalone; `pipeline.run` keeps its internal positional contract (`text`, `active`) and accepts the gateway session parameters `lang` and `path` as keywords, refusing any path other than `direct` with an honest UNKNOWN verdict. A bundle whose pipeline has an internal positional contract may keep it as long as the bridge call `pipeline.run(question, lang=..., path=...)` works.
- `datasets/physics/`: the same pattern on an eleven-node bundle. Its `lingologos_phys/bridge.py` declares one adapter (`physics` / `direct`) pointing at `tools/ask.py --json --in-process`, the quick path the reference bundle uses for this domain; `pipeline.run` keeps its internal positional contract (`problem`, `flavor`, `referee`, `agents_order`, `fault_spec`), accepts `lang` and `path` as keywords and refuses any path other than `direct` with an honest UNKNOWN outcome. The quick path now also returns the `final` block the corpus is scored on, built by `pipeline.final_of`, and `tools/ask.py` delegates its own `_final` to that function, so the quick path, the tool and the bridge report the same keys from one place. The bridge obeys the bundle rule that every number in the dataset is an exact rational: it carries no float literal and reports elapsed time as an integer.
- `datasets/struc/`: the same pattern on a thirteen-node bundle that delegates its arithmetic to the mathematics dataset as a separate process. Its `lingologos_struc/bridge.py` declares one adapter (`struc` / `direct`) pointing at `tools/ask.py --json --in-process`, the quick path the chain itself uses for this domain; `pipeline.run` keeps its internal positional contract (`problem`, `flavor`, `referee`, `agents_order`, `fault_spec`), accepts `lang` and `path` as keywords and refuses any path other than `direct` with an honest UNKNOWN outcome, because the stratum of this domain is a separate bundle (`datasets/struc-stratum`) that this bundle never imports. The quick path now also returns the `final` block the corpus is scored on, built by `pipeline.final_of`, and `tools/ask.py` delegates its own `_final` to that function, so the quick path, the tool and the bridge report the same keys from one place. The bridge obeys the bundle rule that every number in the dataset is an exact rational: it carries no float literal and reports elapsed time as an integer.

### 10.10 The scaffold: `lllayer new` and `lllayer verify`

The bundle above is a lot of moving parts to write by hand, so `src/lingologos_orchestrator/lllayer_scaffold.py` generates one and checks one. The two commands are subcommands of `lllayer` itself, dispatched before the node flags are parsed, because they work on bundle folders and never on a node session:

- **`lllayer new NAME [--kind engine|gateway] [--dest DIR]`** creates a bundle at `datasets/NAME` (or at `--dest`). The name must be a plain Python identifier: it becomes the package name of the bundle, so Python keywords and standard library modules are refused up front, and a non-empty destination is never overwritten. The `engine` kind (the default) is the single-domain shape of the reference engines: one instance in the topology, one adapter (`NAME` / `direct`) pointing at the bundled tool, and an honest refusal for every path that is not `direct`. The `gateway` kind declares three instances wired in a pipeline (`intake` -> `solver` -> `arbiter`, `maxTurns` 3) on the same contract. Both tiers are kind `engine` in the package manifest, as every dataset that serves asks is.
- The generated bundle is complete, not skeletal: `topology.json`, `lingologos-pkg.json`, the node executable under `agents/`, the package with the exact signatures of section 10.4 (`pipeline.run`, `agents.run_step`, `bridge.ask`, `bridge.verdict_of`, `bridge.ADAPTERS`), the corpus reader, `tools/NAME_tool.py` (exit code 0 VERIFIED, 2 honest UNKNOWN, 1 usage error), `problems/corpus.jsonl` with two sample entries whose provenance is the generator itself, and `tests/test_conformance.py` (its orchestrator tests skip when the orchestrator is not importable, so the bundle keeps its tests in a standalone clone). The decision rule of the generated bundle is the corpus: an exact match answers with a VERIFIED verdict, a miss returns an UNKNOWN that names the gap, and no path in the generated code ever guesses or raises `NotImplementedError`.
- **`lllayer verify FOLDER`** checks a bundle against the real contract, never against a copy of it, because the checks run through this package: the layout and the manifest fields, the house rule (every source file is ASCII and parses, the node executable included), the topology schema (`TopologyConfig.from_dict`), the discovery walk (`discover_gateway`), the shape guard (`verdict_of` against the keys of section 10.5), the golden equivalence (one sentence of the corpus, the in-process verdict of the bridge against the verdict of the bundle's own tool run as a subprocess, compared on `status`, `assurance`, `answer_text` and `problem`), and the pipeline outcome. Every check prints one `PASS` or `FAIL` line; the exit code is 0 only when every check passed, 2 on a usage error.

The scaffold follows the hard rules of section 10.7 by construction: it hardcodes no dataset name anywhere in `src/` (the name is a command line argument, and the generated bundle carries its own name only inside itself), the dependency stays one-directional (the generated bundle never imports the orchestrator; its conformance tests import it only when it is importable, and skip otherwise), and the subprocess way of the generated tool computes the verdict from the same `answer` function the in-process way calls, so the golden equivalence holds on day one and keeps holding as the corpus grows. The generated `bridge.py` keeps the repository root resolution of the reference bundles under a bundle specific environment variable (`LINGOLOGOS_NAME_ROOT`), so a copy of the bundle published standalone still finds its own tool.

