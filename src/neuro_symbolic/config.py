"""Shared defaults and constants of the neuro-symbolic grammar pipeline.

Single source of truth for the values used by more than one module of this
package: the training hyperparameters of :mod:`neuro_symbolic.trainer` and of
the synthesis command line of :mod:`neuro_symbolic.synthesize`, the terminal
alphabet of the Dyck-2 induction, the acceptance threshold of the negative
control gate, and the leaf budget of the decoding mask.

Every value here is the one the committed artifacts under ``artifacts/`` were
produced with, so changing a value changes the pipeline output and requires a
fresh synthesis run.
"""

# Terminal alphabet of the Dyck-2 induction, in token id order.
VOCAB = ["(", ")", "[", "]"]

# Default training hyperparameters, shared by GrammarTrainer and the synthesis
# command line so that the two can never drift apart again.
DEFAULT_LEARNING_RATE = 1.0e-2
DEFAULT_TEMPERATURE_TAU = 0.5
DEFAULT_ENTROPY_PENALTY = 0.5
DEFAULT_WEIGHT_DECAY = 1.0e-4

# Acceptance threshold of the G3 negative control gate: the planted negative
# controls must be rejected at least at this rate for the gate to pass.
NEGATIVE_CONTROL_GATE_THRESHOLD = 0.999

# Probability of drawing a leaf instead of an operator node while sampling a
# random tree (AlgebraMask.sample_node).
LEAF_SAMPLE_PROBABILITY = 0.4

# Maximum number of tokens a square leaf payload may hold.
MAX_LEAF_LENGTH = 3