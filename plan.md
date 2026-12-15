# PyAI implementation plan

This plan tracks the unified architecture combining PyAI's symbolic assistant foundation with the pure-Python entropy-driven factorial logic DAG sequence engine. All implemented paths use only the Python standard library—no neural weights, embeddings, external services, or paid model fallback.

## Current baseline

- [x] Standard-library-only Python assistant; zero third-party imports (verified by AST scan).
- [x] Four-stage request flow: immutable symbolic `PurposeSeed`, pre-execution `SafetyPolicy` gate, anchored deterministic execution, and post-task operational + bit-level `Evaluation`.
- [x] Deterministic skills for bounded arithmetic, common metric/imperial conversions, simple ordered plans, sequence prediction/analysis, and benchmark reporting.
- [x] Configurable tokenizer (`char`, `word`, `structural`) and symbolic predicate layer (`exact`, `class`, `offset_eq`, `pos_mod`, `cycle`, `negation`) with UNSAT/entailment canonicalization and stable hashing.
- [x] Exact Shannon information theory and two-part MDL bit accounting module (`pyai/entropy.py`) with Witten-Bell escape and Laplace smoothing.
- [x] Factorial Logic DAG (`pyai/factorial_tree.py`) with canonical DAG state deduplication, entropy-gain pruning at `d > 1`, MDL gating, deterministic beam frontier expansion, and hierarchical backoff solver.
- [x] Pure-Python `ExecutionHarness` & sampler (`pyai/sampler.py`) with context window/history management, greedy/temperature/top-$k$/nucleus decoding, safety-gated generation, and full per-step audit traces.
- [x] Bounded `AgentManager` (`pyai/agents.py`) with shared `PurposeSeed`, raw-input safety gating, context minimization/redaction (`minimize_context`), exception and optional timeout handling, critic disagreement flagging, `simulated-agents` mode, and `entropy-agents` mode backed by `FactorialLogicEngine`.
- [x] Built-in benchmark suite (`pyai/benchmark.py`): combinatorial stress test (`D ∈ {2, 4, 6, 8}`), held-out cross-entropy & compression comparison against flat `n`-gram Markov baselines, traceable walkthroughs, and failure-mode commentary.
- [x] Unified CLI (`pyai/cli.py`) supporting `--mode {logic,simulated-agents,entropy-agents,sequence,benchmark}` with `--json`, tokenizer, pruning, and sampling controls.
- [x] Expanded offline unit test suite covering core pipeline, agents, entropy math, tokenizer/predicates, factorial DAG, sampler/harness, and benchmarks (49 tests passing).

## Roadmap

### 1. Operating modes and control boundaries

- [x] Keep **logic** as the default mode; never requires a hosted model.
- [x] Add offline **sequence** and **entropy-agents** modes grounded in exact symbol counts, entropy, and MDL.
- [x] Keep PyAI as the manager in multi-agent workflows: agent outputs are untrusted proposals without direct tool execution access.
- [x] Minimize and redact sensitive-looking patterns before forwarding context to agents while still gating raw context against `SafetyPolicy`.
- [ ] Define optional hosted-LLM / hybrid operating modes with explicit user consent for outbound data.

### 2. Sequence engine refinements

- [x] Implement exact Shannon entropy, conditional entropy, branch $\Delta H$, surprisal, cross-entropy, two-part MDL bit accounting, and Witten-Bell / Laplace smoothing.
- [x] Deduplicate equivalent permutations into a canonical DAG and benchmark against unpruned factorial expansion across `D ∈ {2, 4, 6, 8}`.
- [x] Add optional partition-level split gain gating (`entropy_gate_mode` in `branch | partition | either`, tracking `split_gain_bits` per node) alongside single-branch $\Delta H$ to capture noisy sub-regimes such as periodic error slots.
- [x] Add optional empirical bitmask-equivalence deduplication (`use_bitmask_dedup`) during training to merge data-dependent aliases (recording `predicate_aliases`, `predicate_aliases_merged`, and `bitmask_dedup_hits`), plus CRT consistency checks for `pos_mod` conjunctions and optional direct MDL-parent override (`prefer_specialized_match`).
- [ ] Explore bounded multi-step lookahead to reduce greedy pruning horizon limits on 3-way parity/XOR tasks.

### 3. Provider-neutral external interfaces (optional future work)

- [ ] Add a small provider-neutral model interface only after selecting a concrete non-paid/local target, keeping the pure-Python core fully standalone.
- [ ] Enforce strict per-request call, token, timeout, and retry limits with no automatic paid fallback.
- [ ] Add opt-in live integration tests skipped by default.

### 4. Validation and reliability

- [x] Test pre-gating, invalid outputs, unsafe proposals, disagreement handoff, shared-seed propagation, call limits, context minimization/redaction, exceptions, and timeouts.
- [x] Verify AST stdlib-only imports across all `pyai/` modules.
- [x] Validate cross-entropy against flat `0..3`-gram Markov baselines on structured logs and synthetic rule-governed protocol streams.
- [ ] Add property/fuzz checks over adversarial tokenization streams and larger user-supplied corpora.

## Next checkpoint

The refactored pure-Python foundation, partition-level split gain gating, empirical bitmask-equivalence deduplication, CRT `pos_mod` contradiction checks, and direct MDL-parent override are implemented and green (`49/49` tests passing, zero third-party dependencies). Next, explore bounded multi-step lookahead for 3-way parity/XOR interactions and property/fuzz checks over larger user-supplied corpora.
