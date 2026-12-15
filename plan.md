# PyAI implementation plan

This plan tracks the unified architecture combining PyAI's symbolic assistant foundation with the pure-Python entropy-driven factorial logic DAG sequence engine. All implemented paths use only the Python standard library—no neural weights, embeddings, external services, or paid model fallback.

## Current baseline

- [x] Standard-library-only Python assistant; zero third-party imports (verified by AST scan and CI).
- [x] Four-stage request flow: immutable symbolic `PurposeSeed`, pre-execution `SafetyPolicy` gate, anchored deterministic execution, and post-task operational + bit-level `Evaluation`.
- [x] Deterministic skills for bounded arithmetic, common metric/imperial conversions, simple ordered plans, sequence prediction/analysis, and benchmark reporting.
- [x] Configurable tokenizer (`char`, `word`, `structural`) and symbolic predicate layer (`exact`, `class`, `offset_eq`, `pos_mod`, `cycle`, `negation`) with UNSAT/entailment/CRT `pos_mod` canonicalization and stable hashing.
- [x] Exact Shannon information theory and two-part MDL bit accounting module (`pyai/entropy.py`) with Witten-Bell escape and Laplace smoothing.
- [x] Factorial Logic DAG (`pyai/factorial_tree.py`) with canonical DAG deduplication, `entropy_gate_mode` (`branch`, `partition`, `either`), MDL gating, optional empirical bitmask-equivalence deduplication (`use_bitmask_dedup`), optional direct MDL-parent override (`prefer_specialized_match`), deterministic beam frontier expansion, and hierarchical backoff solver.
- [x] Pure-Python `ExecutionHarness` & sampler (`pyai/sampler.py`) with context window/history management, greedy/temperature/top-$k$/nucleus decoding, safety-gated generation, and full per-step audit traces.
- [x] Bounded `AgentManager` (`pyai/agents.py`) with shared `PurposeSeed`, raw-input safety gating, context minimization/redaction (`minimize_context`), exception and optional timeout handling, critic disagreement flagging, `simulated-agents` mode, and `entropy-agents` mode backed by `FactorialLogicEngine`.
- [x] Built-in benchmark suite (`pyai/benchmark.py`): combinatorial stress test (`D ∈ {2, 4, 6, 8}`), held-out cross-entropy & compression comparison against flat `n`-gram Markov baselines, traceable walkthroughs, and failure-mode commentary.
- [x] Unified CLI (`pyai/cli.py`) supporting `--mode {logic,simulated-agents,entropy-agents,sequence,benchmark}` with `--json`, tokenizer, pruning, and sampling controls.
- [x] Deterministic property-based and adversarial fuzz test suite (`tests/test_fuzz_properties.py`) covering tokenization, algebraic canonicalization soundness, entropy/MDL laws, adversarial/larger corpora, extreme sampling parameters, and secret redaction.
- [x] GitHub Actions CI workflow (`.github/workflows/ci.yml`) running the stdlib-only AST check, full test suite, and CLI smoke tests across Python 3.10–3.12.

## Roadmap (prioritized order)

### 1. Reliability & CI foundation — Done

- [x] Add property/fuzz checks over adversarial tokenization streams, algebraic canonicalization soundness, entropy/MDL laws, pure-noise/large corpora, and extreme sampling parameters (`55/55` tests passing).
- [x] Add minimal GitHub Actions CI workflow (`.github/workflows/ci.yml`) with zero external dependencies.

### 2. Grow the offline PyAI codex & explore non-LLM open-language approaches

- [ ] Expand deterministic skills (e.g., date/time math, text statistics, structured JSON/CSV validation, domain-specific checklist templates).
- [ ] Research and prototype **non-LLM open-language capabilities** (pure Python, transparent, no neural weights):
  - Slot/frame grammar parsing for richer natural-language commands.
  - Local BM25 / TF-IDF retrieval over user-provided documents.
  - Extractive summarization (sentence scoring via TF-IDF / TextRank graph centrality) and key-term extraction.
  - Lexical/synonym rule tables to map varied phrasings to deterministic skills cleanly.

### 3. Bounded multi-step lookahead *(needs internal research)*

- [ ] Investigate bounded multi-step lookahead / beam interaction scoring for the Factorial Logic DAG to address greedy pruning horizon limits on 3-way parity/XOR and similar synergistic motifs without blowing up search cost.

### 4. User-importable endpoint plugin/config files *(later, after core codex matures)*

- [ ] Define a small, importable plugin/skill interface backed by user-supplied endpoint configuration files (supporting free, local, and paid endpoints brought by the user rather than hard-coded host integrations).
- [ ] Read credentials strictly from environment or local ignored config files; enforce strict per-request call, token, timeout, and retry limits with no hidden paid fallback.

### 5. Opt-in live endpoint tests *(skipped by default; follows #4)*

- [ ] Once endpoint config plugins exist, add optional integration tests guarded behind an explicit environment flag so standard offline runs never require internet access, keys, or quota.

### 6. Full hosted-LLM / hybrid operating modes & outbound data policy *(intentionally last)*

- [ ] Only after the core codex and plugin interface stabilize (to avoid repeatedly refactoring the product), finalize optional LLM/hybrid/live-agent mode wiring and explicit rules governing which request/context data may leave the machine. Keep **logic** as the standalone default.

## Next checkpoint

Items 1 and 2 of the previous list (fuzz/property checks and CI workflow) are in place. Next focus is padding out PyAI's offline deterministic codex and exploring pure-Python non-LLM open-language primitives (slot grammars, local BM25/TF-IDF retrieval, extractive summarization), while keeping bounded lookahead in research and deferring LLM endpoint wiring to the end.
