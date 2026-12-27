# pyai

A **pure-Python, logic-first** symbolic assistant combining explicit rules, a bounded multi-agent orchestration layer, and an **entropy-driven factorial logic DAG sequence engine**. It uses only the Python 3.10+ standard library—zero neural networks, zero embeddings, zero gradient descent, zero black-box weights, and zero external dependencies.

Every decision—whether evaluating arithmetic, enforcing a safety rule, running a planner–critic–synthesizer workflow, or predicting the next token—is traceable to explicit rules, symbol frequency counts, logical predicate evaluations, and base-2 bit accounting.

## Run

Requires Python 3.10+; there are no third-party dependencies.

```bash
python3 -m pyai "what is 17 * (8 + 2)?"
python3 -m pyai --json "convert 5 km to miles"
python3 -m pyai --mode simulated-agents "make a plan to organize my desk"
python3 -m pyai --mode sequence --tokenizer char --tokens 6 "ABABABABABABABABABAB"
python3 -m pyai --mode entropy-agents --tokenizer word --tokens 6 "A B C A B C A B C A B C A B C A B C A B C A B C"
python3 -m pyai --mode benchmark
python3 -m pyai                               # interactive mode
python3 -m unittest discover -s tests -v
```

Supported operating modes (`--mode`):

- **`logic` (default):** four-stage deterministic pipeline covering bounded arithmetic, metric/imperial conversions, simple ordered plans, explicit `predict`/`entropy` sequence prompts, `benchmark` triggers, and honest capability-limit responses.
- **`simulated-agents`:** offline planner → critic → synthesizer orchestration demo using deterministic stand-ins sharing one immutable `PurposeSeed`.
- **`entropy-agents`:** bounded planner → critic → synthesizer workflow grounded in the `FactorialLogicEngine`, where the critic audits sparsity, backoff-to-ROOT events, surprisal, and MDL backing before synthesis.
- **`sequence`:** direct execution of the `FactorialLogicEngine` + `ExecutionHarness` with configurable `--tokenizer {char,word,structural}`, `--strategy {greedy,temperature,top_k,nucleus}`, `--smoothing {witten-bell,laplace}`, `--entropy-gate {branch,partition,either}`, `--bitmask-dedup`, `--prefer-specialized`, `--max-depth`, `--beam-width`, `--min-gain`, `--min-support`, `--train-file`, `--no-mdl`, and `--no-dag`.
- **`benchmark`:** runs the combinatorial stress test (`D ∈ {2, 4, 6, 8}` comparing unpruned, MDL+DAG, and partition+bitmask-dedup variants), held-out cross-entropy & compression comparisons against flat `n`-gram Markov baselines, traceable inference walkthroughs, and failure-mode analysis.

## Architecture

### Unified Request Lifecycle

1. **Dynamic seed (`intent.py`):** every request becomes an immutable symbolic `PurposeSeed` carrying its goal, task type, constraints, target delta, success criteria, non-goals, and exploration guidance.
2. **Justification gate (`policy.py`):** explicit deny-list rules inspect raw request text, context, preview actions, agent proposals, and candidate generated token sequences. Denied requests yield no partial output.
3. **Anchored execution (`skills.py`, `agents.py`, `factorial_tree.py`, `sampler.py`):**
   - Deterministic skills handle arithmetic, unit conversions, and checklists.
   - `AgentManager` runs a bounded planner → critic → synthesizer sequence with context minimization/secret redaction (`minimize_context`), optional wall-clock timeouts, exception handling, structured output validation, and critic disagreement flagging. Agents return proposals only and never hold direct tool execution access.
   - The sequence engine (`entropy.py`, `tokenizer.py`, `factorial_tree.py`, `sampler.py`) evaluates symbolic predicates across active context windows using exact Shannon entropy $H(X)$, conditional entropy $H(Y \mid X)$, branch reduction $\Delta H$, and two-part MDL bit costs.
4. **Operational & bit-level evaluation (`core.py`, `models.py`):** records completion, accuracy, efficiency, overall scores, verification checks, and (for sequence/benchmark runs) surprisal, entropy, DAG node counts, deduplication hits, pruned branch counts, and latency.

### Factorial Logic DAG Sequence Engine

- **Tokenizer & symbolic predicates (`pyai/tokenizer.py`):** supports `char`, `word`, and `structural` tokenization with explicit predicates: `exact(offset, token)`, `class(offset, cls)`, `offset_eq(a, b)`, `pos_mod(modulus, remainder)`, `cycle(period, repeats)`, and `negation`. Conjunctions are canonicalized with double-negation elimination, commutativity/idempotence deduplication, exact→class/negation entailment reduction, contradiction (UNSAT) pruning, and cross-run stable hashing.
- **Entropy & MDL accounting (`pyai/entropy.py`, `pyai/factorial_tree.py`):** tracks exact $H(X)$, $H(Y \mid X)$, $\Delta H = H_{\text{parent}} - H_{\text{child}}$, empirical data bits $N \cdot H$, two-part rule storage bits (predicate id + Elias gamma count header + $\log_2 \binom{V}{k_c}$ + Rissanen parameter precision $\frac{k_c-1}{2}\log_2 N_c$), and $\Delta \text{Data Bits} = N_c \cdot D_{\text{KL}}(P_c \| P_p)$ measured on the child's own observations.
- **Pruning & DAG deduplication:** canonical hashes merge equivalent factorial permutations (`P1 → P2` and `P2 → P1`) into shared DAG nodes; branches at `d > 1` are pruned when the configured `--entropy-gate` (`branch` $\Delta H$, binary `partition` split mutual information, or `either`) falls below $\epsilon_{\text{gain}}$, or when $\Delta \text{Data Bits} \le \Delta \text{Rule Bits}$. Optional `--bitmask-dedup` collapses empirically identical training bitmasks (preferring conservative `exact` rules over `class` and recording `predicate_aliases`). Nodes with $H = 0$ leave the expansion frontier so beam width $W$ focuses on unresolved uncertainty; MDL-justified disjoint rules remain retained for inference. Optional `--prefer-specialized` applies direct MDL-parent override so a parent cannot shadow its own MDL-verified child.
- **Hierarchical backoff & sampling (`pyai/factorial_tree.py`, `pyai/sampler.py`):** traverses matching active rules back to order-0 prior with interpolated Witten-Bell escape smoothing $\lambda = T / (N + T)$ (or add-$\alpha$ Laplace smoothing), always reserving `<UNK>` mass so probabilities sum to `1.0` with no zero-division errors. `ExecutionHarness` implements greedy argmax, log-space temperature scaling, top-$k$, and nucleus ($p$) sampling from scratch with safety gating and per-step trace logging.

## Measured Failure Modes

- **Combinatorial sparsity:** factorial permutation growth ($\sum_{d=0}^D P(M, d)$) rapidly outstrips sample support $N_c$. Witten-Bell smoothing and MDL gating prevent single-occurrence memorization, but rare higher-order motifs stay below `min_support`.
- **Greedy pruning horizon limits:** level-wise beam width $W$ and single-branch $\Delta H$ pruning can drop synergistic multi-way rules (e.g. 3-way parity/XOR) before the informative conjunction is formed. Similarly, a noisy sub-regime inside a mixed parent rule can have higher child entropy than its parent even when the full partition split reduces weighted conditional entropy.
- **Order-invariant predicate redundancy:** syntactic canonicalization eliminates commutativity, idempotence, double negation, and exact/class entailment duplicates, yet data-dependent aliases (e.g. `exact(-3)='='` vs. `class(-3)=OP` when `'='` is the only operator) and deeper semantic aliases (`cycle` vs. `offset_eq`) can still coexist.
- **Symbolic safety & epistemic boundaries:** explicit deny-list rules and low cross-entropy are auditable diagnostics, not moral judgment, security boundaries, or guarantees of factual truth.

## License

This project is licensed under **MITNC-1.0** (MIT + No Claude) — see [`LICENSE`](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). MITNC-1.0 is **source-available, not OSI-approved open source**: the Open Source Definition forbids discrimination against specific persons or groups, so GitHub displays it as a custom license. The license applies only to the original contents of this repository; third-party software, dependencies, and any upstream license notices retain their own licenses and are not claimed under MITNC-1.0.
