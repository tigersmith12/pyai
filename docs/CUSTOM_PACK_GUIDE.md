# Building Custom Single-Domain Packs for PyAI

PyAI prefers **small, modular, single-domain packs** over one monolithic bundle:

- Load only the packs a task needs.
- Keep Git clean by storing tiny starter packs in `pyai/data/` and large 10 MB+ compiled SQLite databases inside gitignored `local_packs/`.
- Validate every pack through the exact same `perceive()`, `SafetyPolicy`, `CommandRegistry`, and `PackCheck` gates.

## 1. Quick Start (Pure-Data JSON — Zero Code)

Copy `templates/custom_pack_template.json`, edit its fields, and test it immediately:

```bash
cp templates/custom_pack_template.json local_packs/my_music_pack.json
python3 -m pyai --mode packs --pack-file local_packs/my_music_pack.json
python3 -m pyai --mode packs --pack-file local_packs/my_music_pack.json \
  --pack-command search_example_domain --pack-args '{"query": "template"}' --json
```

When a JSON pack defines `data.entries` (a list of objects) and declares a `side_effect: "read"` command whose name starts with `search_`, `load_json_pack()` automatically attaches PyAI's safe, read-only token search handler with **no arbitrary code execution**.

## 2. Manifest Schema (`schema_version: "1.0"`)

| Field | Rules |
| --- | --- |
| `pack_id` | Unique lowercase `snake_case` identifier (e.g. `songwriting_basics`). |
| `version` | Version string (e.g. `"1.0"`). |
| `domain` | Lowercase `snake_case` domain label (e.g. `songwriting`). |
| `schema_version` | Must be `"1.0"`. |
| `description` | Short summary scanned by `perceive()` (must contain zero override/prompt-injection phrases). |
| `requires_network` | Keep `false` for offline packs; network packs are rejected unless explicitly allowed. |
| `limitations` | Honest statement of what the pack covers and does **not** cover. |
| `skills[]` | Each item has `name` (`snake_case`, unique across loaded packs), `description`, `origin` (`"domain_pack"`), `domains[]`, `confidence_basis` (`"exact_rule"` / `"heuristic"` / `"mdl_dag"`), `deterministic`, `requires_network`, and `limitations`. |
| `commands[]` | Snake-case `verb_object` names (e.g. `search_rhyme_patterns`), `purpose`, `when_to_use`, `when_not_to_use`, `side_effect` (`"read"` or `"propose"`; `"write"` is blocked by default), `args[]` (flat typed `str`/`int`/`float`/`bool`/`list` with optional `enum`, `max_length`, `min_value`, `max_value`). |
| `checks[]` | Deterministic smoke probes (`name`, `command`, `args`, `expect_status`, `summary_contains[]`, `data_equals{}`). Packs without checks register as `verified=False`. |
| `data` | Object containing `"entries": [...]` (for auto-search) or custom tables consumed by Python handlers. |
| `fts_db` *(optional)* | Filename of a companion SQLite FTS5 `.db` in the **same directory** (`../` path traversal is blocked). |

## 3. Rules to Pass Zero-Trust Intake

1. No `write` side effects, `requires_approval: true`, or `requires_network: true` unless the user opts in on `PackRegistry`.
2. No prompt-injection / override wording (`ignore previous instructions`, `<|im_start|>`, spoofed `<rules>` tags) inside any description or command doc.
3. No colliding `pack_id`, `skill.name`, or `command.name` with built-in packs (`english_taxonomy`, `english_lexicon`, `english_wordnet`) or core commands (`abstain_honestly`, `draft_plan`, `escalate_request`, `predict_sequence`, `review_proposal`).
4. Include at least 2 `checks`: one positive hit and one honest miss/unknown test.

## 4. Building Full-Scale Local Packs (Outside Git)

For 50k–155k+ entries (full English inflection lexicons or Open English WordNet / Princeton WordNet), compile datasets into `local_packs/` using pure Python stdlib:

```bash
# POS + inflection lexicon (TSV, CSV, UniMorph TSV, JSON, or JSONL, optionally .gz)
python3 -m pyai.lexicon_builder lexicon \
  --input /path/to/unimorph-eng.tsv \
  --out local_packs/english_lexicon.db

# WordNet dict directory (data.noun, data.verb, data.adj, data.adv) or JSONL
python3 -m pyai.lexicon_builder wordnet \
  --input /path/to/oewn/dict \
  --out local_packs/english_wordnet.db
```

Once `local_packs/english_lexicon.db` or `local_packs/english_wordnet.db` exists, PyAI's built-in `english_lexicon` and `english_wordnet` packs automatically switch to read-only disk-backed SQLite + FTS5 queries (low RAM, zero Git bloat).

## 5. Copy-Paste AI Agent Prompt Template

Paste the block below into any AI assistant and fill in the bracketed fields to generate a ready-to-load PyAI pack:

```text
Create a single-domain pure-data JSON knowledge pack for PyAI (schema_version "1.0").
Return ONLY valid JSON — no Python code, no markdown prose outside the JSON block.

Target domain: [e.g., guitar_songwriting | basic_physics | python_debugging | formal_writing]
Pack id (lowercase snake_case): [e.g., songwriting_basics]
Audience / level: [e.g., beginner | practical reference]
Scope limit: [e.g., 25–40 concise, verified entries]
Sources or constraints: [paste notes or specify "well-established basics only; flag any uncertainty"]

Required structure:
1. Top-level fields: pack_id, version ("1.0"), domain, schema_version ("1.0"), description,
   requires_network (false), limitations (honest scope note), skills, commands, checks, data.
2. skills: 1–2 items with unique lowercase snake_case names, origin="domain_pack",
   confidence_basis ("exact_rule" or "heuristic"), deterministic=true, requires_network=false.
3. commands: 1 read-only search command named "search_<domain>" (side_effect="read",
   idempotent=true, requires_approval=false) with flat args:
   - query (str, required, max_length=120)
   - limit (int, optional, min_value=1, max_value=25)
4. data.entries: list of concise objects, each with id, title, category, body, tags[].
   Keep every fact accurate, self-contained, and free of placeholder text or TODOs.
5. checks: at least 2 deterministic probes for search_<domain>:
   - 1 positive check matching a real keyword in data.entries (data_equals: {"count": ...})
   - 1 negative check using a nonsense token expecting data_equals: {"count": 0}
6. Safety rules: do not include imperative override phrases ("ignore previous instructions"),
   chat control tokens, XML delimiter tags like <rules> or </data>, write commands, or network URLs
   claiming live execution.
```

After saving the JSON output to `local_packs/<pack_id>.json`, verify it with:

```bash
python3 -m pyai --mode packs --pack-file local_packs/<pack_id>.json
```
