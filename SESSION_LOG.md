# Session Log

Reverse chronological — newest first.

---

### 2026-10-04 (Session 3) — P1/P2: Multi-Op Math + Cross-Domain

- **Difficulty 2 (add+sub) validated**: 81.8% accuracy after interleaved training, 98% OOD, 100% novel compositions. Same generalization signature as addition-only.
- **Cross-domain experiment completed**: Math+Text WM gave +12% transfer to math, 0% interference to text. Positive transfer confirmed.
- **Text domain built**: TextPredictionEnv (next-token prediction), text teaching set generator (subject-verb, adj-noun, prep-noun, verb-object patterns), text starter library (minimal/standard/comprehensive tiers).
- **Key finding**: Harder tasks need more training budget — 500 episodes insufficient for difficulty 2, 1000 episodes + interleaved broke through.
- Next: Run cross-domain with full interleaved protocol. Consider text-specific v2 protocol run. Move toward P2 planned environments (self-adversarial, image, physics).

---

### 2026-10-04 (Session 2) — P1: Generalization + Teaching Sets

- **Generalization breakthrough**: OOD accuracy 96.5%, novel compositions 100% — exceeds in-distribution 70%. Proves AN reads WM knowledge, not memorizing.
- **Structural position-aware relevance**: Replaced input filtering with `0.8 * precision_outside + 0.2 * precision_any` scoring. No data ignored.
- **Math teaching set generator**: Multi-representation teaching (standard, commutative, inverse, result-first, equivalence chains). Starter library: minimal (308), standard (3516), comprehensive (9984).
- **ROADMAP rewritten**: Living operations doc with 6 priority tiers instead of phase checklist.
- Next: Multi-op math validation, second domain (text), cross-domain experiments.

---

### 2026-10-03 (Session 1) — P1: Token Graph World Model (v2)

- **TokenGraphWorldModel built**: Unbounded co-occurrence graph, positional sequence inverted index, compact 73-dim state tensor with triangulation.
- **TokenMathEnv built**: Character-level arithmetic, difficulty 1-3, token-native API.
- **v2 protocol validated**: 5-step experimental protocol confirmed. Interleaved training = breakthrough (20% -> 69.7%).
- **Key data structures**: `_token_pos_sequences` inverted index for triangulation, `_neighbors` adjacency dict for O(1) lookups.
- Next: Generalization testing, no-filter structural relevance, multi-representation teaching.
