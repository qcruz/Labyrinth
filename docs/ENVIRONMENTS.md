# Labyrinth — Environment Catalog

Complete list of training and evaluation environments. Updated S56 (2026-11-03).

**Totals:** 67 environments (39 ControlEnv, 28 old Environment base). 11 in active incremental training (v17), 33 in full training script across 4 tiers.

**Active incremental training (v17):** FactsQA, Category, Sequence, TokenMath, Equiv, Kinship, GapDetect, Memory, SelfNoise (D3), LlamaConvo (D1), LlamaConvo (D2). All 8 controls active, TextGen available to all. See `docs/TRAINING_ROADMAP.md` for difficulty progression.

---

## Training Environments (34 domains)

Trained via `scripts/train_leading_model.py` (full 33) or `scripts/train_incremental.py` (active 11). Progressive scaffold: Tier 1 (core) → Tier 2 (expanded) → Tier 3 (generative) → Tier 4 (all).

### Tier 1 — Core (8 domains, from 0%)

| Domain | Class | File | Description |
|--------|-------|------|-------------|
| FactsQA | `FactsQAEnv` | `facts_qa.py` | Relational knowledge retrieval. Partial triple → retrieve → select answer. D1-D3. |
| Category | `CategoryMembershipEnv` | `category_membership.py` | "Which is a [category]?" Inverted FactsQA. |
| Sequence | `SequenceCompletionEnv` | `sequence_completion.py` | Predict next item in ordered sequence (days, months, numbers). |
| TokenMath | `TokenMathEnv` | `token_math.py` | Character-level arithmetic. D1: add ≤10, D2: +sub ≤20, D3: +mul ≤30. |
| Calibration | `ConfidenceCalibrationEnv` | `confidence_calibration.py` | Mixed answerable/unanswerable. Must answer OR select "unknown". D1-D3. |
| Signal | `SignalRecognitionEnv` | `signal_recognition.py` | Pure AN pattern detection, no WM. 9 pattern types × 3 difficulties. |
| Exploration | `ExplorationEnv` | `exploration.py` | Reward control token diversity. Foundational novelty-seeking. |
| EquivD1 | `EquivalenceProofEnv` | `equivalence_proof.py` | Direct equivalence chains (e.g., 10 = 7+3). D1. |
| MemoryTest | `MemoryTestEnv` | `memory_test.py` | Working memory + temporal reasoning. D1: sequence recall, D2: general knowledge ordering, D3: historical (stub). |

### Tier 2 — Expanded (from 25%)

| Domain | Class | File | Description |
|--------|-------|------|-------------|
| GapDetect | `GapDetectionEnv` | `gap_detection.py` | Pick questions the WM CAN answer. Meta-knowledge. D1-D3. |
| TopicCont | `TopicContinuationEnv` | `topic_continuation.py` | Pick on-topic response continuation. D1-D3. |
| Kinship | `KinshipReasoningEnv` | `kinship_reasoning.py` | CLUTRR-style compositional family relationships. D1-D3. |
| Logic | `LogicPuzzleEnv` | `logic_puzzles.py` | Deductive reasoning from premises. Syllogisms, ordering, conditionals. |
| AdvMath | `AdvancedMathEnv` | `advanced_math.py` | Two-step arithmetic, word problems, algebra. D1-D3. |
| CoopAcq | `CooperativeAcquisitionEnv` | `cooperative_acquisition.py` | Gap detection → acquisition → verification. Stuck on absorb. |
| SourceEval | `SourceEvaluationEnv` | `source_evaluation.py` | Assess information source quality. Confidence → WM edge weight. |
| TextPred | `TextPredictionEnv` | `text_prediction.py` | Next-token prediction. Pattern mode and corpus mode. |
| ReadComp | `ReadingComprehensionEnv` | `reading_comprehension.py` | Recall questions from Gutenberg book chapters. |
| LitUnd | `LiteraryUnderstandingEnv` | `literary_understanding.py` | Inference questions from book chapters. Deeper than ReadComp. |
| EquivD2 | `EquivalenceProofEnv` | `equivalence_proof.py` | 1-hop compound equivalences. D2. |
| RoomNav | `RoomNavigationEnv` | `room_navigation.py` | Explore graph of rooms. Reward for new rooms visited. |
| RPS | `RockPaperScissorsEnv` | `rock_paper_scissors.py` | Strategy vs exploitable opponent patterns. |
| TicTacToe | `TicTacToeEnv` | `tic_tac_toe.py` | Spatial reasoning. Play X against simple opponent. |
| NumGuess | `NumberGuessingEnv` | `number_guessing.py` | Binary search strategy. Higher/lower feedback. |
| CoinPred | `CoinPredictionEnv` | `coin_prediction.py` | Detect hidden patterns in biased sequences. |
| CardWar | `CardWarEnv` | `card_war.py` | Value comparison and risk assessment. |

### Tier 3 — Generative (from 50%, requires TextGen)

| Domain | Class | File | Description |
|--------|-------|------|-------------|
| TextProd | `TextProductionEnv` | `text_production.py` | Topic → retrieve → generate → review → submit. |
| LlamaInt | `LlamaInteractionEnv` | `llama_interaction.py` | Absorb Llama response → generate → submit. Requires ollama. |
| LlamaConvo | `LlamaConversationEnv` | `llama_conversation.py` | **Live model-to-model dialogue.** Full-response generate→select→submit. D1: mechanics, D2: WM growth. Requires ollama or falls back to cached responses. In active v17 training. |
| FactsGen | `FactsGenEnv` | `facts_gen.py` | Factual Q&A via TextGen generation (not MC selection). |
| TextReview | `TextReviewEnv` | `text_review.py` | Review/regenerate cycle. When is generation good enough? |
| MathGen | `MathGenEnv` | `math_gen.py` | Token-by-token math answer generation via TextGen. |

### Tier 4 — Audio + remaining (from 75%)

| Domain | Class | File | Description |
|--------|-------|------|-------------|
| AudioListen | `AudioListenEnv` | `audio_listen.py` | Discriminate tokenized audio clips. |
| AudioSimon | `AudioSimonEnv` | `audio_simon.py` | Hear tone sequence, reproduce in order. D1-D4. |
| AudioPitch | `AudioPitchEnv` | `audio_pitch.py` | Match reference tone to candidates. D1-D4. |
| AudioMorse | `AudioMorseEnv` | `audio_morse.py` | Decode morse code audio tokens. D1-D4. |

---

## Benchmark / Evaluation Environments (not in training loop)

| Environment | Class | File | Base | Description |
|-------------|-------|------|------|-------------|
| Sandbox | `SandboxEnv` | `sandbox.py` | Environment | Zero-reward free observation. Pages: reading, game, converse, writing, listening, library. |
| StreamingQA | `StreamingQAEnv` | `streaming_qa.py` | Environment | Temporal knowledge benchmark (Liška et al. ICML 2022). 83.3% final, BWT=0%. |
| bAbI | `BabiEnv` | `babi.py` | Environment | Facebook's 20 QA reasoning tasks. |
| EpisodicRecall | `EpisodicRecallEnv` | `episodic_recall.py` | ControlEnv | Conversation replay + temporal ordering. D1-D3. New (S49). |

---

## Legacy / Unused Environments (not in training)

These exist in `src/environments/` but are not currently in the training loop. Some are superseded by ControlEnv versions, others are standalone experiments.

| Environment | Class | File | Base | Status |
|-------------|-------|------|------|--------|
| Racetrack | `RacetrackEnv` | `racetrack.py` | Environment | 2D racing. 4 difficulty levels. Not in training. |
| Dodge | `DodgeEnv` | `dodge.py` | Environment | Obstacle avoidance game. |
| MathGame | `MathGameEnv` | `math_game.py` | Environment | Superseded by TokenMathEnv. |
| SequenceMemory | `SequenceMemoryEnv` | `sequence_memory.py` | Environment | Working memory test. D1-D3. |
| Navigation | `NavigationEnv` | `navigation.py` | Environment | Grid world. Superseded by RoomNavigationEnv. |
| PatternMatch | `PatternMatchEnv` | `pattern_match.py` | Environment | Perceptual discrimination. |
| ImageClassification | `ImageClassificationEnv` | `image_classification.py` | Environment | MNIST patch tokens. |
| TextGeneration | `TextGenerationEnv` | `text_generation.py` | Environment | Multi-token generation. Superseded by TextProductionEnv. |
| Analogy | `AnalogyEnv` | `analogy.py` | Environment | "A:B :: C:?" relational transfer. |
| ContextRecall | `ContextRecallEnv` | `context_recall.py` | Environment | Immediate fact recall. See EpisodicRecallEnv for temporal version. |
| ResponseQuality | `ResponseQualityEnv` | `response_quality.py` | Environment | Rate response quality. Used by ConversationAbsorber. |
| Focus | `FocusEnv` | `focus.py` | Environment | Text reading with focus/skip. Superseded by absorb control token. |
| LogicalExtrapolation | `LogicalExtrapolationEnv` | `logical_extrapolation.py` | Environment | Fill blanks in held-out articles. |
| NoveltySearch | `NoveltySearchEnv` | `novelty_search.py` | Environment | Superseded by ExplorationEnv. |
| MazeSolve | `MazeSolveEnv` | `maze_solve.py` | Environment | Grid maze navigation. |
| TradingGame | `TradingGameEnv` | `trading_game.py` | Environment | Stock trading simulation. |
| TwentyQuestions | `TwentyQuestionsEnv` | `twenty_questions.py` | Environment | Information-theoretic questioning. |
| ConfidenceChoice | `ConfidenceChoiceEnv` | `confidence_choice.py` | Environment | Pick option WM knows best. |
| TriviaQuiz | `TriviaQuizEnv` | `trivia_quiz.py` | Environment | General knowledge MC. Supports external JSON. |
| TrueFalse | `TrueFalseEnv` | `true_false.py` | Environment | Statement verification (N=2 options). |
| Ranking | `RankingEnv` | `ranking.py` | Environment | Variable-width ordering (3-7 options). |
| AudioGen | `AudioGenEnv` | `audio_gen.py` | Environment | Reproduce audio tokens. TextFidelity pattern. |
| KnowledgeExchange | `KnowledgeExchangeEnv` | `knowledge_exchange.py` | Environment | Multi-agent cooperative knowledge sharing. |
| TrustGame | `TrustGameEnv` | `trust_game.py` | Environment | Iterated trust/cooperation game. |
| LlamaConversation | `LlamaConversationEnv` | `llama_conversation.py` | ControlEnv | **Moved to Tier 3 training.** Model-to-model dialogue. D1-D2 active. |
| TextFidelity | `TextFidelityEnv` | `text_fidelity.py` | ControlEnv | Faithful text generation. Scaffold reduction validated (S34). |

---

## Utility Classes (not environments)

| Class | File | Description |
|-------|------|-------------|
| `ConversationAbsorber` | `conversation_absorber.py` | Selective conversation absorption using ResponseQualityEnv. |
| `WriteBackWrapper` | `self_teaching.py` | Transparent AN→WM write-back wrapper. |
| `SelfTeachingWrapper` | `self_teaching.py` | Deliberation-action write-back wrapper. |
| `ReadingWrapper` | `reading_wrapper.py` | Focus mechanism for knowledge curation. |
| (game generators) | `sandbox_games.py` | Math, facts, sudoku, scramble etc. for sandbox. |

---

## Architecture Notes

- **ControlEnv** environments use the control token architecture: AN picks workflow primitives (retrieve, optionState, submit, etc.), content is in the context buffer
- **Environment** (old base) environments use direct action selection: AN picks from content options directly
- Migration from Environment → ControlEnv is ongoing (P1 roadmap item)
- All ControlEnv environments share: step limits (30 default), cooldown, confidence-weighted absorption, progressive scaffold compatibility
- **Enrichment cost (S50):** All non-workflow controls (retrieve, decompose, review, queries, generate, absorb) cost -0.1 per call. optionState, submit, skip are free. Prevents control-looping to avoid submit risk.
- **ATTEMPT_REWARD = 1.0:** Base reward for any content selection via submit. Makes optionState→submit net positive even at random accuracy.
