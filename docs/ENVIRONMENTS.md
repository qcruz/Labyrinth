# Labyrinth — Environment Catalog

The [graph worker](ARCHITECTURE_SPEC.md#graph-only) shares one action selector across training and sandbox. Automatic visits begin counting once all required control tiers have been passed and regular training is active. The [roadmap](../ROADMAP.md) asks whether a learned relationship transfers between these settings.

For the earlier December 2026 encoded run see [TextProd rotation](ARCHITECTURE_SPEC.md#textprod-question-rotation) and [automated sandbox time](SANDBOX_LEARNING.md#earned-sandbox-time). Earlier environment descriptions below retain their original experiment settings.

## Historical focus · Session 114

The mixed trainer uses uniform active-question sampling and periodic automatic sandbox learning. The [sandbox-only milestone](SANDBOX_ONLY.md) will isolate learning from the sandbox after initialization. Both ordinary reading and deliberate absorption can update the graph. The Writing page stores notes with a session-local edit handle. Live sessions also support [bounded file creation and restricted Python execution](SANDBOX_ONLY.md#does-the-agent-need-a-file-control).

## Incremental training inventory · Session 107

The desktop byte experiment uses **TextProd**. The incremental trainer registers 27 selectable domain groups. A domain filter can narrow a run. Check the run log for the domains actually sampled. The first 20 registered groups appear in the historical table below. The other seven are TextProd, TicTacToe, RPS, RoomNav, CardWar, PatMatch and Trivia.

| Environment | Interaction | Learning or evaluation |
|---|---|---|
| TextProd | Prompt activates the graph. Use controls to build an answer or compare stored drafts | Next-token or contiguous multiword target. Report containment and exact matches separately |
| TextProd media | Identify patterns or generate a PNG or WAV from a draft | Exact classification labels or exact [encoded render matches](ARCHITECTURE_SPEC.md#media-curriculum) |
| Multiple choice | Environment choices immediately occupy up to seven shared slots | Submit selects a candidate. The scorer can learn from valid labels |
| Automatic sandbox | Home, reading, games, conversation, writing, Python, Library, Wikipedia, Web, Gallery and Listening | Every 25 epochs, compare a model copy before and after online updates on 100 matched TextProd questions |
| Independent study | [Search and study](ARCHITECTURE_SPEC.md#search-and-study), choose results and navigate a passage | Separate access, voluntary use and later recall |
| Python editor | Write, submit a restricted draft, inspect activation and revise | No special execution bonus. Forced submission never executes code |

See [TextProd scoring](ARCHITECTURE_SPEC.md#controls-and-textprod), [tools](python_editor.md) and the [matched protocol](review_template.md#matched-sandbox-comparison).

## Historical environment catalog · S77

The tables below preserve the November 2026 configuration, levels, usage and difficulty conventions. Active and inactive labels apply to that snapshot only.

### Active training environments in v43 (20 domains)

All share the same 14 control tokens. 3 random domains per epoch, interleaved rotation. Domains auto-escalate when running average crosses random + 10pp for 3+ episodes.

| Domain | Class | File | Level | RunAvg | Description |
|--------|-------|------|-------|--------|-------------|
| FactsQA | `FactsQAEnv` | `facts_qa.py` | D5 | 24% | Relational knowledge retrieval. D9+: TextGen generate mode. |
| Category | `CategoryMembershipEnv` | `category_membership.py` | D4 | 22% | "Which is a [category]?" D1: echo-match (answer in context). D9+: TextGen. |
| Sequence | `SequenceCompletionEnv` | `sequence_completion.py` | D5 | 26% | Pattern completion. D1: single next token (A→B). D2: pair (A,B→C). |
| TokenMath | `TokenMathEnv` | `token_math.py` | D2 | 37% | Character-level arithmetic. D1: add ≤10, D2: +sub ≤20, D3: +mul ≤30. |
| Equiv | `EquivalenceProofEnv` | `equivalence_proof.py` | D3 | 26% | Algebraic equivalence. D1: identity (5=?→5). D2: simple arith. |
| Kinship | `KinshipReasoningEnv` | `kinship_reasoning.py` | D8 | 23% | CLUTRR-style compositional family relationships. |
| GapDetect | `GapDetectionEnv` | `gap_detection.py` | D8 | 24% | Pick questions WM CAN answer. Meta-knowledge. D9+: TextGen. |
| Memory | `MemoryTestEnv` | `memory_test.py` | D3 | 25% | Working memory + temporal reasoning. D1-D10 implemented. |
| Fidelity | `TextFidelityEnv` | `text_fidelity.py` | D3 | 0% | Text continuation prediction. Dead — needs de-escalation. |
| AdvMath | `AdvancedMathEnv` | `advanced_math.py` | D1 | 50% | Two-step arithmetic, word problems, algebra. |
| Logic | `LogicPuzzleEnv` | `logic_puzzles.py` | D5 | 22% | Deductive reasoning. Syllogisms, ordering, conditionals. |
| WikiComp | `WikiCompletionEnv` | `wiki_completion.py` | D1 | 54% | Fill-in-the-blank from corpus passages. |
| WordRel | `WordRelationsEnv` | `word_relations.py` | D5 | 23% | Synonyms, antonyms, definitions, analogies, chains, odd-one-out, relation ID, homonyms. |
| ReadComp | `ReadingComprehensionEnv` | `reading_comprehension.py` | D9 | 0% | Recall from book chapters. Dead — over-escalated. |
| ConfCal | `ConfidenceCalibrationEnv` | `confidence_calibration.py` | D9 | 0% | Answer or say "unknown". Dead — over-escalated. |
| EpiRecall | `EpisodicRecallEnv` | `episodic_recall.py` | D4 | 28% | Short-term episodic memory recall. |
| SignalRec | `SignalRecognitionEnv` | `signal_recognition.py` | D2 | 35% | Pure pattern detection (no WM). 9 pattern types. |
| Comedy | `ComedyRelationEnv` | `comedy_relation.py` | D3 | 27% | Puns (D1), irony (D2), absurd juxtaposition (D3). At cap. |
| GenTrain | `GeneralTrainEnv` | `general_train.py` | D5 | 21% | Cloze-style on cached web text. D1-D5 MC, D6-D8 TextGen. |
| Analogy | `AnalogyEnv` | `analogy.py` | D2 | 29% | "A:B :: C:?" relational transfer. |

---

### Outside the v43 rotation

These are on ControlEnv and could be added to training.

| Domain | Class | File | Description |
|--------|-------|------|-------------|
| SelfNoise | `NoiseExplorationEnv` | `noise_exploration.py` | Reward exploration diversity. Was in training, removed. |
| SelfTrain | `SelfTrainEnv` | `self_train.py` | Self-directed training. Topic selection + quiz. |
| CoopAcq | `CooperativeAcquisitionEnv` | `cooperative_acquisition.py` | Gap detection → acquisition → verification. Stuck on absorb. |
| SourceEval | `SourceEvaluationEnv` | `source_evaluation.py` | Assess information source quality. |
| TextPred | `TextPredictionEnv` | `text_prediction.py` | Next-token prediction. Pattern + corpus mode. |
| LitUnd | `LiteraryUnderstandingEnv` | `literary_understanding.py` | Inference from book chapters. |
| RoomNav | `RoomNavigationEnv` | `room_navigation.py` | Graph of rooms exploration. |
| RPS | `RockPaperScissorsEnv` | `rock_paper_scissors.py` | Strategy vs exploitable opponent patterns. |
| TicTacToe | `TicTacToeEnv` | `tic_tac_toe.py` | Spatial reasoning. |
| NumGuess | `NumberGuessingEnv` | `number_guessing.py` | Binary search strategy. |
| CoinPred | `CoinPredictionEnv` | `coin_prediction.py` | Detect hidden patterns in biased sequences. |
| CardWar | `CardWarEnv` | `card_war.py` | Value comparison and risk assessment. |
| TextProd | `TextProductionEnv` | `text_production.py` | Topic → retrieve → generate → review → submit. |
| LlamaInt | `LlamaInteractionEnv` | `llama_interaction.py` | Absorb Llama response → generate → submit. |
| LlamaConvo | `LlamaConversationEnv` | `llama_conversation.py` | Live model-to-model dialogue. Replaced by TextFidelity. |
| FactsGen | `FactsGenEnv` | `facts_gen.py` | Factual Q&A via TextGen generation. |
| TextReview | `TextReviewEnv` | `text_review.py` | Review/regenerate cycle. |
| MathGen | `MathGenEnv` | `math_gen.py` | Token-by-token math answer generation. **Still on legacy Environment base.** |
| AudioListen | `AudioListenEnv` | `audio_listen.py` | Discriminate tokenized audio clips. |
| AudioSimon | `AudioSimonEnv` | `audio_simon.py` | Hear tone sequence, reproduce in order. |
| AudioPitch | `AudioPitchEnv` | `audio_pitch.py` | Match reference tone to candidates. |
| AudioMorse | `AudioMorseEnv` | `audio_morse.py` | Decode morse code audio tokens. |

---

## Benchmark / Evaluation Environments (not in training loop)

| Environment | Class | File | Description |
|-------------|-------|------|-------------|
| Sandbox | `SandboxEnv` | `sandbox.py` | Zero-reward free observation. Pages: reading, game, converse, writing, listening, library. |
| StreamingQA | `StreamingQAEnv` | `streaming_qa.py` | Temporal knowledge benchmark. 83.3% final, BWT=0%. |
| bAbI | `BabiEnv` | `babi.py` | Facebook's 20 QA reasoning tasks. |
| EpisodicRecall | `EpisodicRecallEnv` | `episodic_recall.py` | Conversation replay + temporal ordering. Also in training. |

---

## Legacy / Unused Environments

These exist in `src/environments/` but are not in training or benchmarks. Some are superseded.

| Environment | File | Status |
|-------------|------|--------|
| Racetrack | `racetrack.py` | 2D racing. Not in training. |
| Dodge | `dodge.py` | Obstacle avoidance. |
| MathGame | `math_game.py` | Superseded by TokenMathEnv. |
| SequenceMemory | `sequence_memory.py` | Superseded by MemoryTestEnv. |
| Navigation | `navigation.py` | Superseded by RoomNavigationEnv. |
| PatternMatch | `pattern_match.py` | Perceptual discrimination. Could be reactivated. |
| ImageClassification | `image_classification.py` | MNIST patch tokens. |
| TextGeneration | `text_generation.py` | Superseded by TextProductionEnv. |
| ContextRecall | `context_recall.py` | Superseded by EpisodicRecallEnv. Could be reactivated. |
| ResponseQuality | `response_quality.py` | Used by ConversationAbsorber. |
| Focus | `focus.py` | Superseded by absorb control token. |
| LogicalExtrapolation | `logical_extrapolation.py` | Fill blanks in held-out articles. Could be reactivated. |
| NoveltySearch | `novelty_search.py` | Superseded by ExplorationEnv. |
| MazeSolve | `maze_solve.py` | Grid maze navigation. |
| TradingGame | `trading_game.py` | Stock trading simulation. |
| TwentyQuestions | `twenty_questions.py` | Information-theoretic questioning. |
| ConfidenceChoice | `confidence_choice.py` | Pick option WM knows best. |
| TriviaQuiz | `trivia_quiz.py` | General knowledge MC. Could be reactivated. |
| TrueFalse | `true_false.py` | Statement verification (N=2). |
| Ranking | `ranking.py` | Variable-width ordering (3-7 options). |
| AudioGen | `audio_gen.py` | Reproduce audio tokens. |
| KnowledgeExchange | `knowledge_exchange.py` | Multi-agent cooperative knowledge sharing. |
| TrustGame | `trust_game.py` | Iterated trust/cooperation game. |

---

## Utility Classes

| Class | File | Description |
|-------|------|-------------|
| `ConversationAbsorber` | `conversation_absorber.py` | Selective conversation absorption. |
| `WriteBackWrapper` | `self_teaching.py` | AN→WM write-back wrapper. |
| `SelfTeachingWrapper` | `self_teaching.py` | Deliberation-action write-back wrapper. |
| `ReadingWrapper` | `reading_wrapper.py` | Focus mechanism for knowledge curation. |
| (game generators) | `sandbox_games.py` | Math, facts, sudoku, scramble etc. for sandbox. |

---

## Historical difficulty conventions

| Tier | Levels | Format | Requirements |
|------|--------|--------|--------------|
| Foundation | D1-D5 | Structured/formatted questions | WM signal discrimination |
| Natural Language | D6-D8 | All questions in NL | Handle realistic phrasing |
| Generative | D9 | TextGen response containing answer | Generate, not just select |
| Precise Gen | D10 | Exact TextGen match required | Highest generative accuracy |

Option counts scale with difficulty: D1=2 options, D2=3, D3=4, D4+=5. Difficulty levels are cumulative mixes (D2 = 50% D1 + 50% D2 questions).
