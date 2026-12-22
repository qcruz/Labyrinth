# Summertalk documentation

**Current status** · [Sandbox-only milestone](SANDBOX_ONLY.md) · [Session 115 implementation and prior results](../SESSION_LOG.md) · [Sparse self-tests](ARCHITECTURE_SPEC.md#sparse-next-byte-self-tests) · [Starting examples](experience-pretraining.md) · [Question rotation](ARCHITECTURE_SPEC.md#textprod-question-rotation) · [Sandbox time](SANDBOX_LEARNING.md#earned-sandbox-time)

[Summertalk](../README.md) is the project and model. Labyrinth is its training and evaluation framework and dashboard. Within Summertalk, Summer stores knowledge, Talk selects actions and TextGen generates text.

## Goals and plans

- [Project principles](../CLAUDE.md#primary-goals) describe the goals and constraints. [Milestones](../MILESTONES.md) define how to measure progress, including whether a fixed action network improves as the world model grows.
- [Project roadmap](../ROADMAP.md) is the starting point for current decisions, the next test and recurring reviews. The [earlier priority lists](archive/ROADMAP_S81-S87.md) preserve the Session 81 snapshot and later additions. The [training roadmap](TRAINING_ROADMAP.md) describes difficulty progression as of Session 77.
- [User design notes](research/user_design_notes_2026-10-27.md) and [architecture review notes](research/architecture_review_notes.md) capture proposals from October 27. Check the [session log](../SESSION_LOG.md) for later decisions. [Deferred ideas](deferred_ideas.md) records proposals set aside.

## Implementation and research

| Area | References |
|---|---|
| Agent architecture | [Architecture specification](ARCHITECTURE_SPEC.md) describes the Session 114 desktop trainer, graph maintenance, action network, tools and checkpoint modes. The [earlier spec](archive/ARCHITECTURE_SPEC-S78-S87.md) preserves the prior architecture. [World model research](architecture_rnd.md) records experiments and alternatives. |
| State and scoring | [Signal analysis](WM_SIGNALS.md), [state scoring design](WM_STATE_SCORING.md) and [signal audit procedure](SIGNAL_AUDIT.md) |
| Actions and tasks | [Control registry](CONTROL_TOKENS.md), [control testing](control_token_testing.md) and [environment catalog](ENVIRONMENTS.md) |
| GenTrain | [Design](GENTRAIN_DESIGN.md), [difficulty report](gentrain_question_report.md) and [questions by tier](gentrain_questions_by_tier.md). The reports describe the database when generated. |

[TextProd coding sources](textprod_coding_sources.md) covers Python examples, training splits and the local output-prediction pilot. The [Python editor](python_editor.md) covers the implemented submit, activation and revision loop and its execution limits.

## Evaluation and historical evidence

Use the [experiment guide](../experiments/README.md) to locate evaluation scripts, the [benchmark tracker](../experiments/BENCHMARK_TRACKER.md) to interpret comparisons, and the [review template](review_template.md) to report a run. Check the checkpoint, domain set and world model size before comparing scores.

Earlier records include the [Session 18 snapshot](archive/current_state_s18.md), [Session 36 review](archive/PROJECT_REVIEW_S36.md), [absorption learning plan](archive/absorption_roadmap.md), [ControlEnv migration review](../experiments/MIGRATION_REVIEW.md) and [sandbox writing sample](../experiments/transcripts/sandbox_writing_output.md).

## Session coverage

[Session 88](../SESSION_LOG.md) covers the live byte shutter, the paired transfer protocol and early evidence. Earlier reviews use different input representations and targets.

Read the [chronological review](SESSION_REVIEW.md) for decisions, benchmark changes and unresolved questions.

The [archive](session_archive.md) covers Sessions 1–50. The [main log](../SESSION_LOG.md) begins with Session 51 and displays the newest entry first. Sessions 60 and 61 share an entry.

Sessions 67, 68, 71, 73, 85 and 86 are retrospective reconstructions. Each entry links to its sources. Commits name Sessions 67, 68 and 71 directly. Session 73 had only a commit pointer. Its entry retains the discrepancy between the heading and commit dates. Project notes identify Sessions 85 and 86, whose dates are inferred from the corresponding commits. The Session 86 experiment outcome remains unverified.
