# Continual Learner documentation

[Labyrinth](../README.md) is the project codename. Summer stores knowledge, Talk selects actions, and TextGen generates text. Together they form Summertalk.

## Goals and plans

- [Project principles](../CLAUDE.md#primary-goals) describe the goals and constraints. [Milestones](../MILESTONES.md) define how to measure progress, including whether a fixed action network improves as the world model grows.
- [Project roadmap](../ROADMAP.md) is the starting point for current decisions, the next test and recurring reviews. The [earlier priority lists](archive/ROADMAP_S81-S87.md) preserve the Session 81 snapshot and later additions. The [training roadmap](TRAINING_ROADMAP.md) describes difficulty progression as of Session 77.
- [User design notes](research/user_design_notes_2026-10-27.md) and [architecture review notes](research/architecture_review_notes.md) capture proposals from October 27. Check the [session log](../SESSION_LOG.md) for later decisions. [Deferred ideas](deferred_ideas.md) records proposals set aside.

## Implementation and research

| Area | References |
|---|---|
| Agent architecture | [Architecture specification](ARCHITECTURE_SPEC.md) covers the Session 78 baseline with later head revisions. [World model research](architecture_rnd.md) records experiments and alternatives. |
| State and scoring | [Signal analysis](WM_SIGNALS.md), [state scoring design](WM_STATE_SCORING.md) and [signal audit procedure](SIGNAL_AUDIT.md) |
| Actions and tasks | [Control registry](CONTROL_TOKENS.md), [control testing](control_token_testing.md) and [environment catalog](ENVIRONMENTS.md) |
| GenTrain | [Design](GENTRAIN_DESIGN.md), [difficulty report](gentrain_question_report.md) and [questions by tier](gentrain_questions_by_tier.md). The reports describe the database when generated. |

[TextProd coding sources](textprod_coding_sources.md) covers Python examples, training splits and a proposed output-prediction pilot. The [Python editor design](python_editor.md) specifies the planned submit, output and revision loop and its execution limits.

## Evaluation and historical evidence

Use the [experiment guide](../experiments/README.md) to locate evaluation scripts, the [benchmark tracker](../experiments/BENCHMARK_TRACKER.md) to interpret comparisons, and the [review template](review_template.md) to report a run. Check the checkpoint, domain set and world model size before comparing scores.

Earlier records include the [Session 18 snapshot](archive/current_state_s18.md), [Session 36 review](archive/PROJECT_REVIEW_S36.md), [absorption learning plan](archive/absorption_roadmap.md), [ControlEnv migration review](../experiments/MIGRATION_REVIEW.md) and [sandbox writing sample](../experiments/transcripts/sandbox_writing_output.md).

## Session coverage through Session 87

Read the [chronological review](SESSION_REVIEW.md) for decisions, benchmark changes and unresolved questions.

The [archive](session_archive.md) covers Sessions 1–50. The [main log](../SESSION_LOG.md) begins with Session 51 and displays the newest entry first. Sessions 60 and 61 share an entry.

Sessions 67, 68, 71, 73, 85 and 86 are retrospective reconstructions. Each entry links to its sources. Commits name Sessions 67, 68 and 71 directly. Session 73 had only a commit pointer. Its entry retains the discrepancy between the heading and commit dates. Project notes identify Sessions 85 and 86, whose dates are inferred from the corresponding commits. The Session 86 experiment outcome remains unverified.
