# Continual Learner documentation

[Labyrinth](../README.md) is the project codename. Summer stores knowledge, Talk selects actions, and TextGen generates text. Together they form Summertalk.

## Goals and plans

- [Project principles](../CLAUDE.md#primary-goals) describe the goals and constraints. [Milestones](../MILESTONES.md) define how to measure progress, including whether a fixed action network improves as the world model grows.
- [Project roadmap](../ROADMAP.md) records the existing priorities. Its score table is a Session 81 snapshot. The [training roadmap](TRAINING_ROADMAP.md) describes difficulty progression as of Session 77.
- [User design notes](research/user_design_notes_2026-10-27.md) and [architecture review notes](research/architecture_review_notes.md) capture proposals from October 27. Check the [session log](../SESSION_LOG.md) for later decisions. [Deferred ideas](deferred_ideas.md) records proposals set aside.

## Implementation and research

| Area | References |
|---|---|
| Agent architecture | [Architecture specification](ARCHITECTURE_SPEC.md) covers the Session 78 baseline with later head revisions. [World model research](architecture_rnd.md) records experiments and alternatives. |
| State and scoring | [Signal analysis](WM_SIGNALS.md), [state scoring design](WM_STATE_SCORING.md) and [signal audit procedure](SIGNAL_AUDIT.md) |
| Actions and tasks | [Control registry](CONTROL_TOKENS.md), [control testing](control_token_testing.md) and [environment catalog](ENVIRONMENTS.md) |
| GenTrain | [Design](GENTRAIN_DESIGN.md), [difficulty report](gentrain_question_report.md) and [questions by tier](gentrain_questions_by_tier.md). The reports describe the database when generated. |

## Evaluation and historical evidence

Use the [experiment guide](../experiments/README.md) to locate evaluation scripts, the [benchmark tracker](../experiments/BENCHMARK_TRACKER.md) to interpret comparisons, and the [review template](review_template.md) to report a run. Check the checkpoint, domain set and world model size before comparing scores.

Earlier records include the [Session 18 snapshot](archive/current_state_s18.md), [Session 36 review](archive/PROJECT_REVIEW_S36.md), [absorption learning plan](archive/absorption_roadmap.md), [ControlEnv migration review](../experiments/MIGRATION_REVIEW.md) and [sandbox writing sample](../experiments/transcripts/sandbox_writing_output.md).

## Session coverage through Session 87

The [archive](session_archive.md) covers Sessions 1–50. The [main log](../SESSION_LOG.md) begins with Session 51 and displays the newest entry first. Sessions 60 and 61 share an entry. Five session numbers lack dedicated entries. The sources below establish some of the work done, but do not establish complete outcomes or decisions.

| Session | Available evidence |
|---|---|
| 67 | [Option indexing, difficulty settings and baseline corrections](https://github.com/qcruz/Labyrinth/commit/647c12ce0356d8a3dcab2532b6b9290c1774aafd) |
| 68 | [Control signals, token IDs, scoring and dashboard changes](https://github.com/qcruz/Labyrinth/commit/14081d9a5c78222ac77fdc63854a79a81ed7d956) |
| 71 | [Signal and benchmark changes](https://github.com/qcruz/Labyrinth/commit/7fe4cde5719ac0cf6abc1d632e2638bd26b89f28), [answer index correction](https://github.com/qcruz/Labyrinth/commit/4797920b9edc29d851b62beecab40bcf20e9e1fb), [generation and WikiComp changes](https://github.com/qcruz/Labyrinth/commit/3c3a53b18372e1006af69fc7c2f865f9e95d7410), [unknown tokens and sleepstate](https://github.com/qcruz/Labyrinth/commit/2fe9acd6a4128f780db5086e5644997c3fe71915) |
| 85 | The [architecture specification](ARCHITECTURE_SPEC.md) dates the closed-loop design and growth signal to S85. See the [initial implementation](https://github.com/qcruz/Labyrinth/commit/500485fccc698a7ef8e8b62fb8ccd3a8b2ad0be7). |
| 86 | The [testing notes](control_token_testing.md) date the control comparison to S86. See the [experiment setup](https://github.com/qcruz/Labyrinth/commit/847b6812ac12b475659f047d31d30e31af2ad160). |
