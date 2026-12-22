# Starting examples for new checkpoints

Open **Experience library → New pretrained checkpoint** to archive the current run and initialize a fresh encoded checkpoint. **New Encoded Checkpoint** skips library fitting. Both paths load the saved World Model sources first. To start with an empty graph, clear all sources and save the configuration. Restores retain the archived graph. Both leave training stopped. If the dashboard was already open during the update, restart its server to load the new endpoint behavior.

TextProd automatically records voluntary exact answers when the target was absent from the text prompt. Each example contains the observed context and candidate tensors and the chosen action at each step. An exact selected draft can also supply a scorer example. The local SQLite library in `data/start_examples.sqlite3` survives checkpoint replacement. Keep it with the project when moving or backing up. The active library holds at most 6,000 distinct prompts and 2 GiB of serialized examples. The Library tab shows eligible prompts, how many carry the current version tag, actions and payload size. SQLite keeps freed pages for reuse, so its file may remain larger.

Current TextProd round examples take priority, followed by prior encoded examples and then convertible direct examples. Only explicitly supported versions are eligible. Within each version, recent successes take priority. A shorter success replaces a longer one, a scored draft breaks ties, and an equally good success refreshes the saved tensors and recency. Existing records predate version tagging and keep their original representation until refreshed. The active selection excludes retired labels. Each accepted write also removes up to 32 obsolete records so migration can proceed during training without a full database rewrite.

The initializer fits the new action network for six passes over compatible examples and fits the scoring network only when labeled drafts exist. Fitting preserves the initialized graph. Training counters start at zero and PPO optimizer state starts fresh. For the [sandbox-only comparison](SANDBOX_ONLY.md), clone the same initialized artifact so random corpus sampling cannot change the starting graph. Neither manual nor automatic Sleepstate uses the library. No validation split, reflection update or reward-based selection runs in the live collection path. Older frozen offline trials remain separate.

## First comparison · 19 December 2026

Twelve of 41 saved E3105 recipes could supply exact action traces on a frozen graph. These 28 steps were the starting set. New successful routes save their original tensors directly. The test used seed 42, identical initial weights and a shared panel of 200 distinct active text prompts outside the starting set. The two policies used the same available controls with Python and media generation disabled for evaluation. The graph was reset between models. There were 188 questions with the target absent from the prompt.

| Test | Blank | Pretrained |
|---|---:|---:|
| Greedy exact | 0/200 | 0/200 |
| Greedy empty | 200/200 | 200/200 |
| Sampled exact | 1/200 | 0/200 |
| Sampled forced submissions | 126/200 | 42/200 |
| Sampled empty | 104/200 | 116/200 |
| First online epoch exact | 0/160 | 0/160 |
| First online epoch forced submissions | 107/160 | 47/160 |

The one-epoch trials used isolated copies with identical starting databases and seeds. Training can sample different questions as the trajectories diverge. The pretrained model submitted sooner, including immediate empty submissions under greedy selection. This small pilot showed no accuracy advantage. To repeat the paired epoch-zero evaluation against the current library, run `PYTHONHASHSEED=0 python3 -m scripts.compare_starts` in the project directory. It does not install a checkpoint or start training.

## Older offline Action Network trials

These programs run separately from the trainer. Use a new local directory for each run. The collector copies a trusted checkpoint once, records its SHA-256 digest, and works on a disposable model. A shard contains up to 100 prompts. The manifest marks a complete collection. The retrieval set links to the frozen source file, so keep the two directories together.

## Reproduce a trial

Run from the repository root. Choose a new directory for each output.

```sh
root="$HOME/SummertalkTrials/new-trial"
python3 -m scripts.experience_library "$root/text" --limit 1000
python3 -m scripts.retrieval_experience "$root/text/source.pt" "$root/retrieval" --limit 500
python3 -m scripts.pretrain_experience "$root/text" "$root/ranker" --kind scorer --epochs 6
python3 -m scripts.pretrain_experience "$root/retrieval" "$root/lookup" --epochs 12
python3 -m scripts.evaluate_experience "$root/retrieval" "$root/lookup"
python3 -m unittest scripts.test_experience_library
```

The collector stops at the requested number of verified text matches or when the eligible pool is exhausted. While it runs, use --parts N on the pretrainer for a pilot using N completed shards. Collection and training times are distinct. Reuse the same library for repeated updates. Keep the active trainer separate. No command above installs weights, restores a checkpoint, or sends examples to a service.

## Reading the data

TextProd history contains success counts. Replays reconstruct demonstrations from the frozen graph using a bounded, text-only set of controls. Each trial starts from a clean buffer and prompt activation. ProbeEnv avoids recording answers in the question database. Packed policy features are the control options available to the agent. Search includes scripted paths and allowed greedy actions. Replay tests shorter subsequences and prioritizes exact output, fewer extra characters, then fewer actions. Results are shortest among the tested alternatives at equal precision. Historical actions and global optimality are unknown.

Each successful record stores the question, split, output, tested alternatives, packed observations before each control, action index and name, immediate reward, remaining steps, post-action context, buffer, token staging area, activation changes, familiarity and eight fingerprint values before and after. The graph remains frozen between examples. No persistent edge or node changes are learned during replay. Tensors use FP16 on disk. Control identifiers are restored from names before fitting. Labels and post-action observations are excluded from the policy input.

The scoring bank uses the correct answer and known vocabulary distractors in shuffled order. The most highly ranked wrong alternative is identified. Candidate features use the environment scoring path. This measures supervised recognition among supplied choices. Generated drafts in live open production may have a different distribution. The pretrainer defaults to exact policy responses only. The --include-partial switch is for ablation and admits long responses containing the target.

The separate retrieval exercise asks for the most frequent preceding or following word of an anchor in retained indexed sequences, with unique support of at least two observations. It excludes prompt answers. Both directions, direct output and each single-action deletion must be tested. The expected four actions stage the anchor, navigate, write the activated answer, and submit. A positive example requires the opposite direction to fail. Holdout uses the anchor, so both directions stay together. This tests known graph operations on unseen anchors. The graph already contains the associations.

## Evaluation

Use --kind policy, --kind scorer or --kind both. The default initializes both ANs from scratch. --resume-source starts with the frozen AN weights and new optimizer states. The policy loss is action cross-entropy plus 0.2 times mean squared error on direction and novelty forecasts. The scoring loss is candidate cross-entropy. Training groups identical option counts for batching. The metrics file contains pre-training and per-epoch validation scores. Text prompts are grouped by normalized text. Source documents and templates can overlap.

Autonomous evaluation runs greedy controls for up to six steps. An unsupported action or a failure to submit counts as incomplete. The scoring network stays fixed in this policy test. The metrics for individual demonstrated actions and exact end-to-end answers are different. Run separate end-to-end tests before using experimental weights in continual training.

## Checking transfer and forgetting

For a separate test of the learned procedure, use --fresh-anchors 200. This samples distinct anchor words outside both the training and validation sets from the same indexed graph. The sampling filters require a unique most frequent neighbor with at least two observations and a surviving edge. The evaluator does not test solvability before sampling. Use --panel to evaluate a text-only subset of a separate JSON panel. The bounded evaluator treats actions outside its supported subset as incomplete, including unavailable Python and generation tools. Counts should only be compared against the same evaluator and panel.

The optional retention run distills the source policy's probabilities on unrelated saved states alongside lookup demonstrations. Only the text training split is used. Passing --exclude-panel removes its normalized prompts from retention. The retention loss uses the frozen source policy on the saved inputs, without treating past actions or partial matches as correct targets.

```sh
panel=experiments/capacity-e4660/panel.json
python3 -m scripts.pretrain_experience "$root/retrieval" "$root/mixed" --resume-source --kind policy --epochs 6 --retain-text "$root/text" --retain-parts 10 --exclude-panel "$panel"
python3 -m scripts.evaluate_experience "$root/retrieval" "$root/mixed" --fresh-anchors 200
python3 -m scripts.evaluate_experience "$root/retrieval" "$root/mixed" --panel "$panel"
```

These outputs are AN state dictionaries for offline experiments. They do not include a training optimizer or world model. Keep the original source file for reproducibility. Avoid deserializing untrusted checkpoints.
