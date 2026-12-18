# Summertalk run review · 17 December 2026

## Before another unattended run

The v44 checkpoint at epoch 4,660 passed ZIP CRC verification and loaded on CPU. History ends at the same epoch. Preserve this baseline. No training or on-disk pruning was performed for this review.

At 4,235 the log shows 0.52 GiB free and a 254.2 MiB checkpoint, followed by 82 disk-full retry messages. From 4,250 to 4,650 free space fell from 123.40 to 90.96 GiB even as the checkpoint shrank from 233.9 to 205.1 MiB. The local project occupies about 1.2 GiB of allocated space. CloudDocs/session/i alone has about 25 GiB. Of its large files, 81 ZIPs totaling 16.96 GiB match the first 200 tensor storage names and sizes of v44. This strongly suggests retained sync copies. It does not establish ownership of every byte or the original failure's entire cause.

1. Run from a local, non-synced working directory with checkpoints, history, data and logs together. Keep Desktop as a separate backup destination for deliberate milestones only. Check the copied checkpoint hash and epoch before switching. Never manually purge CloudDocs internals.
2. In src/utils/run_io.py and scripts/train_incremental.py replace warning-only behavior with a pause before starting an epoch and before staging each save when free space is below 10 GiB plus max(512 MiB, twice the last checkpoint). Recheck while paused, preserve atomic replacement, and avoid advancing history past a failed save. Test with mocked low space and a mid-write failure. Update existing advisory-only tests. Apply the same reserve to archive writes. Budget automatic archives separately, initially 2 GiB, skipping extra archives at quota.
3. Check periodic, sandbox, milestone and final saves for duplicate writes of identical state. Keep the final save if training or sandbox updates intervened. Measure bytes written, free space and cache size over three 10-epoch blocks. Stop if unexplained loss exceeds 1 GiB per block. Verify restart from the resulting checkpoint.

## Sleep and memory

The dashboard's 15,000 setting triggers ranked pruning at sleep before a training block. It leaves 95% capacity. The trainer can save a larger graph during or after the block. With no node pressure, there is no independent edge ceiling. At capacity the ranked branch replaces the inactivity sweep. Consolidation and byte chunk promotion happen first. The byte shutter bypasses ordinary decomposition. The last logged sleep added 1,000 consolidated edges and 71 recomposed nodes. Track their survival and reuse at the next sleep.

Sequential in-memory experiment on epoch 4,660, CPU torch.save into BytesIO, Python seed 42. First run normal sleep, then apply capacity.trim successively with the byte alphabet protected and refresh the shutter. This measures storage only.

| Stage | Nodes | Directed primary edges | Compounds | MiB |
|---|---:|---:|---:|---:|
| Loaded | 17,250 | 1,186,644 | 9,269 | 213.18 |
| Sleep at 15k | 14,250 | 1,128,261 | 9,271 | 207.15 |
| Trim at 12k | 11,400 | 1,071,846 | 8,775 | 200.72 |
| Trim at 8k | 7,600 | 961,289 | 6,678 | 189.12 |

Proposed first experiment, not production defaults

- In src/world_model/capacity.py trigger on either 15,000 nodes or 1.2 million directed primary edges independently. Target 95% of each breached limit. Preserve reverse pairs, protected symbols and controls. Give parallel links a separate budget after measuring their count, since 22,647 split keys can each hold multiple links. Track sequence membership bytes and total serialized size too.
- In token_graph_world_model.py enforce budgets after creation passes. In train_incremental.py check at safe episode boundaries and before every save even with sleep disabled. Never remap IDs during live rollouts. For a strict intra-episode ceiling, defer new admissions at the allocation sites until compaction. Test edge-only overflow, node-only overflow, protected vocabulary, split links, stale indices and reload.
- Compare normal sleep against capacity-only, then disable transitive consolidation alone and byte promotions alone. Measure fixed-panel scores before and after sleep, new link reuse, chunk churn, peak RAM and elapsed time.

## Capability per unit of storage

| Epochs | Mean TextProd epoch score | Mean epoch reward correlation | Mean seconds/epoch |
|---|---:|---:|---:|
| 4,161–4,260 | 15.83% | 0.070 | 24.1 |
| 4,261–4,360 | 11.77% | 0.075 | 20.4 |
| 4,361–4,460 | 11.79% | 0.103 | 15.5 |
| 4,461–4,560 | 11.08% | 0.145 | 13.1 |
| 4,561–4,660 | 9.96% | 0.039 | 20.4 |

The first window spans recovery and a capacity change. These are training scores across varying prompts. The last ten complete sandbox comparisons recorded 11 fewer correct responses after updates across changing panels. Neither series isolates pruning or establishes generalization.

1. Freeze an unseen evaluation panel covering exact recall, novel combinations, delayed retention after interference, and short code or text generation. Hold out by source and prevent evaluation writes. Score exact answers and partial credit separately. Include a retrieval-only baseline and a graph-disabled policy.
2. Fork the same baseline independently for each graph test. Compare unchanged, 15k/1.2M, 15k/600k, then 8k/600k and 8k/300k. Measure immediately and after equal training steps on identical streams. This separates edge density from vocabulary size.
3. scripts/train_focused.py builds two separate 96-wide, two-layer, four-head transformers for policy and scoring. Each state contains about 550k tensor elements including buffers. Test a shared 96-wide encoder with separate heads, then shared 64-wide two-layer and one-layer variants. Train architecture comparisons from scratch including the dual baseline with matched graph initialization, examples and update budgets. Avoid reusing incompatible optimizer moments. Check for policy/scoring interference.
4. Screen with three paired seeds. Report score by task, before/after learning, forgetting, latency, RAM, serialized bytes and writes per 100 epochs. Shortlist the smallest configuration within two percentage points of the baseline on each core task with no worse forgetting, then confirm with more seeds if uncertainty overlaps the margin. Require improvement over retrieval alone on novel combinations before claiming a learning advantage.
