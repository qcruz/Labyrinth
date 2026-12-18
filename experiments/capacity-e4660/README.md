# Fixed graph experiments at epoch 4,660

The original v44 checkpoint remains unchanged. Each paired run loaded it independently. The 100-question panel is frozen from the active TextProd pool. These questions may have appeared in training. Use this panel to detect regressions, then use unseen sources for a generalization claim.

| Trial | Nodes after | Directed links including parallel links | Matches | Exact |
|---|---:|---:|---:|---:|
| Baseline | 17,250 | 1,209,295 | 21 | 0 |
| Full sleep, 15k / 1.2M | 14,250 | 1,127,334 | 21 | 0 |
| Ranked trim alone, 15k / 1.2M | 14,250 | 1,140,000 | 21 | 0 |
| Full sleep, 15k / 600k | 14,250 | 570,249 | 18 | 0 |

A text match allows extra output around the target. Both larger trials preserved all 21 successes. The smaller trial lost three and gained none. The original checkpoint predates exposure counters. Only subsequent training can test whether those counters improve retention.

## Graph rules

In the dashboard, set node and link limits independently. Zero disables that constraint. Settings apply when the next training block initializes or on manual sleep. At a full budget the model can strengthen existing entries. It skips new allocations until space opens. History packing counters report blocked attempts, which can repeat for one token. Earlier history counted primary edges only.

Sleep sweeps stale entries, ranks survivors, then consolidates. Each budget independently ramps ranked removal from zero at 80% occupancy to 5% at capacity. The higher pressure increases inactivity thresholds and byte promotion requirements and reduces new transitive links. Ranked pruning groups reverse edges with their parallel branches. It preserves controls and the byte alphabet. Dense reindexing changes node IDs. The 472-value context layout is unchanged.

Utility combines frequency, recency, stability, strongest incident link and decaying context exposure. Direct packing selects 48 active nodes and 32 links at most. Exposure is evidence of use, not proof of reward. Watch for exposure bias against rare knowledge. The budgets cover graph entries only. Sequence postings and total storage remain separate concerns.

## Reproduce from the project root

    python3 -m scripts.capacity_trial --panel experiments/capacity-e4660/panel.json
    python3 -m scripts.capacity_trial --panel experiments/capacity-e4660/panel.json --mode rank-only
    python3 -m scripts.capacity_trial --panel experiments/capacity-e4660/panel.json --links 600000
    python3 -m scripts.architecture_trial --seeds 11 22 33

Additional sleep modes include no-transitive and no-promotion. The scripts run in memory. Use a trusted checkpoint. Pin PYTHONHASHSEED across reruns to reduce set-order differences. The initial runs used the shell default.

## Architecture screen

One pass per seed over eight synthetic facts, then eight interference facts. Recombination uses a prompt variation and the code test is a one-token completion. Neither measures broad capability. The fresh models use direct packing and run on small graphs well below the ceilings.

| Model | Unique parameters | Eight-way recognition across 24 attempts | Free recall after sleep |
|---|---:|---:|---:|
| Two 96-wide networks | 1,098,960 | 6 | 0 |
| Shared 96, two layers | 549,577 | 1 | 0 |
| Shared 64, two layers | 349,321 | 2 | 0 |
| Shared 64, one layer | 299,337 | 2 | 0 |

Chance expectation is three recognition hits per 24 attempts. The shared models tie the encoder and auxiliary modules, retaining separate option readouts. This is a smoke test. Keep the dual model for training until a longer matched comparison establishes useful recall. Next test 900k links on the same panel and track exact output, delayed retention and blocked allocations across repeated sleep cycles. See paired.json and architecture.json for individual results.
