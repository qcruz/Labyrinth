# Outgoing capacity review · 30 December 2026

At action 15,386 the saved graph contained 4,973,728 links. A read-only simulation applied the proposed 5% node trim before ranking outgoing links. All 1,481 removals came from the 14,458 mature inactive candidates. No activated or credited node was removed. The edge comparison below isolates the 640-link capacity limit, before additional percentage cuts.

## Which links lose capacity competitions?

Across 1,990 sources over capacity, 10,741 outgoing links had positive activation-use credit. The cap would remove 1,587,507 links in total. The same graph was ranked three ways with ties resolved by lag and destination ID.

| Ranking | Credited links removed |
|---|---:|
| Current sleep priority applied after dividing retention by the square root of lag | 1,744 |
| Remove the lag penalty only | 360 |
| Remove the edge development bonus only | 10 |

Of the 1,744 credited links selected for removal by the current ranking, 1,456 had lags above three ticks, 313 had at least ten hits and one had more hits than misses. A positive credit indicates past contribution. It does not establish high reliability or unique future value.

The age bonus had the larger effect on this snapshot. A new link can gain up to 0.05 of remaining headroom after the lag penalty. This lets recent links outrank older links with weak evidence. Removing the bonus may protect established links at the cost of future discoveries. Compare later prediction and reuse on matched snapshots before changing the equation.

## Next run

Keep the current edge ranking and caps. Use 5% node trim and 4% outgoing trim every 1,000 actions. Check whether access recovery in appendNovel reduces repeated selection of rarely observed literals. Distinguish repeats originating from appendActiveCompound. Check both changes separately before attributing progress to either.
