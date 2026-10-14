# Sandbox Writing Output — Session 28

## Milestone: First Writing Output (5-game training, 200 eps)

### Conditions
- **Training**: 4 standard domains + 5 games (RPS, TicTacToe, NumberGuessing, CoinPrediction, CardWar)
- **Episodes**: 200 per domain
- **Sandbox steps**: 200
- **WM**: 344 nodes (facts starter library)

### Writing Output
```
the the the the the the and the and the the the the and the and
```
(16 tokens written at steps 35-50 on the writing page)

### Sandbox Behavior Summary
| Metric | Standard (4 domains) | + 5 games (200 eps) |
|--------|---------------------|---------------------|
| Pages visited | 3/5 | **5/5** |
| Unique actions | 16 | **52** |
| Absorptions | 138 | 19 |
| Game attempts | 55 | 151 |
| Tokens written | 0 | **14** |
| Nav actions | 1 | **5** |

### Activity Breakdown (5 games, 200 eps)
- home: 18%
- reading: 54.5%
- game: 4.5%
- converse: 14.5%
- writing: 8.5%

### Page Transition Pattern
Extensive exploration — agent visits all 5 pages (home, reading, game, converse, writing) and actively navigates between them. 36 home visits indicate a recurring exploration loop:
home -> reading -> home -> reading -> ... -> converse -> ... -> writing -> ... -> game

### Interpretation
- Game training teaches the AN to evaluate options and explore — this transfers to sandbox as diverse page navigation
- Writing page reached for the first time; output is repetitive ("the the the...") but represents the agent choosing to produce tokens
- 5 games at 200 eps is the current sweet spot — 8 games at 100 eps causes interference (TicTacToe 65->26%, CardWar 47->0%)
- The agent's sandbox behavior is EMERGENT — zero reward in sandbox, all learned from game training transfer
