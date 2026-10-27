# User Design Notes — 2026-10-27

Notes from user for review and potential integration into project structure.

## Novelty Head — Design Focus

- Use novelty head to filter queries and other control tokens
- Proposed signal components:
  - **Inverse recency** — tokens not seen recently score higher
  - **Inverse occurrence** — rare tokens score higher
  - **Sparse local WM neighborhood** — tokens with fewer neighbors (less connected in the graph) score higher as novelty indicators
- Goal: predict which action is most likely to lead to observing new or rare tokens

## Memory Testing

- Observe how well recency signals can be used by the model to reconstruct exact conversations/data not currently in context
- Tests the WM's ability to serve as episodic memory, not just semantic knowledge

## Control Token Ideas

- **Rephrase/format**: Passes context to TextGen with a format indicator, gets the context filled back cleaned up and ready to submit
  - Open question: does context get read to world model on submit?
- Main objective for control token design: **generalized cross-interactable functions which cover all potential context transformations/computations that may be needed**
- Every control token should be a universal primitive applicable across domains
