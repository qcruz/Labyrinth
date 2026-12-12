# TextProd coding examples

## First experiment · Predict an expression's output

Start with examples from the Python tutorial on [numbers, strings and lists](https://docs.python.org/3/tutorial/introduction.html) and [data structures](https://docs.python.org/3/tutorial/datastructures.html). The [Python documentation license](https://docs.python.org/3/license.html) offers the Zero-Clause BSD option for example code starting with Python 3.8.6. Keep source links and the Python version. Restrict extraction to example code and use original prompts.

Use complete expressions and short deterministic results. This fits the current text buffer and scoring system. For example, an original prompt could be `len([4, 7, 4]) =` with target `3`. A related prompt `len(set([4, 7, 4])) =` has target `2`. Include cases where the two operations agree to test whether the model follows the operation.

- Begin with arithmetic, indexing, slicing, membership and counting. Skip examples that depend on missing variables, unordered display, external files or randomness.
- Split by exercise family before generating variations. Hold back examples with unseen inputs and distinct structures. Cap repeated templates and compare answer frequencies.
- Report exact output, containment, empty rate and reward per action separately. Compare before and after sandbox learning on a separate coding panel. Keep the primary 100-question TextProd draw unchanged during the pilot.

## Next experiment · Learn short functions

[Google Research's Mostly Basic Python Problems](https://github.com/google-research/google-research/tree/master/mbpp) provides short tasks, reference solutions and test cases. The [dataset card](https://huggingface.co/datasets/google-research-datasets/mbpp) lists 974 tasks, including 374 training tasks, and CC BY 4.0. Preserve attribution to Austin et al., the source, license link and transformation notes. Follow the [authors' split](https://raw.githubusercontent.com/google-research/google-research/master/mbpp/README.md) and use only training IDs 601–974 for learning.

Start with literal input and expected output pairs from simple assertions. Store source ID, split and transformation with each example. Parse as data and avoid executing downloaded code. For full code generation, preserve indentation, case, punctuation and newlines. The current case-insensitive containment score cannot verify Python semantics. Use separate functional tests before reporting code-generation accuracy.

## Data hygiene

The active question pool should contain one copy of each equivalent prompt and target across GenTrain and WikiComp. Distinct operands, different answers and self-contained advanced mathematics are separate cases. The December 2026 cleanup targets exact cross-source repetitions and a narrow set of sequence and missing-reference fragments. Retired rows keep their counters and can be recovered from the pre-cleanup database checkpoint.
