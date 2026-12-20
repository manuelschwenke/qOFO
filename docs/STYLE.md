# qOFO code style (draft for the author's confirmation, 2026-12-20)

Derived from the style template `optimisation/miqp_solver.py`, as edited by the author on 2026-12-18/20, and from
the author's decisions of 2026-12-20: no formatter (D8); comments keep only the reason (S1).

Phase 4 applies this guide package by package, one commit each, with the gate after each package. It changes only
form: docstrings, comments, layout and names, never logic. Items marked **(confirm)** are inferences from the
template that need the author's yes.

## 1. Module docstring

The template's order:

```
"""
MIQP Solver Module
==================

This module provides ... (what the module is for, 1–3 sentences).

<the method, with the formulation in plain-text maths if the module implements one>

The file contains two dataclasses, one class and two functions:
- MIQPResult: An immutable dataclass containing the solution and solver status.
- ...

References
----------
[1] M. Schwenke, "Coordinated Reactive Power and Voltage Control across Operator Boundaries: ...",
    Dissertation, Technische Universität Darmstadt, 2027, Chapter 4.
[2] ...

Author: Manuel Schwenke
Date: 2025-02-05
"""
```

- **Title:** Title Case, underlined with `=` of the same length.
- **Contents list:** one bullet per public class and function, plus important private ones, in the form
  `- Name: what it does.` The author added this list to the template.
- **References:** the dissertation first, with chapter and equation labels (`eq:ofo_miqp`). Then the author's
  publications, then external sources.
- **Author/Date (confirm):** `Author: Manuel Schwenke` and the module's creation date. Many modules today say
  `Manuel Schwenke / Claude Code (date)`. Should those keep the co-author, or follow the template?

## 2. Docstrings (NumPy style)

- **Class:** a one-line summary, a blank line, what the class contains or does, then `Attributes` with
  `name : type` lines and indented descriptions.
- **Function or method:** a one-line summary, a blank line, details if needed, then the sections that apply:
  `Parameters`, `Returns`, `Raises`. Optional parameters end with `(default: <value>)`, and the value must match
  the signature.
- **Short private helpers:** may use a compact docstring of two or three sentences in prose, as
  `_assert_finite_problem_data` does.
- **Thesis link:** where code implements an equation of the dissertation, the docstring names it by label and
  states any difference from the code. Example: "with alpha = 1 and g_u = 0 ... exactly eq:ofo_miqp".
- **Symbols:** state how code names map to thesis symbols. Example: "grad_f is the feedback gradient
  ∇_u^fb Φ(k)".

## 3. Comments

- **Give the reason, not a narration of the code.** For example: "Gurobi first: SCIP returned
  `optimal_inaccurate` ...".
- **No dated history in code** (S1). The dated story belongs in `docs/daily_log`. A date stays only where a past
  result depends on it.
- **Plain words:** "contains", not "encapsulates". British spelling: optimisation, initialise, licence,
  behaviour.
- **Code names in inline comments, Greek letters in docstring formulas (confirm).** The author changed
  `α·g_u` to `alpha·g_u` in an inline comment and kept α in the docstring formulas.
- **Thesis references:** by label and reference number, e.g. `(eq:ofo_input_constraints in [1])`, not by the
  equation numbers of a paper.
- **Block headers (confirm):** the template uses both `# Build weight matrices` with a `# ─────` underline and
  `# --- Per-variable weight overrides ---`. Proposal: the underlined form for major blocks, plain `# Text` for
  steps.

## 4. Code

- **Type hints** on every signature, with `-> None` for procedures. Use `Optional`, `List` and `Union` from
  `typing`, and `NDArray[np.float64]` from `numpy.typing`. Existing annotations are not rewritten only for
  style.
- **Naming:**
  - snake_case for functions and variables, CapWords for classes, UPPER_CASE for module constants;
  - a leading underscore for private names;
  - matrix names as in the formulation: `G_w`, `H_tilde`, `grad_f`;
  - units as suffixes: `_s`, `_mw`, `_mvar`, `_pu`.
- **Data containers:** dataclasses, frozen for results. Validation goes in `__post_init__` and raises
  `ValueError` with an f-string that names the field and the expected shape or value.
- **Errors:** specific exceptions with a message that locates the problem, e.g. the field name and the first
  bad index. No bare `except`.
- **Layout (no formatter, D8):**
  - 4-space indentation;
  - lines of about 100 characters, longer only for formulas;
  - two blank lines between top-level definitions, one between methods;
  - hand alignment where it helps reading, as in the `fields` dict;
  - single quotes for keys and identifiers, double quotes for messages (confirm).
- **Imports:** standard library, then third-party, then qOFO; one per line for names from qOFO modules.

## 5. What Phase 4 will not do

- Rename public names that pickled run outputs or thesis-side scripts use (the pickle-compatibility table of
  Phase 3).
- Change behaviour, defaults or numerical code.
- Reformat files wholesale.
