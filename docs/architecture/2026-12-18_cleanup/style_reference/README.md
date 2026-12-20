# Style reference: `optimisation/miqp_solver.py`

**The reference is the real file:** `Z:\Python_Projekte\qOFO\optimisation\miqp_solver.py`, in the Z: checkout.
- You started editing it there at 11:18 on 2026-12-18 (line 92: "encapsulates" → "contains").
- The copy that was in this folder has been removed, so there is only one version.
- The original is git blob `0ebdae30`: the version on `main` and on the cleanup branch, last code change ac8b52f
  on 2026-10-22.

**Your step:** check the file and edit it until it reads the way you write code. When you are done, tell Claude.
- Claude diffs your version against blob `0ebdae30`, writes `docs/STYLE.md` from the differences, and shows it to
  you before applying it anywhere.
- Your edit stays uncommitted until you say otherwise.

Keep the behaviour the same (the edit is about form). If you see a logic change you want, note it as a comment;
it goes into the cleanup as a separate, tested change.

## Where the constructs are

| Lines | Construct |
|---|---|
| 1–31 | module docstring (formulation, references, author/date header) |
| 33–44 | imports, optional-dependency guard |
| 47–85 | frozen dataclass `MIQPResult` with properties |
| 87–247 | dataclass `MIQPProblem` with validation in `__post_init__` |
| 249–336 | class `MIQPSolver`: class constants with a dated history comment, cache, `__init__` |
| 337–670 | public `solve`, private `_select_solver`, `_solve_qp`, `_solve_miqp` (CVXPY model building) |
| 673–921 | module functions `_assert_finite_problem_data`, `build_miqp_problem` |

Lines 1–400 already contain every construct; editing those is enough if the whole file is too long.

## What your edit decides

- Module and function docstrings: numpy sections (`Parameters`, `Returns`, `Raises`) or shorter; units; math in
  Unicode (σ, ∇, H̃) or ASCII/LaTeX; references (the docstring still cites the PSCC 2026 paper).
- The `Author:` / `Date:` header (186 files have one).
- Comments: dated decision history in code (for example the 2026-07-17 / 2026-07-21 solver note; 1,330 dated
  lines in the codebase), or rationale only with the history in the daily log.
- Type hints: `Optional[str]` / `List[int]` or `str | None` / `list[int]`.
- Names: mathematical (`G_w`, `H_tilde`, `grad_f`) or descriptive.
- Layout: line length, blank lines, section separators, order of members.
