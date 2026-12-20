# 2026-12-18 — `main` brought up to date; cleanup proposal for thesis reproducibility

**Why:** `main` was at c23e67b (2026-10-21), 406 commits behind the newest code. The author wants a clean codebase
that reproduces the thesis results (`Z:\latex_diss_clone`) and asked for a check of leftover code, a style reference
file, and a restructuring proposal.

**What (no qOFO code changed):**
- `main` was fast-forwarded to daaa8af (`res/oel-rerun-2026-11-28`, 2026-11-29) and pushed to GitHub (`c23e67b..daaa8af`,
  no force-push, no merge commit).
- `.claude/CLAUDE.md` now gives the project root `Z:\Python_Projekte\qOFO` and the E5WIMI interpreter
  `F:\python_environments\qOFO_clean\python.exe` (3.12.14), and warns against the old `qOFO_GH` clone.
  - The file is tracked: git stores it as `.claude/claude.md`, which is the same file on Windows.
  - The change is uncommitted in the Z: checkout. An earlier statement that the file was untracked was wrong.
- Proposal, inventory and the analysis scripts: `docs/architecture/2026-12-18_cleanup/` (`README.md`, `inventory.md`,
  `analysis/`). The method: provenance blocks and figure-data folders of the thesis → entry scripts → static import graph
  of `main` plus the K3 branch; 743 November `config.json` files against the `MultiTSOConfig()` defaults.
- Style reference for the author's edit: `optimisation/miqp_solver.py` itself, in the Z: checkout. The author
  started editing it there at 11:18. A copy placed in `docs/` was removed again, so only one version exists.
  The original is blob 0ebdae30.

**Result:**
- Two pieces of thesis code are not on `main`:
  - the Ch 8 modal resync, an uncommitted working tree in `F:\qOFO_pf_resync`;
  - the Ch 11 K3 campaigns, on `res/ch11-k3-gv-2026-11-26`, with one trivial `opf_rect.py` conflict.
- 44.3k of 146.9k code lines are unreachable from every thesis entry script.
- 90 config features are switched on by no run.
- SBX-H is active by default in every run. Whether removing it changes nothing is a hypothesis, to be tested.

**Open:**
- The author reviews and edits the style reference.
- Decisions D1–D8 of the proposal.
