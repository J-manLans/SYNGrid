# Debugging

The order of a bug hunt and the tools for it. Read in debug mode. What debug mode is, and who commits the fix, is in
`AGENTS.md`; checking that a refactor kept behaviour, which is not a hunt, is in `checking-behaviour.md`.

## The hunt

A fault in a rule, which a test can state and which could quietly break again, goes through the hunt as written. A
fault seen on screen, in the renderer or the HUD, shows itself when looked at, so the eye is its check: steps 2 and 3
are the same, the report names what to look at instead of a failing test, and the fix ends with a list of what to
check by eye in human play; no test is written for it.

1. **Reproduce it as a test,** and see it fail for the bug's reason before any code changes. When the bug came from a
   run or from human play, start from what can replay it: the seed and the scenario, with `GridWorld.reset` given
   `np.random.default_rng(seed)`, or a tape through `scripts/replay/probe.py`. The committed test keeps only the steps
   the bug needs. A bug that cannot be reproduced is reported as such, with what was tried; it is not fixed by a
   guess.
2. **Find the cause from evidence:** read the code the test runs through (`code-map.md` gives the path a step takes),
   add temporary logging or set breakpoints, and run the test again. Temporary logging is removed before the fix is
   done.
3. **Report and wait:** one short message with the cause, the evidence for it and the planned fix; the fix waits for
   the owner's go.
4. **Fix only what the evidence points at,** by "A fix says the rule it restores" in `AGENTS.md`, and see the test
   pass. Then run the checks for the change ("What a change runs" in `AGENTS.md`).
5. **The test stays,** named for the rule the bug broke, so the bug cannot come back unseen.

## When the cause will not show

Reach for these in order, the cheapest first:

1. **`git bisect run`** with the failing test, to find the commit that broke it. For a change in behaviour with no
   test yet, a replay probe recorded at each commit and compared with `scripts/replay/diff.py` does the same.
2. **Hypothesis,** when the bug is "sometimes wrong": state the rule and let it try many inputs and shrink a failure to
   the smallest one. `HYPOTHESIS_PROFILE=dev` searches further.
3. **Coverage and mutmut,** to find the paths no test reaches and the tests that check nothing, as the test sweep runs
   them (`test-sweep.md`).
