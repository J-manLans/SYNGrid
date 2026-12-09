# The docs sweep

How the pass that ties the docs back together at the end of a session is run. When to offer one is in `AGENTS.md`,
"The docs sweep"; where each kind of fact belongs is its "Where things go" table, which this file checks against.

What stays out: the rules for committing, which are in `AGENTS.md`, "Commits".

## The checks

1. The roadmap and `open-questions.md` against what was done: remove finished steps and answered questions, and update
   the has-it-run cells. Then each **Built by:** and **Cases:** line
   (`grep -rn '^\*\*Built by:\*\*\|^\*\*Cases:\*\*' docs/dev/decisions`): one that names a phase whose file is gone
   is stale, one that says "nothing on the roadmap yet" is read against the roadmap and `open-questions.md`, and a
   case that is now a test leaves.
2. Decisions from the session that are missing from `decisions/`, or from the `design-decisions.md` index.
3. New terms that belong in `glossary/`, and that the index names every term in the file it is in.
4. Anything that landed in the wrong file, by the table in `AGENTS.md`. A status fact outside the roadmap's table is
   one of these, `docs/vision.md` included.
5. Size, by "How a doc grows" in `AGENTS.md`: flag any general doc past about 4,000 words (`wc -w`), and any trap
   in `AGENTS.md` that no longer applies; how to shrink a general doc is the owner's call. `AGENTS.md` weighs most,
   since every session reads it in full, and steps in it with a clear moment to read them move to `procedures/`.
   The files in `codebase-ideas/` are not counted, since the folder has no size limit and check 6 keeps it short. A
   `glossary/` file past 1,000 words and a `decisions/` file past 2,500 are cut without asking, by the rules in
   `glossary/README.md` and `design-decisions.md`, and the new files and their sizes are reported.
6. `codebase-ideas/`, the one time its idea files are read without the owner asking. For each idea:
   - **built:** what was decided goes to its area's file in `decisions/`, and the file and its index line go;
   - **the work has moved past part of it:** edit it to match;
   - **no longer wanted:** delete it, or move it to `archive/` when `archive/README.md` says it is worth keeping.

   Then check that the index matches the folder: one line per file, and the same "Returns when".
7. `friction.md`, reported as counts by kind, each kind with a proposed fix ("3 of …; I'd …"); the owner answers by
   number, and each entry leaves once its fix is made, in this repo or in `starters/`, or it is dropped as a one-off.
8. `noticed-away.md`: an item dealt with in the session leaves, its parts in their files.
9. Line width: run `./scripts/tidy.sh` and rewrap by hand any markdown line it lists past 120 characters. Rewrap only
   those lines, so the diff shows what changed.

Say what changed, and flag borderline calls instead of guessing. Whether something is a decision or still open, and
whether it is an idea or a problem, is the owner's to say.

## When the owner leaves

If the owner says to go ahead and leaves, do only the mechanical parts: removing finished items, moving things to the
right file, adding glossary terms. Leave a borderline call as it is and list it in the commit message, so it waits for
the owner. Then commit the docs.

## Which commit it goes in

A sweep has no subject of its own: it finishes the session's work. So it is amended into the session's docs commit,
by "Docs with no code are one commit per session" in `AGENTS.md`, "Commits", with its borderline calls added to that
commit's message. Sweep changes to docs about code under review wait with that code.
