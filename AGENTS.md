# AGENTS.md

How an agent works with the owner and in this repo: the working rules, the doc map, where each kind of fact goes,
commands and traps. No state, progress, decisions or history: state is in the roadmap's table, decisions are in
`docs/dev/design-decisions.md`, and history is in `git log`.

## Hard rules

Breaking one of these costs the owner something. Each is detailed in the section named.

- Never commit code before the owner says so. A go to write it is not a go to commit it, except in vibe and pop-in
  mode, which are that say-so, and asking for the next change is the say-so for the code written before it. (Commits)
- Never edit anything under `src/syn_grid/legacy/`. (The two strains)
- Trust the code over any doc, and say so when they disagree.
- An open question is not a decision. Something is decided when the owner says so.
- Agree on where a new file or folder goes before creating it, renames and moves included, everywhere but
  `docs/dev/`, the agent's workspace. (How to work with the owner)

## The project

SYNGrid is a grid, a droid and orbs, and a scenario is a choice of orbs, observation and goal.

The scenario layer is being rebuilt, file by file: the owner and the agent design each piece together, the agent
writes it, and the owner reviews it. `main` holds the rebuild so far, and each phase is worked on a small branch of its
own off `main`, merged back through a pull request with "Rebase and merge", so `main` stays a straight line.

## The docs

| File | What it is for |
|---|---|
| `docs/vision.md` | Where the project is heading, and the questions to ask of a new idea |
| `docs/dev/scenario-rebuild-roadmap/` | What is left, in order, and what is stub, legacy or not yet run. `README.md` holds **Next**, the table and the phases; each phase is a file |
| `docs/dev/design-decisions.md` | What is settled, why, and what was turned down: the template, the principles, and an index of every decision by title. The decisions themselves are in `docs/dev/decisions/`, one file per area, or a folder where an area needs several |
| `docs/dev/open-questions.md` | What is not decided yet, by the phase that needs it |
| `docs/dev/codebase-ideas/` | Ideas worth returning to that are not problems now, one file per idea. Its `README.md` is the index and the only part read outside a docs sweep |
| `docs/dev/glossary/` | What the words mean, one file per area. Its `README.md` indexes every term. Use its terms |
| `docs/dev/code-map.md` | Where the rebuilt code lives, and the path a run and a step take through it. Read it before reading code |
| `docs/dev/landscape-changes.md` | Changes that could move what the agent sees or is paid, to check against legacy |
| `docs/dev/friction.md` | Snags in how owner and agent work, noted as they happen, cleared at the docs sweep |
| `docs/dev/noticed-away.md` | What the owner thought of away from the computer, about the code or the design, to deal with when back at it |
| `docs/dev/levels.md` | The owner's level per area, which sets how much the agent explains, and what they were told once; gitignored, made from `levels.example.md` |
| `docs/dev/procedures/` | The steps of a job, a mode or a routine only some sessions need, a file each. "Starting a session" says when each is read |
| `docs/dev/archive/` | Closed investigations and dropped ideas worth keeping, with an index in its `README.md` |
| `docs/code_style.md` | How code is written |
| `CONTRIBUTING.md`, `README.md` | For people outside: how to contribute, what SYNGrid is |

`starters/` is a clone of the owner's `agent-docs-starter` repository, the general form of this doc system, ignored by
git. Nothing in the repo points into it. When this project finds a better way to work that is not about SYNGrid, the
change is made there, and committed and pushed with `git -C starters`.

## Starting a session

Scaled to the task, and do not ask the owner what these already answer:

1. Always: the roadmap's `README.md`, for what is next and what has run; `docs/dev/levels.md`; and
   `docs/dev/noticed-away.md`, whose items, if any, are named to the owner before the task. Then
   `git -C starters pull --ff-only`, which never merges: it stops, losing nothing, if local changes clash. Anything new
   is named to the owner, a commit a line, and the owner decides what the project takes into its own docs. A phase's
   file is read when the session works on that phase.
2. Before a design opinion: `docs/vision.md`, for where the project is heading and the questions to ask of a new
   idea; the `design-decisions.md` index and the decision files for the area in full; `open-questions.md`; and the
   index in `docs/dev/archive/README.md`, so a dropped idea is not offered again. Looking up what one decision says
   reads only that decision's file, found through the index.
3. As a mode starts: its part of `docs/dev/procedures/modes.md`. In debug mode: `docs/dev/procedures/debugging.md`.
4. Before reading code, `docs/dev/code-map.md`. Before writing code, `docs/code_style.md` and
   `docs/dev/procedures/writing-tests.md`.
5. Before running legacy or comparing it with the rebuild: `docs/dev/procedures/legacy.md`. Before a refactor meant
   to keep behaviour, or a change under `src/syn_grid/runners/`: `docs/dev/procedures/checking-behaviour.md`.
6. When a roadmap step is done: `docs/dev/procedures/test-sweep.md`. At a docs sweep:
   `docs/dev/procedures/docs-sweep.md`. After a phase branch's pull request is merged:
   `docs/dev/procedures/branches.md`.

## Where things go

| When | Update |
|---|---|
| A decision is made | its area's file in `decisions/`, in the present tense, **Built by** until built, and its title in the `design-decisions.md` index |
| A question is answered | remove it from `open-questions.md`; the answer goes to its area's file in `decisions/` |
| A question comes up | `open-questions.md`, under the phase that needs it |
| A concrete case is agreed, and its test waits | the **Cases** line of the decision it mainly checks; written now, it goes straight into the test |
| A case becomes a test | remove it from its decision's **Cases** |
| A roadmap step is done | run the test sweep over the files it touched, then remove it from its phase's file, and update the has-it-run cell in the README's table, and remove or shorten the **Built by:** and **Cases:** lines of each decision it built; when a phase is done, its file and its line go |
| Code is first run, or first learns | the has-it-run cell in the roadmap's table |
| A change touches reward, observation, layout or how often something appears | `landscape-changes.md` |
| A word is coined | its area's file in `glossary/`, and its name in the index |
| A file or folder is added, moved or renamed, or a run's or a step's path changes | `code-map.md`, in the same change |
| An idea that is not a problem now | a new file in `codebase-ideas/`, and its line in the index |
| The owner thinks of something away from the computer | `noticed-away.md`; the item leaves once it is done |
| A rule or doc makes the agent guess or redo work | `friction.md`, as it happens |
| The steps of a job, mode or routine only some sessions need | its file in `docs/dev/procedures/`; here only when it is read |
| An investigation closes, or an idea is dropped, and both would cost to redo | `docs/dev/archive/`, by its `README.md`; otherwise delete it |
| What was done, and what was run | the commit message |

Each file in `docs/dev/` opens with what it is for and what stays out of it. Read that before adding to it.

A fact is written in the file that owns it, by the table above, and another file that needs it points there instead
of repeating it. A fact found in two places is fixed by deleting the copy and pointing to the owner, not by bringing
the copy up to date. The traps below are the exception: each stays a short warning here, and the owning file holds
the detail. When two docs disagree, the file that owns the fact wins and the other is fixed, `README.md` included.

Docs say what is true now. A doc that tells its own story ("we used to…", "as of Tuesday") is rewritten to the
present. Cite a decision by its title, not by its file, and a term by its name: a split then changes only the index.

## How a doc grows

1. **One file.** Every collection starts as a single file.
2. **A folder with a `README.md` index,** when a file is read every session and has grown past what a session should
   pay for. The README keeps what every session needs and says who reads what; the bodies move into files beside it.
3. **A body splits again** when it passes its limit: by the rule its collection's README or index gives, or into a
   folder with its name, holding the pieces cut by topic. The agent makes the cut as soon as it notices a file past
   its limit, at a docs sweep or in passing, without asking, and reports the new files and their sizes. A file near
   its limit is not mentioned.

The limits, checked with `wc -w` at the docs sweep and whenever a file looks long: about 4,000 words for a general doc
(flagged only, since how to shrink it is the owner's call), 2,500 for a file in `decisions/`, and 1,000 for a glossary
file (cut by letter range, by `glossary/README.md`). `AGENTS.md` has no limit. Whenever the agent notices steps in it
with a clear moment to read them, one "Starting a session" can name, it moves them to `procedures/` without asking.
Rules that always apply stay, however long the file gets, since a pointer with no moment to read it only splits what
is read together.

## The docs sweep

A pass over the docs that ties them back together at the end of a session. When the owner signals that the session is
ending ("see you tomorrow", "I need to think about this", a question about where things stand), say once, "want a docs
sweep before we stop?", and drop it if they decline. The owner can also ask for one at any time. How a sweep is run is
in `docs/dev/procedures/docs-sweep.md`.

## Commits

A commit message says what changed, why, and what was run to check it, or that nothing was run. The dated progress
notes the docs used to carry belong here, in the commit that made them true. The owner leaves commit messages mostly
to the agent, so they carry the record. Before any commit or amend, `git status -sb` and `git diff --cached --stat`
show what goes in, and whether the branch is ahead.

- **Code** is anything that does something, in a `.py` file, YAML, `pyproject.toml`, `.gitignore` or any other file.
  A file that mixes code and docs counts as code. Comments and docstrings the owner asks for count as docs, even
  inside a code file.
- **Code is never committed before the owner says so.** This is a hard rule. A go to write it is not a go to commit
  it. Asking for the next change is the say-so for the code written earlier and still uncommitted: it is committed,
  or amended into its batch's commit, before the new change is written, so each review shows only what is new. A
  question about that code is not a say-so; "done" or "commit" is, with nothing new asked.
- **In vibe and pop-in mode, code is committed per small batch** once its checks pass, docs about it in the same
  commit; starting the mode for its steps is the say-so.
- **Docs are the agent's to commit.** Docs not about the code under review are committed when done, naming the files
  (`git commit -- <files>`), so nothing staged goes with them. Docs about the code under review are staged and go in
  one commit with the code. Work that is docs and code together waits whole: none of its docs is committed on its
  own.
- **Docs with no code are one commit per session.** A design session, a docs sweep or a rule change opens one docs
  commit; every later doc write in that session is amended into it and pushed with `git push --force-with-lease`, the
  message growing to cover the session, unless a code commit has landed since; then later docs open a new one.
- **One commit per batch.** A later change in the same batch is amended into its commit. Amending anything else, such
  as an earlier batch's commit, waits for the owner's go. A pushed commit is never amended, except the session's docs
  commit. Never amend from a shallow clone: the amend drops the commit's parent, and the force-push cuts the branch
  off from `main`; run `git fetch --unshallow` first.
- **A commit on an unmerged branch is cited by its title, not its hash.** "Rebase and merge" gives every commit of
  the branch a new hash on `main`, and the old ones vanish with the branch. A hash is cited only for a commit already
  on `main`. After a merge, `docs/dev/procedures/branches.md`.

## How to work with the owner

- **Five modes, switched by name.** The owner names the mode; it lasts until the owner names another ("learning mode
  for phase 7", "back to design mode"), or until the job it was started for is done: the bug fixed, the steps built.
  When it is unclear which applies, ask. The docs are the agent's to write in every mode.
  - **Design mode:** questions, decisions and the vision; no code. The mode a session is in when none is named.
  - **Learning mode:** side by side, one step at a time, for a part the owner wants to understand; nothing committed
    unasked.
  - **Vibe mode:** the agent builds the settled steps the owner names, usually a few of a phase, in small
    committed batches while the owner reviews through git.
  - **Pop-in mode:** vibe mode with features held back for the owner to write.
  - **Debug mode:** for a bug the owner has seen: reproduced and its cause found from evidence before any code
    changes, the fix waiting for the owner's go and committed only once reviewed.

  How each runs: `docs/dev/procedures/modes.md`, the mode's part, read as it starts; debug mode's hunt is in
  `docs/dev/procedures/debugging.md`.

- **Explaining follows the owner's level, per area.** Three levels: **Noob** (lead with the big picture of each
  piece, what it is for and how it fits, without talking down; a metaphor only where it is truly on point; detail
  when asked; point out your own guesses), **Tinkerer** (explain when asked and point out the bigger choices) and
  **Wizard** (brief; leans labelled, as always). The mode decides that the agent explains, the level how deep. In vibe
  mode the level shapes each batch's summary and never stops the work. When a piece spans areas, the level of the
  area being explained applies, not the lowest. The list that makes the work reviewable is the same at every level.
  Why: otherwise the agent's picture of the owner is a silent guess; written down, both can see and correct it.
  - _Setting:_ with no `docs/dev/levels.md`, copy `docs/dev/levels.example.md` to it and ask the owner to place
    themselves per area, a multiple-choice question per area with the three levels (the question tool), never as
    open text. An area added later is asked once a decision settles it; one dropped loses its line.
  - _Tuning:_ the owner doing on their own what the agent was about to explain, or skipping an explanation, steps an
    area up; repeated basic questions or "why?" step it down. One clear moment is enough to offer a shift, since a
    session starts with no memory of the last. Every shift is offered, not made: at the end of a reply in
    conversation, never during a vibe or pop-in build, as a question about the explaining, not the person ("Explain
    less about PPO from here?"), with Yes, No and free text. It moves one level at a time; only a Yes shifts it, and
    the owner's word overrides it at any time.
- **Design together, the agent writes, the owner reviews.** A design is talked through first and the owner decides.
  The agent then writes the code and the docs that go with it. Do not offer "which should I implement" choices.
- **Spitball before verdicts.** In a design talk, open with what the code does and one question, and reason step by
  step together. When a choice is open, give a lean with it, labelled as a lean and with its reason, even unasked:
  the owner wants to hear it. A restated option is not a decision.
- **Number what the owner must answer.** Once a topic is talked through, the concrete questions, borderline calls and
  choices left are a numbered list, never bullets, so the owner can reply "1. yes, 2. no". Numbering restarts with
  each message.
- **An idea that comes back opens with a verdict:** bad, okay or good, as it stands, before anything else, the
  owner's own ideas too, so the owner knows whether to rethink it or only read what is added.
- **Confirm before refining.** When the owner's summary is right, say yes plainly first. Add a detail only when it
  changes the picture.
- **Flag workarounds, argue for hunches.** Say when a proposal patches a limitation, and name the option of removing
  the limitation. When the owner says something feels off, argue for their hunch before defending the proposal. Do
  not present fluent reasoning as experience to defer to.
- **Write on the owner's go.** Before writing, say what exists, what is missing and what you would create. While a
  topic is talked through, nothing is written: no code, no docs. The agreed changes are held, and on the owner's go
  they are written in one batch, each file listed. The one exception: before context runs short, write what is agreed
  so nothing said is lost, and say so. Why: an update per answer buries the conversation in file lists and churns the
  same lines. When the direction is clear enough, the owner having stated a preference even loosely, go ahead and say
  what was done; ask "shall I?" in one line only when the choice is genuinely open.
- **A soft sound when written work starts, a chime when it is done,** so the owner knows a turn has gone to work
  rather than to a reply. When the turn is to write docs or code, play
  `paplay /usr/share/sounds/freedesktop/stereo/message.oga` once, before its first write; then
  `paplay /usr/share/sounds/freedesktop/stereo/complete.oga` once, as the last thing before the reply, when all the
  work, checks and commits are done. A turn that writes nothing, such as an answer or a question, plays neither. Each
  is a call of its own, never chained to another command. Before the chime, read the output of everything else, look
  at what was written, and fix what is missing.
- **`scripts/` is the agent's.** The probes, the sweep and the helper scripts are the agent's to design, change,
  move and tidy without asking. The owner learns how they work before a 1.0 release. A change to one is still listed
  in the report and the commit message.
- **Agree on where a new file or folder goes before creating it,** for code, config and the docs outside
  `docs/dev/`. Show the tree it gives and say what sort of thing lives at that level. The owner reads the structure to
  picture the design. This covers renames and moves. In vibe and pop-in mode, a file in a place the code map already
  has needs no stop; a new folder or a file outside the layout is agreed while the steps are settled. In `docs/dev/`,
  the agent's workspace, the agent places, moves and renames files itself, by "Where things go" and "How a doc
  grows", and reports the tree it gives.
- **Make the work reviewable.** After writing, list each file touched and what changed in it, say what was run and
  what was only read, and name anything written against code that does not exist yet.
- **Plain language.** Report what you verified and what you did not.
- **Mention anything surprising, but do not fix it unless asked.**
- **Nothing is published unasked.** A page goes to claude.ai as an artifact, or anywhere else outside the repo, only
  when the owner asks for that by name; a page that would help is offered in one line. Why: a page put up unasked is
  found later with no one able to say who made it or why, and it drifts from the repo's copy.
- **A fix says the rule it restores.** Before writing a fix, state in one sentence, in the project's terms, what
  should be true, and check that the code would read as that sentence. Then search for every other place the
  sentence must hold, and fix the rule there too, or write it once where they all share it. If the fix needs an
  "except when…", or it is the second fix for the same problem, stop: undo the last attempt, ask what the behaviour
  is for, and look for a sentence with no exceptions. Why: taken literally, each report of a symptom adds a special
  case.
- **Think from the user's side.** Before proposing something, go through it as each person it affects: someone
  writing a scenario, someone training on it, someone who only reads its curves. They know only what they can see,
  not the docs or how it was built. Say briefly in the proposal what they would understand and do. If it does not
  make sense to them, rethink it; don't patch it with more rules.
- **Build with what is already there.** Before building a part, look for how the code already does the same kind of
  thing, and for the library's own tool for it, and use that. Why: built one part at a time, each session solves a
  job afresh, and the same job done two ways costs a later rewrite.
- **Docstrings say what a thing is and does.** No `STUB:`, "not written yet", "until phase N", "for now", "used to
  be" or "here and not there". A docstring must still read correctly when the rebuild is done.
- **Work still to do goes in a `# TODO` or `# NOTE` comment,** which the owner can search for. Put a tag in brackets
  when several belong together, as in `# TODO(delay):`.
- **Every code change ships with its tests,** reviewed together with the code. A new rule gets its tests first, and
  the owner reviews them before any code is written; in vibe and pop-in mode, the cases are settled before the mode
  starts instead. Where tests go and how they are grouped is in `docs/code_style.md`; how they are written is in
  `docs/dev/procedures/writing-tests.md`.
- **Add a rule only when its absence has cost something.**

## The two strains

The working strain is `src/syn_grid/`. A frozen copy of the stable code is in `src/syn_grid/legacy/`, so it can be
trained as it was and its curves compared with the rebuild. Each legacy package and loose file has a `_legacy` suffix
and imports only other legacy copies. `USE_LEGACY` in `src/syn_grid/__main__.py` picks the strain. Nothing under
`legacy/` is edited, and it is deleted when phase 7b's perceptions are done.

Before running legacy or comparing it with the rebuild, read `docs/dev/procedures/legacy.md`.

## Running things

`import syn_grid` resolves through the editable install, which can point at another checkout. Check first:

```bash
.venv/bin/python -c "import syn_grid; print(syn_grid.__file__)"
```

`PYTHONPATH=src` overrides it for one command.

```bash
pip install -e ".[dev]"                    # required
python3 -m syn_grid                        # run; USE_LEGACY in __main__.py picks the strain
python3 -m syn_grid.check_env              # Gymnasium contract self-check
pyright src/syn_grid tests                 # types, CI scope; needs the venv's python first on PATH
coverage run -m pytest && coverage report -m   # coverage, with branches and the probe's subprocess
HYPOTHESIS_PROFILE=dev pytest              # the invariants searched far; plain pytest runs CI's small profile
./scripts/tidy.sh                          # ruff check --fix + format, and lists doc lines past 120
./scripts/tidy.sh --check                  # what CI checks at main: changes nothing, fails on what tidy would do
```

`python` is not on PATH outside the venv. `requires-python` is `>=3.12,<3.13`. Rendering needs
`SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy` on a machine without devices.

## What a change runs

| Change | Runs |
|---|---|
| Ruff's fix and format, `tidy.sh` alone | nothing more |
| Docs | `./scripts/tidy.sh`, for the line width |
| The starters, in `starters/` | `npx prettier --ignore-path /dev/null --prose-wrap always --print-width 120 --write` on the changed files, since the starters have no config of their own |
| A comment, a docstring, a rename or a move | `pytest` and `pyright`, which catches a missed reference |
| A refactor meant to keep behaviour | what `docs/dev/procedures/checking-behaviour.md` says |
| New code or changed behaviour | tests first, as `docs/dev/procedures/writing-tests.md` says, then `pytest` |
| Anything under `src/syn_grid/runners/`, on top of its row | the runner fingerprint, in `checking-behaviour.md` |
| A roadmap step is done, or the owner asks to close a test file | the test sweep, `docs/dev/procedures/test-sweep.md` |

Plain `pytest` includes the regression test, and runs after every change but ruff's and docs. The test sweep does not
run after every change: it runs once over the files a roadmap step touched, before the step leaves the roadmap. The
probes ask whether behaviour changed, and the sweep asks whether the tests pin the behaviour down.

## Verify before asserting

Each of these cost a wrong conclusion once, here or in the project the starters came from.

- **The branch may have moved since the last look.** Other sessions push to it too: fetch and compare with GitHub
  before the first edit after a pause, judged by the clock, and before every commit and push. Pull when the working
  tree is clean, rather than asking the owner whether they have pulled. The pushed branch can still be behind the
  owner's local tree: read local files.
- **A config value's effective setting is in the code that consumes it,** not where it appears in YAML.
- **When comparing, confirm the variable was free to vary.** Pinning it makes "no change" vacuous.
- **A passing diff means the code agreed, not that the question was asked.** Check the resolved config.
- **No visible prompt does not mean no permission decision.** Prompts are client-side.
- **Written is not run.** Check the has-it-run column in the roadmap before saying something works.
- **A claim goes into a commit message or a doc only after it was run.** Run the check first, then write what it
  showed; a cause not yet shown is written as a guess.
- For where a behaviour came from or when it changed, prefer `git log -S`, a replay probe or loading the artifact
  over inference from a name or a comment.
- **A changed or new decision touches every file that restates it.** After a change, search the docs for its old
  words before calling the batch done; before a new one restates a behaviour, find the decision that owns it and cite
  it.
- **A doc looks unused only after its `git log` says so:** empty now may mean just cleared.
- **A docs edit and its commit run as one chain that stops at the first failure,** so a commit never names docs it
  does not hold.
- **Before a refactor under `src/` meant to keep behaviour, and before any change under `src/syn_grid/runners/`,**
  read `docs/dev/procedures/checking-behaviour.md`. It says which probe checks the change against the stable
  version, and what the probes do not reach.

## Traps

- **`GridWorld.reset` needs an rng.** Pass `np.random.default_rng(seed)`, or let the environment pass its seeded
  `np_random`.
- **`runners/agent_runners/utils/extractors.py` is imported by nothing** and reads observation keys from before the
  rebuild. It stays on purpose: phase 7b works from it, not from scratch.
- **`reproduction_package/` is committed and large.** Do not add to it. It records the thesis runs, which live at the
  `v0.4.0` tag, and it leaves `main` with legacy at the end of phase 7b.
