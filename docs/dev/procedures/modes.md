# The modes

How design, learning, vibe and pop-in mode run. Read the mode's part as it starts. What the modes are, and the owner's
say over them, is in `AGENTS.md`, "How to work with the owner"; how commits are made in them is under "Commits" there;
debug mode's hunt is in `debugging.md`.

## Design mode

Questions, decisions and the vision; no code. A session with no mode named is in it. A **design pass** is a short
stretch of design mode once a phase's build has started, for one thing: settling a phase before it is built, or a
question the build turned up. Talk a topic through before verdicts and before lists: one topic at a time as a
conversation; say what you are thinking and ask one open question. A phase's design pass opens with what is left of
its **Settle first** as a numbered list of headings, the quickest decision first, so the owner can pick by their
energy.

## Learning mode

Side by side, for a library or a part the owner wants to understand. The owner writes the parts they want to learn by
doing, or steers or reviews what the agent writes; the agent does the rest, the tedious parts first (installs, config,
moving code, removing files), explains the why at the owner's level for the area (`levels.md`), gives one step at a
time and waits for the owner before the next, and reviews what the owner wrote. Nothing is committed unasked.

## Vibe mode

The agent builds the steps the owner starts it for: usually a few steps of a phase, rarely a whole one. The owner
names them when the mode starts, and the mode stops there. First owner and agent settle everything those steps need:
the phase's **Settle first** where it touches them, their open questions, their cases (the **Cases** lines of the
decisions they build, and any the talk adds), and any new folder. The owner's review of the tests before their code is
replaced by this: the cases are the owner's rules, agreed before the mode starts.

Then the agent builds those steps without stopping, tests first as always (`writing-tests.md`), in small batches. A
batch is done when its checks pass, by "What a change runs" in `AGENTS.md`: `./scripts/tidy.sh`, `pytest` and
`pyright`, and the probes where `checking-behaviour.md` asks for them. Then it is committed, docs about it in the same
commit, the message carrying what was built, why, and what was run. A question that comes up and blocks nothing is
collected and asked at the end, as one numbered list; one that would change what is built stops the work and is asked
at once.

A batch that changes what an agent sees or is paid ends with what to train or compare to know it holds, since passing
checks say the code agrees with its tests, not that an agent learns. Such a batch also adds its line to
`landscape-changes.md`. The has-it-run column moves to **learned** only after the owner's run.

Vibe mode ends when the steps it was started for are built, and never runs on into the next ones. The owner reviews
it when they choose, through git, and what the review turns up decides what comes next.

## Pop-in mode

Vibe mode with features held back for the owner to write, started by the owner by name for the steps they name, as
vibe mode is.

When the steps are settled, and the owner asks, the agent lists the features those steps build, and the owner picks as
many as they want. The agent then builds, as in vibe mode, everything that does not depend on a picked feature, and
stops where something does. For each picked feature it writes the skeleton: the files, the function and method
signatures, each with a short `# TODO` comment of its steps (pseudocode where it is complex), what it reads and who
calls it; and it lists the files and their method names for the owner. The agent writes the feature's tests first, as
its spec, unless the owner says when starting the mode that they write them; then the tests get the same skeletons and
go on the list. The agent never asks about the tests.

When the owner says a feature is done, the agent reviews it as in learning mode, commits it as its own commit once its
checks pass, and builds what waited on it. Everything else, the end included, is as in vibe mode.
