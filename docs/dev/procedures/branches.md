# A phase branch after its merge

What to do once a phase branch's pull request is merged into `main` with "Rebase and merge". Read before the next
commit after a merge. Why the project merges this way is in `AGENTS.md`, "The project"; how commits are made is under
"Commits" there.

Merging with rebase gives `main` copies of the branch's commits under new hashes, and the local branch still holds the
old ones.

## A branch that is deleted

The usual case. Switch to `main` and pull before anything else: `git switch main && git pull --rebase`. The next
phase's branch is made from the pulled `main`.

## A branch that is kept

A branch that goes on after its merge moves onto `main` before its next commit, or the next pull request lists the old
commits again and conflicts:

1. `git switch` to the branch, then `git fetch` and `git status`: the working tree is clean, and the branch is level
   with its copy on GitHub. If it is not, find out why first.
2. `git rebase origin/main` skips each commit `main` has a copy of.
3. `git push --force-with-lease`: a plain push is refused, since the rebase replaced the commits. No `git pull` in
   between, which could bring the old ones back.
4. `git rev-list --left-right --count origin/main...HEAD` gives `0 0`.
