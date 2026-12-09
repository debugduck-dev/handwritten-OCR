# Working rules for this repo

**Current goal:** raise real-handwriting accuracy of the 2D model (18.8% exact match on the
947-equation CROHME subset). Everything else is finished or parked.

## We work as a team
Every Claude session on this repo is a team member; the user is the lead.
- Before starting, check whether another session is active here (recent commits, open pull
  requests, uncommitted changes you didn't make). If so, say so and agree who does what.
- One task per branch. Open a pull request, wait for CI, and leave the merge to the user.
- Don't merge your own pull request unless the user says to. Never push straight to `main`.
- Leave a short hand-off note in the pull request: what was done, what was tested, what is left.
- Normal effort by default. No multi-agent workflows or reviews unless the user asks.

## While working
- Short updates: what changed, and the number that moved. No long explanations unless asked.
- Never add Claude attribution to commits or pull requests.
- Don't start or overwrite a training run on `checkpoints/math_2d_transformer.pt` without saying so first.

## Before every pull request
```bash
uv run --no-sync ruff check .
uv run --no-sync python -m pytest            # fast + slow tests (slow ones need data/)
```
Then start the server (`python -m uvicorn app.server:app`) and check that `/api/model-info`,
`/api/solve-latex` and `/api/recognize-2d` answer. Push the branch, open the pull request, then confirm CI is green (`gh run watch`).

## Git
- Never force-push. The history was rewritten once (2026-12-09) to move `*.pt` files to Git LFS;
  there is no reason to do it again.
- Model files are in Git LFS: `git lfs pull` after cloning.
