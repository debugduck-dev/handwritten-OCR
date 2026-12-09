# Working rules for this repo

**Current goal:** raise real-handwriting accuracy of the 2D model (18.8% exact match on the
947-equation CROHME subset). Everything else is finished or parked.

## Before starting
- One session per repo. If another Claude session is working here, stop and say so.
- Normal effort by default. No multi-agent workflows or reviews unless the user asks.

## While working
- Short updates: what changed, and the number that moved. No long explanations unless asked.
- Never add Claude attribution to commits or pull requests.
- Don't start or overwrite a training run on `checkpoints/math_2d_transformer.pt` without saying so first.

## Before every push
```bash
uv run --no-sync ruff check .
uv run --no-sync python -m pytest            # fast + slow tests (slow ones need data/)
```
Then start the server (`python -m uvicorn app.server:app`) and check that `/api/model-info`,
`/api/solve-latex` and `/api/recognize-2d` answer. Push, then confirm CI is green (`gh run watch`).

## Git
- Normal pushes only. The history was rewritten once (2026-12-09) to move `*.pt` files to Git LFS;
  there is no reason to force-push again.
- Model files are in Git LFS: `git lfs pull` after cloning.
