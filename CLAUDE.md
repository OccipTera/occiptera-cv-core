# Instructions for AI assistants working in this repository

This repository is `occiptera-cv-core`, the code the API and the workers share. It is one of several repositories; the
workspace repository (`occiptera-cv-workspace`) holds the cross-repository rules and agent configuration. When you are
working from the workspace, its `CLAUDE.md` applies first.

## Commits
- Plain sentences: what changed and why. Do not mention Claude, Anthropic or any AI tool, and add no `Co-Authored-By` trailer.
- Never commit or push to `development` or `main`, and never force-push. Every change gets its own branch cut from `origin/development` (`feat/`, `fix/`, `chore/` or `docs/`); push that branch and open a pull request.
- Never approve or merge a pull request and never enable auto-merge: the owner reviews and merges. The workspace `CLAUDE.md` ("Branches and pull requests") has the full rules.

## Rules for this repository
- Core holds only what both the API and a worker import. Anything used by one side stays with that side.
- Core never imports the API or a worker service (`tests/test_boundaries.py` checks it).
- A change to a queue message or to the `/internal/v1` worker bodies is additive. Bump `schema_version` for an incompatible change and
  keep reading the previous version for one release.
- Releasing: bump `version` in `pyproject.toml`, the owner merges the pull request and pushes the tag `vX.Y.Z`. Never move or reuse a tag.

See `QWEN.md` for the commands.
