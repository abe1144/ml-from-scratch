# Decisions

- 2026-11-30: Curriculum v1.0 agreed (see CLAUDE.md). Lesson 10 uses layer
  classes with hand-written matrix backprop, not an autograd engine.
- 2026-11-30: Build backend `uv_build`, dev tools in a `[dependency-groups]`
  `dev` group, CI runs ruff (lint + format check) and pytest.
