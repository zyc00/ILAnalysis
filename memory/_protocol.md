# Memory Protocol

You must treat `memory/` as long-term memory. Never rely on chat context.

## Rules
1. Before any task, read: `memory/global_context.md`, `memory/active.md`, and the current experiment file.
2. When creating a new experiment: register in `index.md`, create experiment file, update `active.md`.
3. Update the experiment file after: key decisions, completed runs, before compacting, before switching experiments, before ending work.
4. Prioritize writing: Facts, Decisions, Latest Checkpoint, Next Action, Handoff.
5. Never write unverified guesses into Facts.
6. When resuming, only depend on memory files — not old chat history.
