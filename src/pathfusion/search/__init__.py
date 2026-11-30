"""Model search: search space, policies, proposers, history and the SLURM runner.

A search is a sequence of short "step" jobs. Each step reads the history,
collects finished trials, asks the proposer for the next batch, submits the
trials (5-fold CV each) and schedules the next step after them. Proposers are
stateless: their decisions are a function of (history, space, policy), so a
search can be resumed or replayed. Proposers only ever see cross-validation
metrics from the training split; test results are never available to them.
"""
