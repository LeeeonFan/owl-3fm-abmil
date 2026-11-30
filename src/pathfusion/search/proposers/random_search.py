"""Random search baseline (seeded): samples full configurations uniformly."""

from __future__ import annotations

from pathfusion.registry import register
from pathfusion.search.history import History
from pathfusion.search.policy import PolicySpec
from pathfusion.search.proposers.base import Proposal, Proposer, ProposerOutput
from pathfusion.search.space import SearchSpace, TrialSpec
from pathfusion.seeding import rng


@register("proposer", "random")
class RandomSearch(Proposer):
    name = "random"

    def propose(self, history: History, space: SearchSpace, policy: PolicySpec) -> ProposerOutput:
        out = ProposerOutput()
        if history.pending():
            return out
        if history.n_trials() >= policy.max_trials:
            ok = [r for r in history.trials.values() if r.ok]
            sign = 1.0 if policy.higher_is_better else -1.0
            out.done = True
            out.best = max(ok, key=lambda r: sign * r.mean).trial_spec if ok else None
            return out
        batch = int(policy.extra.get("batch", 4))
        seed = int(policy.extra.get("seed", 0))
        tries = 0
        while len(out.proposals) < batch and tries < 1000:
            g = rng(seed, "random_search", history.n_trials() + len(out.proposals), tries)
            tries += 1
            k = int(g.integers(1, len(space.fms) + 1))
            fms = sorted(g.choice(space.fms, size=k, replace=False).tolist(), key=space.fms.index)
            spec = TrialSpec.make(
                fms, space.aggregators[int(g.integers(len(space.aggregators)))],
                space.fusions[int(g.integers(len(space.fusions)))], space.heads[int(g.integers(len(space.heads)))],
                bool(space.contrastive[int(g.integers(len(space.contrastive)))]),
                {key: vals[int(g.integers(len(vals)))] for key, vals in space.hparams.items()},
                space.losses[int(g.integers(len(space.losses)))] if space.losses else None)
            if history.by_spec(spec) is None and all(p.spec.key() != spec.key() for p in out.proposals):
                out.proposals.append(Proposal(spec, "random", f"random sample #{history.n_trials() + len(out.proposals)}"))
        return out
