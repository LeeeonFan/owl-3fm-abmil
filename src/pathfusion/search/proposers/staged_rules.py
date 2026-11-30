"""Interpretable staged search (coordinate descent with the one-standard-error rule).

  S1   every single FM x every aggregator                      -> best aggregator per FM, best single FM
  S1b  other losses (space.losses; else other heads) on the best single-FM configuration -> loss / head
  S2   greedy forward FM selection with concat fusion            -> FM subset
  S3   every fusion x contrastive on/off for the selected subset -> fusion
  S3b  top-k aggregators (S1, mean over FMs) x top-k fusions (S3) -> aggregator/fusion interaction
  S4   one pass of coordinate search over model-specific settings -> model hyperparameters

Learning rate is tuned per candidate in S1-S3b: every candidate runs on the
lr grid, the grid is extended outwards (x factor, within bounds) while the
best healthy lr sits on its edge, and a candidate is scored by its best
healthy lr. S4 keeps the selected configuration's lr fixed. With
``lr.auto_extend: false`` no lr value is ever added automatically: unhealthy
trials are reported in the decisions and the user extends the grid.
``lr.grid_by_fms`` gives one FM set its own lr values (e.g. after review).
With ``space.fusion_fms`` S3 compares fusions on that fixed FM set (S2 skipped).

Trial health (computed by the runner from the fold results) protects the
comparison: trials flagged 'nan' or 'lr_too_high' are not used; if every lr of
a candidate fails, the grid is extended towards the likely cause; if no
candidate of a stage is usable the stage is BLOCKED and the search stops for
inspection instead of continuing.

Decision rule (one_se): among the candidates, take the best mean; every
candidate within one standard error of it counts as equivalent and the
simplest one wins (simplicity orders come from the PolicySpec). An FM is added
in S2 only if it improves the mean by more than one standard error.

Only the stages listed in the policy run. After the last listed stage the
proposer reports 'paused' with the current selection; extending the stage list
(scripts/search.py extend) continues the same search. The proposer is
stateless: it replays all stages from the history each time.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

from pathfusion.registry import register
from pathfusion.search.history import History, TrialRecord
from pathfusion.search.policy import PolicySpec
from pathfusion.search.proposers.base import Proposal, Proposer, ProposerOutput
from pathfusion.search.space import SearchSpace, TrialSpec

LR_KEY = "train.lr"
FULL_ORDER = ["S1", "S1b", "S2", "S3", "S3b", "S4"]
EXCLUDING_FLAGS = ("nan", "lr_too_high")


class _Pending(Exception):
    """A stage still needs trials (or is waiting for running ones)."""

    def __init__(self, needed: List[Proposal]) -> None:
        self.needed = needed


class StageBlocked(Exception):
    """No usable candidate in a stage: stop the search for inspection."""


def _fmt(rec: TrialRecord) -> str:
    return f"{rec.mean:.4f} +/- {rec.se:.4f}"


def usable(rec: TrialRecord) -> bool:
    return rec.ok and not any(f in EXCLUDING_FLAGS for f in (rec.health or []))


@register("proposer", "staged_rules")
class StagedRules(Proposer):
    name = "staged_rules"
    max_failures: int = 2

    # ------------------------------------------------------------- helpers
    def _collect(self, history: History, specs: Sequence[TrialSpec], stage: str, why: Dict[str, str],
                 missing: List) -> Dict[str, TrialRecord]:
        """Finished records by spec key; appends missing/retry proposals (None = running) to ``missing``."""
        done = {}
        for spec in specs:
            rec = history.by_spec(spec)
            if rec is None:
                missing.append(Proposal(spec, stage, why.get(spec.key(), f"{stage}: evaluate {spec.short()}")))
            elif rec.status == "submitted":
                missing.append(None)
            elif rec.status == "failed" and rec.attempts < self.max_failures:
                missing.append(Proposal(spec, stage, f"retry after failure (attempt {rec.attempts + 1})"))
            else:
                done[spec.key()] = rec
        return done

    def _tuned(self, history: History, space: SearchSpace, bases: Sequence[TrialSpec], stage: str,
               why: Dict[str, str], notes: List[str]) -> List[Tuple[TrialSpec, TrialRecord]]:
        """Best healthy lr per candidate, extending the lr grid at the edges.

        Returns [(spec incl. its best lr, record)] for candidates with a usable
        trial; raises _Pending while trials are missing.
        """
        lr = space.lr or {}
        grid = sorted(float(v) for v in lr.get("grid", []))
        if not grid:  # no lr tuning: evaluate the candidates as they are
            missing: List = []
            done = self._collect(history, bases, stage, why, missing)
            if missing:
                raise _Pending([m for m in missing if m is not None])
            return [(s, done[s.key()]) for s in bases if s.key() in done and usable(done[s.key()])]
        lo, hi = (float(b) for b in lr.get("bounds", [grid[0], grid[-1]]))
        factor = float(lr.get("factor", 3.0))
        extend_edges = bool(lr.get("extend_edges", True))
        # auto_extend false: never add lr values on its own (neither at the edges nor after
        # unhealthy trials); unhealthy candidates are only reported and the user decides
        auto_extend = bool(lr.get("auto_extend", True))
        sign = 1.0
        out, missing = [], []
        # per-FM-set lr values (e.g. {"uni2h": [1e-4, 3e-4]}), added after review with
        # `search.py extend --lr`; they replace the common grid for that FM set
        by_fms = {k: sorted(float(v) for v in vs) for k, vs in (lr.get("grid_by_fms") or {}).items()}
        for base in bases:
            values = list(by_fms.get("+".join(base.fms), grid))
            while True:
                specs = [self._with(space, base, {LR_KEY: v}) for v in values]
                text = why.get(base.key(), f"{stage}: evaluate {base.short()}")
                done = self._collect(history, specs, stage, {s.key(): f"{text} at lr {v:g}"
                                                             for s, v in zip(specs, values)}, missing)
                if len(done) < len(specs):
                    break  # wait for this candidate's grid
                recs = [(v, s, done[s.key()]) for v, s in zip(values, specs)]
                healthy = [(v, s, r) for v, s, r in recs if usable(r)]
                nxt = None
                if healthy:
                    v_best, s_best, r_best = max(healthy, key=lambda t: sign * t[2].mean)
                if not auto_extend:
                    pass
                elif healthy:
                    if not extend_edges:
                        pass
                    elif v_best == max(values) and v_best * factor <= hi * (1 + 1e-9):
                        nxt = v_best * factor
                    elif v_best == min(values) and v_best / factor >= lo * (1 - 1e-9):
                        nxt = v_best / factor
                else:
                    flags = [set(r.health or []) for _, _, r in recs]
                    if all("lr_too_high" in f for f in flags) and min(values) / factor >= lo * (1 - 1e-9):
                        nxt = min(values) / factor       # lr too high everywhere: go lower
                    elif all("not_converged" in f for f in flags) and max(values) * factor <= hi * (1 + 1e-9):
                        nxt = max(values) * factor       # still improving everywhere: go higher
                if nxt is not None:
                    nxt = float(f"{nxt:.3g}")
                    if nxt not in values:
                        values.append(nxt)
                        values.sort()
                        continue
                if not auto_extend:
                    for v, _, r in recs:
                        if r.ok and not usable(r):
                            notes.append(f"{stage}: {base.short()} at lr {v:g} is unhealthy ({','.join(r.health)}); "
                                         "no lr added automatically (auto_extend: false), extend the grid after review")
                if healthy:
                    out.append((s_best, r_best))
                    tried = ", ".join(f"{v:g}" + ("" if usable(r) else f"[{','.join(r.health)}]") for v, _, r in recs)
                    notes.append(f"{stage}: {base.short()} lr tried {tried}; best {v_best:g} ({_fmt(r_best)})")
                else:
                    notes.append(f"{stage}: {base.short()} has no usable lr "
                                 f"({'; '.join(f'{v:g}:{r.status}{r.health}' for v, _, r in recs)}); excluded")
                break
        if missing:
            raise _Pending([m for m in missing if m is not None])
        return out

    @staticmethod
    def _with(space: SearchSpace, spec: TrialSpec, extra: Dict) -> TrialSpec:
        hp = {**dict(spec.hparams), **extra}
        hp = {k: v for k, v in hp.items() if not (k in space.defaults and v == space.defaults[k])}
        return TrialSpec.make(spec.fms, dict(spec.aggregator), dict(spec.fusion), dict(spec.head),
                              spec.contrastive, hp, dict(spec.loss))

    def _simplicity(self, spec: TrialSpec, policy: PolicySpec) -> Tuple:
        from pathfusion.search.runner import aggregator_label

        agg = dict(spec.aggregator)
        label = aggregator_label(agg).split("(")[0]  # e.g. gated_abmil+aem: a regularised variant ranks separately
        return (len(spec.fms),
                policy.rank("aggregator", label),
                policy.rank("fusion", dict(spec.fusion)["name"]),
                int(spec.contrastive),
                policy.rank("loss", dict(spec.loss).get("type", "")),
                policy.rank("head", dict(spec.head)["name"]))

    def _pick(self, results, policy: PolicySpec, prefer=None):
        """One-SE rule; ``prefer`` (e.g. the current setting) wins ties first."""
        sign = 1.0 if policy.higher_is_better else -1.0
        best_spec, best = max(results, key=lambda sr: sign * sr[1].mean)
        threshold = sign * best.mean - best.se
        equivalent = [(s, r) for s, r in results if sign * r.mean >= threshold]
        if prefer is not None:
            for s, r in equivalent:
                if s.key() == prefer.key():
                    return s, r, best_spec, best, equivalent
        chosen = min(equivalent, key=lambda sr: (self._simplicity(sr[0], policy), -sign * sr[1].mean))
        return chosen[0], chosen[1], best_spec, best, equivalent

    def _explain(self, stage, chosen, rec, best_spec, best, equivalent) -> str:
        if chosen.key() == best_spec.key():
            return f"{stage}: best is {chosen.short()} ({_fmt(rec)})."
        others = ", ".join(s.short() for s, _ in equivalent if s.key() != chosen.key())
        return (f"{stage}: best mean is {best_spec.short()} ({_fmt(best)}); {chosen.short()} ({_fmt(rec)}) is within "
                f"1 SE and simpler, so it is chosen (other equivalent: {others}).")

    # ---------------------------------------------------------------- driver
    def propose(self, history: History, space: SearchSpace, policy: PolicySpec) -> ProposerOutput:
        out = ProposerOutput()
        self.max_failures = int(policy.max_failures_per_trial)
        decided = {(d.stage, d.text) for d in history.decisions}

        def decide(stage: str, text: str, chosen: Optional[TrialSpec] = None) -> None:
            if (stage, text) not in decided:
                decided.add((stage, text))
                out.decisions.append((stage, text, chosen))

        if history.n_trials() >= policy.max_trials:
            best = self._overall_best(history, policy)
            decide("budget", f"trial budget of {policy.max_trials} reached; stopping.", best)
            out.done, out.best = True, best
            return out
        try:
            best, last_stage = self._run(history, space, policy, decide)
        except _Pending as p:
            out.proposals = p.needed
            return out
        except StageBlocked as b:
            decide("blocked", str(b))
            out.done, out.blocked = True, True
            return out
        out.done, out.best = True, best
        remaining = [s for s in FULL_ORDER if s not in policy.stages]
        if remaining:
            out.paused = True
            decide("paused", f"paused after {last_stage}; current selection {best.short()}. "
                             f"Extend the stage list ({', '.join(remaining)}) to continue.", best)
        else:
            decide("done", f"search finished; selected {best.short()}.", best)
        return out

    def _stage_notes(self, stage: str, notes: List[str], decide) -> None:
        for n in notes:
            decide(stage, n)

    # ---------------------------------------------------------------- stages
    def _run(self, history, space, policy, decide) -> Tuple[TrialSpec, str]:
        if "S1" not in policy.stages:
            raise StageBlocked("S1 is not in the policy's stage list; nothing to run")
        stages = set(policy.stages)
        head0 = space.heads[0]
        loss0 = space.losses[0] if space.losses else None   # None: the base experiment's loss
        sign = 1.0 if policy.higher_is_better else -1.0
        agg_names = [a["name"] for a in space.aggregators]

        # S1: single FM x aggregator, lr tuned per candidate
        s1_bases = [TrialSpec.make([fm], agg, head=head0, loss=loss0) for fm in space.fms for agg in space.aggregators]
        notes: List[str] = []
        res = self._tuned(history, space, s1_bases, "S1", {
            s.key(): f"S1: single-FM baseline {s.short()} (compare aggregators {agg_names})" for s in s1_bases}, notes)
        self._stage_notes("S1", notes, decide)
        if not res:
            raise StageBlocked("S1: no usable trial for any single-FM candidate (see trial health)")
        per_fm = {}
        for fm in space.fms:
            r_fm = [(s, r) for s, r in res if s.fms == (fm,)]
            if r_fm:
                chosen, rec, bs, b, eq = self._pick(r_fm, policy)
                per_fm[fm] = (chosen, rec)
                decide("S1", f"[{fm}] " + self._explain("S1", chosen, rec, bs, b, eq), chosen)
        current, cur_rec = max(per_fm.values(), key=lambda sr: sign * sr[1].mean)
        decide("S1", f"S1: best single FM is {current.short()} ({_fmt(cur_rec)}).", current)
        last = "S1"
        agg = dict(current.aggregator)
        s1_results = res

        # S1b: losses (each with its matching head), or heads when the space lists no losses
        if "S1b" in stages and (len(space.losses) > 1 or (not space.losses and len(space.heads) > 1)):
            if space.losses:
                bases = [TrialSpec.make(current.fms, agg, head=head0, loss=lo) for lo in space.losses]
                what = {s.key(): f"S1b: loss {dict(s.loss)['type']} (head {dict(s.head)['name']}) on "
                                 f"{'+'.join(current.fms)}" for s in bases}
            else:
                bases = [TrialSpec.make(current.fms, agg, head=h) for h in space.heads]
                what = {s.key(): f"S1b: head {dict(s.head)['name']} on {'+'.join(current.fms)}" for s in bases}
            notes = []
            res = self._tuned(history, space, bases, "S1b", what, notes)
            self._stage_notes("S1b", notes, decide)
            if not res:
                raise StageBlocked("S1b: no usable loss / head candidate")
            current, cur_rec, bs, b, eq = self._pick(res, policy, prefer=current)
            decide("S1b", self._explain("S1b", current, cur_rec, bs, b, eq), current)
            last = "S1b"
        head, loss = dict(current.head), dict(current.loss)
        if "S1b" in stages:
            last = "S1b"

        # S2: greedy forward FM selection
        if "S2" in stages:
            remaining = [fm for fm in space.fms if fm not in current.fms]
            while remaining:
                bases = [TrialSpec.make(list(current.fms) + [fm], agg, {"name": "concat"}, head, loss=loss)
                         for fm in remaining]
                notes = []
                res = self._tuned(history, space, bases, "S2", {
                    s.key(): f"S2: try adding {s.fms[-1]} to {'+'.join(current.fms)} (concat)" for s in bases}, notes)
                self._stage_notes("S2", notes, decide)
                if not res:
                    decide("S2", f"S2: no usable trial when extending {'+'.join(current.fms)}; stop.")
                    break
                cand, cand_rec = max(res, key=lambda sr: sign * sr[1].mean)
                gain = sign * (cand_rec.mean - cur_rec.mean)
                if gain > cur_rec.se:
                    decide("S2", f"S2: adding {cand.fms[-1]} improves {_fmt(cur_rec)} -> {_fmt(cand_rec)} "
                                 f"(gain {gain:.4f} > 1 SE {cur_rec.se:.4f}); keep it.", cand)
                    current, cur_rec = cand, cand_rec
                    remaining = [fm for fm in remaining if fm not in current.fms]
                else:
                    decide("S2", f"S2: best extension {cand.short()} ({_fmt(cand_rec)}) gains {gain:.4f} "
                                 f"<= 1 SE {cur_rec.se:.4f}; keep {'+'.join(current.fms)} and stop.")
                    break
            last = "S2"

        # S3: fusion method x contrastive (lr tuned per candidate)
        s3_results: List = []
        if "S3" in stages and space.fusion_fms:
            unknown = [fm for fm in space.fusion_fms if fm not in space.fms]
            if unknown:
                raise StageBlocked(f"S3: fusion_fms {unknown} are not in the space's FMs {space.fms}")
            current = TrialSpec.make(space.fusion_fms, agg, head=head, loss=loss)
            decide("S3", f"S3: fusion on the fixed FM set {'+'.join(space.fusion_fms)} (space.fusion_fms; "
                         f"S2 selection not used), aggregator {agg['name']}.")
        if "S3" in stages:
            if len(current.fms) > 1:
                bases, seen = [], set()
                for fu in space.fusions:
                    for con in space.contrastive:
                        s = TrialSpec.make(current.fms, agg, fu, head, con, loss=loss)
                        if s.key() not in seen:
                            seen.add(s.key())
                            bases.append(s)
                notes = []
                res = self._tuned(history, space, bases, "S3", {s.key(): f"S3: fusion {s.short()}" for s in bases},
                                  notes)
                self._stage_notes("S3", notes, decide)
                if not res:
                    raise StageBlocked("S3: no usable fusion candidate")
                s3_results = res
                current, cur_rec, bs, b, eq = self._pick(res, policy, prefer=current)
                decide("S3", self._explain("S3", current, cur_rec, bs, b, eq), current)
            else:
                decide("S3", "S3: skipped (a single FM was selected in S2; nothing to fuse).")
            last = "S3"

        # S3b: top aggregators x top fusions (lr tuned per candidate)
        if "S3b" in stages:
            if s3_results:
                k = int(policy.extra.get("s3b_top_k", 2))
                agg_scores: Dict[str, List[float]] = {}
                agg_cfg: Dict[str, dict] = {}
                for s, r in s1_results:
                    key = json.dumps(dict(s.aggregator), sort_keys=True)
                    agg_scores.setdefault(key, []).append(r.mean)
                    agg_cfg[key] = dict(s.aggregator)
                top_aggs = sorted(agg_scores, key=lambda a: -sign * sum(agg_scores[a]) / len(agg_scores[a]))[:k]
                best_by_fusion: Dict[str, Tuple[TrialSpec, TrialRecord]] = {}
                for s, r in s3_results:
                    name = json.dumps(dict(s.fusion), sort_keys=True)
                    if name not in best_by_fusion or sign * r.mean > sign * best_by_fusion[name][1].mean:
                        best_by_fusion[name] = (s, r)
                top_fusions = sorted(best_by_fusion.values(), key=lambda sr: -sign * sr[1].mean)[:k]
                bases = [TrialSpec.make(current.fms, agg_cfg[a], dict(fs.fusion), head, fs.contrastive, loss=loss)
                         for a in top_aggs for fs, _ in top_fusions]
                names_a = [agg_cfg[a]["name"] for a in top_aggs]
                names_f = [dict(fs.fusion)["name"] for fs, _ in top_fusions]
                notes = []
                res = self._tuned(history, space, bases, "S3b", {
                    s.key(): f"S3b: {dict(s.aggregator)['name']} x {dict(s.fusion)['name']} (top aggregators "
                             f"{names_a} x top fusions {names_f})" for s in bases}, notes)
                self._stage_notes("S3b", notes, decide)
                if res:
                    current, cur_rec, bs, b, eq = self._pick(res, policy, prefer=current)
                    agg = dict(current.aggregator)
                    decide("S3b", self._explain("S3b", current, cur_rec, bs, b, eq), current)
            else:
                decide("S3b", "S3b: skipped (no fusion stage results).")
            last = "S3b"

        # S4: model-specific settings, lr of the selection kept fixed
        if "S4" in stages:
            for key, values in space.hparams.items():
                specs = [self._with(space, current, {key: v}) for v in values]
                missing: List = []
                done = self._collect(history, specs, "S4", {
                    s.key(): f"S4: {key} -> {v}" for s, v in zip(specs, values)}, missing)
                if missing:
                    raise _Pending([m for m in missing if m is not None])
                res = [(s, done[s.key()]) for s in specs if s.key() in done and usable(done[s.key()])]
                if not res:
                    decide("S4", f"S4[{key}]: no usable trial; keep current.")
                    continue
                current, cur_rec, bs, b, eq = self._pick(res, policy, prefer=current)
                decide("S4", self._explain(f"S4[{key}]", current, cur_rec, bs, b, eq), current)
            last = "S4"
        return current, last

    def _overall_best(self, history: History, policy: PolicySpec) -> Optional[TrialSpec]:
        ok = [(r.trial_spec, r) for r in history.trials.values() if usable(r)]
        return self._pick(ok, policy)[0] if ok else None
