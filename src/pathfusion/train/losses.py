"""Loss functions."""

from __future__ import annotations

from typing import Any

import torch


def cox_ph_loss(risk: torch.Tensor, time: Any, event: Any) -> torch.Tensor:
    """Negative Cox partial log-likelihood (Breslow ties), averaged over events.

    risk:  (N,) predicted log-hazard, higher = earlier event
    time:  (N,) follow-up times
    event: (N,) 1 = event observed, 0 = censored

    Returns a zero that keeps the graph when the batch has no events.
    """
    risk = risk.reshape(-1)
    time = torch.as_tensor(time, dtype=torch.float64, device=risk.device).reshape(-1)
    event = torch.as_tensor(event, device=risk.device).reshape(-1).to(risk.dtype)
    if not (risk.numel() == time.numel() == event.numel()):
        raise ValueError("risk, time and event must have the same length")

    n_events = event.sum()
    if n_events.item() == 0:
        return risk.sum() * 0.0

    order = torch.argsort(time, descending=True)
    risk_s, time_s, event_s = risk[order], time[order], event[order]
    # log sum_{j: t_j >= t_i} exp(risk_j); for tied times use the end of the tie block.
    log_cum = torch.logcumsumexp(risk_s, dim=0)
    _, inverse, counts = torch.unique_consecutive(time_s, return_inverse=True, return_counts=True)
    block_end = torch.cumsum(counts, dim=0) - 1
    log_risk_set = log_cum[block_end[inverse]]
    return -((risk_s - log_risk_set) * event_s).sum() / n_events


def nll_surv_loss(logits: torch.Tensor, bins: Any, event: Any, alpha: float = 0.0) -> torch.Tensor:
    """Discrete-time survival negative log-likelihood (Zadeh & Schmid 2020), mean over patients.

    logits: (N, K) one logit per time bin; hazard h_k = sigmoid(logit_k) =
            P(event in bin k | no event before bin k)
    bins:   (N,) index of the bin holding the event / censoring time (0..K-1)
    event:  (N,) 1 = event observed, 0 = censored

    Likelihood: event in bin y -> S(y-1) h(y); censored in bin y -> S(y), i.e. a
    patient censored inside bin y counts as surviving it (MCAT / PORPOISE convention).
    alpha > 0 up-weights the event term (alpha = 0 is the plain likelihood).
    Computed in log space: log h = logsigmoid(l), log(1 - h) = logsigmoid(-l).
    """
    logits = logits.reshape(logits.shape[0], -1)
    bins = torch.as_tensor(bins, device=logits.device).reshape(-1, 1).long()
    event = torch.as_tensor(event, device=logits.device).reshape(-1, 1).to(logits.dtype)
    if not (logits.shape[0] == bins.shape[0] == event.shape[0]):
        raise ValueError("logits, bins and event must have the same number of patients")
    log_h = torch.nn.functional.logsigmoid(logits)
    log_surv = torch.cumsum(torch.nn.functional.logsigmoid(-logits), dim=1)          # log S(k), k = 0..K-1
    log_surv_pad = torch.cat([torch.zeros_like(log_surv[:, :1]), log_surv], dim=1)   # log S(k-1), S(-1) = 1
    event_term = -(log_surv_pad.gather(1, bins) + log_h.gather(1, bins))             # -log S(y-1) h(y)
    censor_term = -log_surv_pad.gather(1, bins + 1)                                  # -log S(y)
    neg_l = event * event_term + (1 - event) * censor_term
    loss = (1 - alpha) * neg_l + alpha * event * event_term
    return loss.mean()
