"""Gauge-balanced variant of the CM tail optimizer used for experiments."""
from __future__ import annotations

import torch

from submissions.cm_tail_ema.submission import Submission as TailCM


class BalancedCM(TailCM):
    """Canonicalize both attention factorizations once without changing output."""

    def __init__(
        self,
        params,
        *,
        balance_step: int,
        balance_qk: bool = True,
        balance_ov: bool = True,
        reset: str = "all",
        **kwargs,
    ):
        super().__init__(params, **kwargs)
        self._balance_step = balance_step
        self._balance_qk = balance_qk
        self._balance_ov = balance_ov
        self._balance_reset = reset

    @torch.no_grad()
    def step(self, closure=None):
        loss = super().step(closure)
        if self._step == self._balance_step:
            self._balance_attention_gauges()
        return loss

    def _balance_attention_gauges(self) -> None:
        group = self.param_groups[0]
        in_proj = out_w = in_bias = out_bias = None
        for p in group["params"]:
            if p.ndim == 2 and p.shape[0] == 3 * p.shape[1]:
                in_proj = p
            elif p.ndim == 2 and p.shape[0] == p.shape[1]:
                out_w = p
            elif p.ndim == 1 and in_proj is not None and p.numel() == in_proj.shape[0]:
                in_bias = p
            elif p.ndim == 1 and out_w is not None and p.numel() == out_w.shape[0]:
                out_bias = p
        if any(p is None for p in (in_proj, out_w, in_bias, out_bias)):
            return

        d = out_w.shape[0]
        WQ = in_proj.data[:d].float().cpu()
        WK = in_proj.data[d:2 * d].float().cpu()
        WV = in_proj.data[2 * d:].float().cpu()
        WO = out_w.data.float().cpu()
        bq = in_bias.data[:d].float().cpu()
        bv = in_bias.data[2 * d:].float().cpu()
        bo = out_bias.data.float().cpu()

        # logits = x (WQ.T @ WK) x.T + 1 (bq @ WK) x.T, modulo
        # row-wise softmax constants.  Use the balanced SVD factorization.
        if self._balance_qk:
            A = WQ.T @ WK
            U, s, Vh = torch.linalg.svd(A, full_matrices=False)
            root = s.clamp_min(1e-12).sqrt()
            WQ_new = root[:, None] * U.T
            WK_new = root[:, None] * Vh
            key_linear = bq @ WK
            bq_new = torch.linalg.solve(WK_new.T, key_linear)

            in_proj.data[:d].copy_(WQ_new.to(in_proj))
            in_proj.data[d:2 * d].copy_(WK_new.to(in_proj))
            in_bias.data[:d].copy_(bq_new.to(in_bias))
            in_bias.data[d:2 * d].zero_()  # softmax-row constant

        # output = x (WV.T @ WO.T) + bv @ WO.T + bo.
        if self._balance_ov:
            C = WV.T @ WO.T
            U, s, Vh = torch.linalg.svd(C, full_matrices=False)
            root = s.clamp_min(1e-12).sqrt()
            WV_new = root[:, None] * U.T
            WO_new = Vh.T * root[None, :]
            bo_new = bv @ WO.T + bo

            in_proj.data[2 * d:].copy_(WV_new.to(in_proj))
            out_w.data.copy_(WO_new.to(out_w))
            in_bias.data[2 * d:].zero_()
            out_bias.data.copy_(bo_new.to(out_bias))

        # Momentum belongs to the old coordinates.  Restart it at the exact
        # function-preserving gauge change instead of mixing two gauges.
        if self._balance_reset != "none":
            items = self.state.items()
            if self._balance_reset == "matrix":
                items = ((p, state) for p, state in items if p is in_proj or p is out_w)
            for _, state in items:
                for value in state.values():
                    if isinstance(value, torch.Tensor):
                        value.zero_()
