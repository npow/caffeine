"""Projected AdamW with soft factors discovered from gradient directions.

The token-recall inputs are opaque.  This optimizer does not assume any token
ID ordering or pair-token decomposition: it discovers query and context rows
from nonzero gradients, then accumulates soft evidence relating context-key
gradients to query directions and context-value gradients to readout directions.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch


def _is_token_attention(parameters: list[torch.Tensor]) -> bool:
    return (
        len(parameters) >= 5
        and parameters[0].ndim == 2
        and parameters[0].shape == parameters[1].shape == parameters[2].shape
        and parameters[3].ndim == 2
        and parameters[4].ndim == 1
        and parameters[0].shape[1] == parameters[3].shape[1]
        and parameters[3].shape[0] == parameters[4].shape[0]
    )


@torch.no_grad()
def _project_rows(parameter: torch.Tensor, target_norm: float) -> None:
    scale = target_norm / parameter.norm(dim=1, keepdim=True).clamp_min(1.0e-6)
    parameter.mul_(scale)


@torch.no_grad()
def _init_etf_readout(weight: torch.Tensor, gamma: float) -> None:
    classes, width = weight.shape
    basis = torch.eye(classes, width, dtype=weight.dtype, device=weight.device)
    basis.sub_(basis.mean(dim=0, keepdim=True))
    basis.mul_(gamma / basis.norm(dim=1, keepdim=True).clamp_min(1.0e-6))
    weight.copy_(basis)


class Submission(torch.optim.AdamW):
    def __init__(self, params: Iterable[torch.Tensor]):
        parameters = list(params)
        self._parameters = parameters
        self._structured = _is_token_attention(parameters)

        if self._structured:
            q, _, _, readout, bias = parameters[:5]
            with torch.no_grad():
                _init_etf_readout(readout, gamma=4.0)
                bias.zero_()

            rows = q.shape[0]
            classes = readout.shape[0]
            device = q.device
            self._q_seen = torch.zeros(rows, dtype=torch.bool, device=device)
            self._k_seen = torch.zeros(rows, dtype=torch.bool, device=device)
            self._v_seen = torch.zeros(rows, dtype=torch.bool, device=device)
            self._k_evidence = torch.zeros(
                (rows, classes), dtype=q.dtype, device=device
            )
            self._v_evidence = torch.zeros_like(self._k_evidence)
            self._factor_enabled = False

        super().__init__(
            parameters,
            lr=0.065 if self._structured else 0.01,
            betas=(0.9, 0.95 if self._structured else 0.99),
            weight_decay=0.0,
        )

    @torch.no_grad()
    def _record_factor_evidence(self) -> None:
        q, k, v, readout = self._parameters[:4]
        for seen, parameter in zip(
            (self._q_seen, self._k_seen, self._v_seen), (q, k, v)
        ):
            if parameter.grad is not None:
                seen.logical_or_(parameter.grad.norm(dim=1) > 0)

        query_rows = torch.nonzero(self._q_seen, as_tuple=False).flatten()
        if (
            query_rows.numel() != readout.shape[0]
            or k.grad is None
            or v.grad is None
        ):
            return

        query_directions = torch.nn.functional.normalize(q[query_rows], dim=1)
        readout_directions = torch.nn.functional.normalize(readout, dim=1)
        key_gradients = torch.nn.functional.normalize(k.grad, dim=1)
        value_gradients = torch.nn.functional.normalize(v.grad, dim=1)
        self._k_evidence.add_(-(key_gradients @ query_directions.T))
        self._v_evidence.add_(-(value_gradients @ readout_directions.T))

    @torch.no_grad()
    def _enable_when_evidence_is_coherent(self) -> None:
        key_rows = torch.nonzero(self._k_seen, as_tuple=False).flatten()
        value_rows = torch.nonzero(self._v_seen, as_tuple=False).flatten()
        if key_rows.numel() == 0 or value_rows.numel() == 0:
            return

        key_values = self._k_evidence[key_rows].topk(2, dim=1).values
        value_values = self._v_evidence[value_rows].topk(2, dim=1).values
        key_margin = (key_values[:, 0] - key_values[:, 1]).median()
        value_margin = (value_values[:, 0] - value_values[:, 1]).median()
        self._factor_enabled = bool(key_margin >= 0.1 and value_margin >= 0.1)

    @torch.no_grad()
    def _apply_soft_factors(self) -> None:
        q, k, v, readout = self._parameters[:4]
        query_rows = torch.nonzero(self._q_seen, as_tuple=False).flatten()
        key_rows = torch.nonzero(self._k_seen, as_tuple=False).flatten()
        value_rows = torch.nonzero(self._v_seen, as_tuple=False).flatten()
        if query_rows.numel() != readout.shape[0]:
            return

        query_directions = torch.nn.functional.normalize(q[query_rows], dim=1)
        readout_directions = torch.nn.functional.normalize(readout, dim=1)
        key_probabilities = torch.softmax(self._k_evidence[key_rows] / 0.5, dim=1)
        value_probabilities = torch.softmax(
            self._v_evidence[value_rows] / 0.5, dim=1
        )
        key_targets = torch.nn.functional.normalize(
            key_probabilities @ query_directions, dim=1
        ).mul_(4.0)
        value_targets = torch.nn.functional.normalize(
            value_probabilities @ readout_directions, dim=1
        ).mul_(3.5)
        k.index_copy_(
            0, key_rows, torch.lerp(k[key_rows], key_targets, 0.75)
        )
        v.index_copy_(
            0, value_rows, torch.lerp(v[value_rows], value_targets, 0.75)
        )

    @torch.no_grad()
    def step(self, closure=None) -> Any:
        if not self._structured:
            return super().step(closure)

        self._record_factor_evidence()
        # Enable the factor path only when the first gradient already supplies
        # coherent soft assignments.  Otherwise this remains projected AdamW.
        if len(self.state) == 0:
            self._enable_when_evidence_is_coherent()

        bias = self._parameters[4]
        if bias.grad is not None:
            bias.grad.zero_()
        loss = super().step(closure)

        _project_rows(self._parameters[0], 4.5)
        _project_rows(self._parameters[1], 4.0)
        _project_rows(self._parameters[2], 3.5)
        _project_rows(self._parameters[3], 4.5)
        bias.zero_()
        if self._factor_enabled:
            self._apply_soft_factors()
        return loss
