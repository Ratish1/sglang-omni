# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
from torch import nn


class TransposedLinear(nn.Linear):
    """A bias-free linear layer that multiplies by a stored transposed copy of its weight."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.transposed_weight: torch.Tensor | None = None

    def store_transposed_weight(self) -> None:
        # note (ratish): A layer that widens its input keeps nn.Linear's product, which cuBLAS serves at one speed for any number of rows.
        if self.in_features >= self.out_features:
            self.transposed_weight = self.weight.detach().t().contiguous()
        else:
            pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # note (ratish): From seven rows on, cuBLAS serves the transposed product nn.Linear asks for with a kernel that took 31 microseconds a call against 13 on an H200, and a gesture step makes hundreds of such products. Up to six rows both products give the same bits.
        if self.transposed_weight is None:
            return super().forward(x)
        else:
            return x @ self.transposed_weight


__all__ = ["TransposedLinear"]
