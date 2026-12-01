# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate shared load-plan destinations into M2N receive operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.distributed.weight_transfer.m2n_common import (
    M2NLayout,
    M2NParamMeta,
    layout_box,
)

if TYPE_CHECKING:
    from vllm.model_executor.model_loader.reload.plan import Box


@dataclass(slots=True)
class M2NDestination:
    """One worker's receive operation under a collectively agreed layout."""

    kind: str  # direct, staged, fallback, skip
    layout: M2NLayout | None = None
    box: Box = ()
    tensor: torch.Tensor | None = None
    copies: tuple[tuple[tuple[slice, ...], torch.Tensor], ...] = ()

    @property
    def direct(self) -> bool:
        return self.kind == "direct"


def accepted_layouts(
    boxes: tuple[Box, ...] | None,
    dest: list[tuple[Box, torch.Tensor]] | None,
    meta: M2NParamMeta,
    candidates: list[M2NLayout],
    worker: int,
) -> int:
    """Candidates whose received box covers this worker's planned writes."""
    if boxes is None:
        return (1 << (len(candidates) + 1)) - 1
    full = tuple((0, size) for size in meta.shape)
    mask = 0
    for index, layout in enumerate(candidates):
        box = layout_box(layout, meta.shape, worker)
        covers = (
            box == full
            if dest is None
            else all(
                all(a <= c and d <= b for (a, b), (c, d) in zip(box, part))
                for part in boxes
            )
        )
        mask |= int(covers) << index
    return mask


def plan_destination(
    layout: M2NLayout | None,
    dest: list[tuple[Box, torch.Tensor]] | None,
    meta: M2NParamMeta,
    worker: int,
) -> M2NDestination:
    """Receive directly when possible; otherwise copy from a wire-dtype box."""
    if layout is None:
        return M2NDestination("skip")
    box = layout_box(layout, meta.shape, worker)
    if dest is None:
        return M2NDestination("fallback", layout, box)
    shape = tuple(stop - start for start, stop in box)
    if (
        len(dest) == 1
        and dest[0][0] == box
        and dest[0][1].is_contiguous()
        and dest[0][1].dtype == meta.dtype
    ):
        return M2NDestination("direct", layout, box, dest[0][1].view(shape))
    copies = tuple(
        (
            tuple(slice(c - a, d - a) for (a, _), (c, d) in zip(box, part)),
            tensor,
        )
        for part, tensor in dest
    )
    return M2NDestination("staged", layout, box, copies=copies)
