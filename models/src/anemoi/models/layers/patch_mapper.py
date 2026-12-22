# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import torch
from torch import nn

from anemoi.models.layers.mapper import BaseMapper


def gather_slots(x, edge_index, slots, num_tokens, num_slots):
    """Gather fine-grid values into zero-padded token slots."""
    src, dst = edge_index.long()
    rows = dst * num_slots + slots
    patches = x.new_zeros(num_tokens * num_slots, x.shape[-1])
    patches[rows] = x[src]
    return patches.reshape(num_tokens, num_slots, -1)


def scatter_slots(patches, edge_index, slots, num_data):
    """Average all valid slot values contributing to each fine-grid point."""
    src, dst = edge_index.long()
    values = patches[src, slots]
    result = values.new_zeros(num_data, values.shape[-1]).index_add(0, dst, values)
    count = values.new_zeros(num_data, 1).index_add(0, dst, torch.ones_like(values[:, :1]))
    return result / count


class PatchGatherMapper(BaseMapper):
    """Gather and project labelled fine-grid patches to token latents."""

    def __init__(self, *, num_slots, num_channels, edge_dim, exclude_channels=None, **kwargs):
        super().__init__(hidden_dim=num_channels, **kwargs)
        if edge_dim != 5:
            raise ValueError("Patch geometry must have five edge columns")
        self.num_slots = num_slots
        excluded = set(exclude_channels or [])
        if not excluded <= set(range(self.in_channels_src)):
            raise ValueError("Excluded channels must be valid source feature indices")
        self.keep_channels = [i for i in range(self.in_channels_src) if i not in excluded] if excluded else None
        num_inputs = self.in_channels_src - len(excluded)
        self.projection = nn.Linear(num_slots * (num_inputs + 3) + 2, num_channels)

    def pre_process(self, x):
        return x

    def post_process(self, x_dst):
        return x_dst

    def forward(self, x, batch_size, shard_info, edge_attr=None, edge_index=None, model_comm_group=None, **kwargs):
        if model_comm_group is not None:
            raise ValueError("PatchGatherMapper requires an unsharded grid")
        src, dst = x
        slots = edge_attr[:, 0].long()
        n = len(dst)
        keep_channels = getattr(self, "keep_channels", None)
        inputs = src if keep_channels is None else src[:, keep_channels]
        values = gather_slots(inputs, edge_index, slots, n, self.num_slots)
        rows = edge_index[1].long() * self.num_slots + slots
        geometry = src.new_zeros(n*self.num_slots, 3)
        geometry[rows] = torch.cat((edge_attr[:, 1:3], torch.ones_like(edge_attr[:, :1])), dim=1)
        beta = src.new_zeros(n, 2)
        centre = slots == 0
        beta[edge_index[1, centre].long()] = edge_attr[centre, 3:5]
        return src, self.projection(torch.cat((values.flatten(1), geometry.reshape(n, -1), beta), dim=1))


class PatchScatterMapper(BaseMapper):
    """Project token latents to their slots and average on the data grid."""

    def __init__(self, *, num_slots, num_channels, edge_dim, zero_init=False, readout_scale=None, **kwargs):
        super().__init__(hidden_dim=num_channels, **kwargs)
        if edge_dim != 5:
            raise ValueError("Patch geometry must have five edge columns")
        self.num_slots = num_slots
        self.readout = nn.Linear(self.in_channels_src, num_slots*self.out_channels_dst)
        nn.init.zeros_(self.readout.bias)
        if zero_init:
            nn.init.zeros_(self.readout.weight)
        if readout_scale is not None:
            scale = torch.as_tensor(readout_scale, dtype=torch.float32)
            if scale.shape != (self.out_channels_dst,) or not torch.all(torch.isfinite(scale) & (scale > 0)):
                raise ValueError("Readout scales must be finite positive values for each output channel")
            self.register_buffer("readout_scale", scale)
        else:
            self.readout_scale = None

    def pre_process(self, x):
        return x

    def post_process(self, x_dst):
        return x_dst

    def forward(self, x, batch_size, shard_info, edge_attr=None, edge_index=None, model_comm_group=None, **kwargs):
        if model_comm_group is not None:
            raise ValueError("PatchScatterMapper requires an unsharded grid")
        src, dst = x
        patches = self.readout(src).reshape(len(src), self.num_slots, self.out_channels_dst)
        result = scatter_slots(patches, edge_index, edge_attr[:, 0].long(), len(dst))
        scale = getattr(self, "readout_scale", None)
        if scale is not None:
            result = result.float() * scale.float()
        return result
