# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from typing import Optional

import torch
from torch import Tensor, nn
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.typing import Adj, PairTensor

from anemoi.models.distributed.graph import ensure_sharded, gather_tensor, halo_exchange
from anemoi.models.distributed.halo import build_halo_info
from anemoi.models.distributed.khop_edges import (
    ANEMOI_DEBUG_SHARDING,
    build_graph_partition_from_shard_info,
    shard_edges_1hop,
)
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo, get_shard_sizes
from anemoi.models.distributed.utils import model_is_distributed
from anemoi.models.layers.mapper import BaseMapper
from anemoi.models.layers.utils import refuse_dropout_when_sharded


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


def shard_patch_graph(
    x: PairTensor,
    edge_attr: Tensor,
    edge_index: Adj,
    shard_info: BipartiteGraphShardInfo,
    model_comm_group: Optional[ProcessGroup] = None,
    edges_are_dst_sorted: bool = True,
) -> tuple[Tensor, int, Tensor, Adj, BipartiteGraphShardInfo]:
    """Restrict a patch graph to the destination nodes of this rank and fetch the source nodes they need.

    A patch cut by a partition boundary has source nodes on other ranks. These are fetched with a halo
    exchange, so that every rank holds all slots of its tokens (gather) or all tokens that contribute
    to its points (scatter).

    Parameters
    ----------
    x : PairTensor
        Node features (src, dst), each sharded or replicated as given by ``shard_info``.
    edge_attr : Tensor
        Edge attributes.
    edge_index : Adj
        Edge index with global node IDs.
    shard_info : BipartiteGraphShardInfo
        Shard metadata of ``x`` and the edges.
    model_comm_group : ProcessGroup, optional
        Model communication group.
    edges_are_dst_sorted : bool, optional
        Whether the edges are already ordered by destination node.

    Returns
    -------
    tuple[Tensor, int, Tensor, Adj, BipartiteGraphShardInfo]
        Source features (own rows, then halo rows), number of destination nodes on this rank, edge
        attributes and relabelled edge index of these nodes, and the updated shard metadata.
    """
    x_src, x_dst = x
    if not model_is_distributed(model_comm_group):
        return x_src, len(x_dst), edge_attr, edge_index, shard_info

    x_src, shard_sizes_src = ensure_sharded(x_src, 0, shard_info.src_nodes, model_comm_group)
    shard_sizes_dst = shard_info.dst_nodes
    if shard_sizes_dst is None:
        shard_sizes_dst = get_shard_sizes(x_dst, 0, model_comm_group)

    shard_sizes_edges = shard_info.edges
    if shard_sizes_edges is None:
        edge_attr, edge_index, shard_sizes_edges = shard_edges_1hop(
            edge_attr,
            edge_index,
            sum(shard_sizes_src),
            sum(shard_sizes_dst),
            model_comm_group,
            edges_are_dst_sorted=edges_are_dst_sorted,
        )

    shard_info = BipartiteGraphShardInfo(src_nodes=shard_sizes_src, dst_nodes=shard_sizes_dst, edges=shard_sizes_edges)
    partition = build_graph_partition_from_shard_info(edge_index, x, shard_info, model_comm_group)
    halo_info = build_halo_info(partition, edge_index, model_comm_group, shard_sizes_edges, debug=ANEMOI_DEBUG_SHARDING)
    x_src = halo_exchange(x_src, halo_info, model_comm_group)
    return x_src, halo_info.num_local_dst_nodes, edge_attr, halo_info.edge_index_local, shard_info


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

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Optional[Tensor] = None,
        edge_index: Optional[Adj] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> PairTensor:
        refuse_dropout_when_sharded(self, model_comm_group)
        src, n, edge_attr, edge_index, shard_info = shard_patch_graph(
            x, edge_attr, edge_index, shard_info, model_comm_group, edges_are_dst_sorted
        )
        slots = edge_attr[:, 0].long()
        keep_channels = getattr(self, "keep_channels", None)
        inputs = src if keep_channels is None else src[:, keep_channels]
        values = gather_slots(inputs, edge_index, slots, n, self.num_slots)
        rows = edge_index[1].long() * self.num_slots + slots
        geometry = src.new_zeros(n * self.num_slots, 3)
        geometry[rows] = torch.cat((edge_attr[:, 1:3], torch.ones_like(edge_attr[:, :1])), dim=1)
        beta = src.new_zeros(n, 2)
        centre = slots == 0
        beta[edge_index[1, centre].long()] = edge_attr[centre, 3:5]
        x_dst = self.projection(torch.cat((values.flatten(1), geometry.reshape(n, -1), beta), dim=1))
        if not keep_x_dst_sharded:
            x_dst = gather_tensor(x_dst, 0, shard_info.dst_nodes, model_comm_group)
        return x[0], x_dst


class PatchScatterMapper(BaseMapper):
    """Project token latents to their slots and average on the data grid."""

    def __init__(self, *, num_slots, num_channels, edge_dim, zero_init=False, readout_scale=None, **kwargs):
        super().__init__(hidden_dim=num_channels, **kwargs)
        if edge_dim != 5:
            raise ValueError("Patch geometry must have five edge columns")
        self.num_slots = num_slots
        self.readout = nn.Linear(self.in_channels_src, num_slots * self.out_channels_dst)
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

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Optional[Tensor] = None,
        edge_index: Optional[Adj] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> Tensor:
        refuse_dropout_when_sharded(self, model_comm_group)
        src, num_dst, edge_attr, edge_index, shard_info = shard_patch_graph(
            x, edge_attr, edge_index, shard_info, model_comm_group, edges_are_dst_sorted
        )
        patches = self.readout(src).reshape(len(src), self.num_slots, self.out_channels_dst)
        result = scatter_slots(patches, edge_index, edge_attr[:, 0].long(), num_dst)
        scale = getattr(self, "readout_scale", None)
        if scale is not None:
            dtype = torch.promote_types(result.dtype, torch.float32)
            result = result.to(dtype) * scale.to(dtype)
        if not keep_x_dst_sharded:
            result = gather_tensor(result, 0, shard_info.dst_nodes, model_comm_group)
        return result
