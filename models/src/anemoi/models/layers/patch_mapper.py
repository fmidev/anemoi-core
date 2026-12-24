# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Optional

import torch
from torch import Tensor, nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import offload_wrapper
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.typing import Adj, PairTensor
from torch_geometric.utils import scatter

from anemoi.models.distributed.graph import ensure_sharded, gather_tensor, halo_exchange, shard_tensor
from anemoi.models.distributed.halo import build_halo_info
from anemoi.models.distributed.khop_edges import (
    ANEMOI_DEBUG_SHARDING,
    GraphPartition,
    build_graph_partition,
    build_graph_partition_from_shard_info,
    ensure_edges_are_dst_sorted,
)
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.distributed.utils import model_is_distributed
from anemoi.models.layers.mapper import NUM_CHUNKS_INFERENCE_MAPPER, BaseMapper
from anemoi.models.layers.utils import maybe_checkpoint, refuse_dropout_when_sharded


def gather_slots(values: Tensor, tokens: Tensor, slots: Tensor, num_tokens: int, num_slots: int) -> Tensor:
    """Arrange one row of values per edge in the slots of the tokens; absent slots are zero.

    Parameters
    ----------
    values : Tensor
        Values of shape (edges, channels).
    tokens : Tensor
        Token of each edge.
    slots : Tensor
        Slot of each edge.
    num_tokens : int
        Number of tokens.
    num_slots : int
        Number of slots per token.

    Returns
    -------
    Tensor
        Values of shape (num_tokens, num_slots * channels).
    """
    patches = values.new_zeros(num_tokens * num_slots, values.shape[-1])
    patches[tokens.long() * num_slots + slots] = values
    return patches.reshape(num_tokens, num_slots * values.shape[-1])


def shard_patch_graph(
    x: PairTensor,
    edge_attr: Tensor,
    edge_index: Adj,
    shard_info: BipartiteGraphShardInfo,
    model_comm_group: Optional[ProcessGroup] = None,
) -> tuple[PairTensor, Tensor, Adj, BipartiteGraphShardInfo]:
    """Shard a patch graph to the local rank, as ``shard_graph_to_local``, but with a halo exchange.

    A patch reads a few source nodes of other ranks. Fetching only these avoids holding the source
    features of the whole data grid on every rank.

    Parameters
    ----------
    x : PairTensor
        Node features (src, dst).
    edge_attr : Tensor
        Edge attributes.
    edge_index : Adj
        Edge indices with global node IDs (assumed dst-sorted).
    shard_info : BipartiteGraphShardInfo
        Current shard metadata.
    model_comm_group : ProcessGroup, optional
        Model communication group.

    Returns
    -------
    tuple[PairTensor, Tensor, Adj, BipartiteGraphShardInfo]
        Local (x_src with its halo, x_dst), edge_attr, relabelled edge_index, updated shard_info.
    """
    if not model_is_distributed(model_comm_group):
        return x, edge_attr, edge_index, shard_info

    x_src, shard_sizes_src = ensure_sharded(x[0], 0, shard_info.src_nodes, model_comm_group)
    x_dst, shard_sizes_dst = ensure_sharded(x[1], 0, shard_info.dst_nodes, model_comm_group)
    shard_info = replace(shard_info, src_nodes=shard_sizes_src, dst_nodes=shard_sizes_dst)
    partition = build_graph_partition_from_shard_info(edge_index, (x_src, x_dst), shard_info, model_comm_group)
    halo_info = build_halo_info(partition, edge_index, model_comm_group, shard_info.edges, debug=ANEMOI_DEBUG_SHARDING)
    if not shard_info.edges_are_sharded():
        edge_attr = shard_tensor(edge_attr, 0, partition.edge_splits, model_comm_group)
    shard_info = replace(shard_info, edges=partition.edge_splits)

    x_src = halo_exchange(x_src, halo_info, model_comm_group)
    return (x_src, x_dst), edge_attr, halo_info.edge_index_local, shard_info


class PatchBaseMapper(BaseMapper, ABC):
    """Mapper between fine-grid points and tokens that hold one slot per point of their patch.

    The edges carry the ``patch_geometry`` of :class:`~anemoi.graphs.edges.builders.patch_slots.PatchSlotEdges`.
    As in the point-wise mappers, the destination node features and ``cond`` are not used.
    """

    def __init__(
        self,
        *,
        num_channels: int,
        num_slots: int,
        edge_dim: int,
        num_chunks: int = 1,
        cpu_offload: bool = False,
        **kwargs,
    ) -> None:
        """Initialize PatchBaseMapper.

        Parameters
        ----------
        num_channels : int
            Width of the tokens
        num_slots : int
            Number of slots per token
        edge_dim : int
            Edge feature dimension, five for the patch geometry
        num_chunks : int, optional
            Number of chunks to split the destination nodes into, by default 1
        cpu_offload : bool, optional
            Whether to offload the tensors saved by the linear layer to CPU, by default False
        **kwargs : dict
            Arguments of :class:`~anemoi.models.layers.mapper.BaseMapper`
        """
        super().__init__(hidden_dim=num_channels, cpu_offload=cpu_offload, **kwargs)
        if edge_dim != 5:
            raise ValueError(f"{self.__class__.__name__} needs the five columns of patch_geometry, got {edge_dim}.")
        self.num_slots = num_slots
        self.num_chunks = num_chunks
        self.cpu_offload = cpu_offload

    def pre_process(self, x: PairTensor) -> PairTensor:
        return x

    def post_process(self, x_dst: Tensor) -> Tensor:
        return x_dst

    @abstractmethod
    def map_patches(self, x_src: Tensor, edge_attr: Tensor, edge_index: Adj, num_dst: int) -> Tensor:
        """Compute the output at ``num_dst`` destination nodes from all their edges."""

    def run_chunk(
        self, chunk_partition: GraphPartition, chunk_id: int, x: PairTensor, edge_attr: Tensor, edge_index: Adj
    ) -> Tensor:
        (x_src, x_dst), edge_attr, edge_index, _ = chunk_partition.materialise(chunk_id, x, edge_attr, edge_index)
        return self.map_patches(x_src, edge_attr, edge_index, x_dst.shape[0])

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
        edge_attr, edge_index = ensure_edges_are_dst_sorted(
            edge_attr,
            edge_index,
            num_dst=sum(shard_info.dst_nodes) if shard_info.dst_is_sharded() else x[1].size(0),
            edges_are_sharded=shard_info.edges_are_sharded(),
            model_comm_group=model_comm_group,
            edges_are_dst_sorted=edges_are_dst_sorted,
        )
        x, edge_attr, edge_index, shard_info = shard_patch_graph(
            self.pre_process(x), edge_attr, edge_index, shard_info, model_comm_group
        )

        num_chunks = max(self.num_chunks, NUM_CHUNKS_INFERENCE_MAPPER)
        chunk_partition = build_graph_partition(edge_index, num_chunks, (x[0].shape[0], x[1].shape[0]))
        out_dst = torch.cat(
            [
                maybe_checkpoint(
                    self.run_chunk, self.gradient_checkpointing, chunk_partition, chunk_id, x, edge_attr, edge_index
                )
                for chunk_id in range(num_chunks)
            ]
        )
        out_dst = self.post_process(out_dst)

        if not keep_x_dst_sharded:
            out_dst = gather_tensor(out_dst, 0, shard_info.dst_nodes, model_comm_group)

        return out_dst


class PatchGatherMapper(PatchBaseMapper):
    """Patch Mapper from data -> hidden: one linear projection of all the points of a token."""

    def __init__(self, *, exclude_channels: Optional[list[int]] = None, **kwargs) -> None:
        """Initialize PatchGatherMapper.

        Parameters
        ----------
        exclude_channels : list[int], optional
            Positions of the source channels that are not read, by default None
        **kwargs : dict
            Arguments of :class:`PatchBaseMapper`
        """
        super().__init__(**kwargs)
        excluded = set(exclude_channels or [])
        if not excluded <= set(range(self.in_channels_src)):
            raise ValueError("Excluded channels must be valid source feature indices")
        self.keep_channels = [i for i in range(self.in_channels_src) if i not in excluded] if excluded else None

        num_inputs = self.num_slots * (self.in_channels_src - len(excluded) + 3) + 2
        self.projection = self.layer_factory.Linear(num_inputs, self.hidden_dim)
        if self.cpu_offload:
            self.projection = offload_wrapper(self.projection)

    def pre_process(self, x: PairTensor) -> PairTensor:
        x_src, x_dst = x
        return x_src if self.keep_channels is None else x_src[:, self.keep_channels], x_dst

    def map_patches(self, x_src: Tensor, edge_attr: Tensor, edge_index: Adj, num_dst: int) -> Tensor:
        src, dst = edge_index
        slots = edge_attr[:, 0].long()
        values = gather_slots(x_src[src], dst, slots, num_dst, self.num_slots)
        # Angle and distance of every point, and whether the slot is present
        geometry = torch.cat((edge_attr[:, 1:3], torch.ones_like(edge_attr[:, :1])), dim=1)
        geometry = gather_slots(geometry, dst, slots, num_dst, self.num_slots)
        # Orientation of the token, stored on the edge of its centre
        orientation = edge_attr.new_zeros(num_dst, 2)
        centre = slots == 0
        orientation[dst[centre]] = edge_attr[centre, 3:5]
        return self.projection(torch.cat((values, geometry, orientation), dim=1))

    def forward(self, x: PairTensor, *args, **kwargs) -> PairTensor:
        return x[0], super().forward(x, *args, **kwargs)


class PatchScatterMapper(PatchBaseMapper):
    """Patch Mapper from hidden -> data: a linear readout of every slot, averaged over the tokens of a point."""

    def __init__(self, *, zero_init: bool = False, readout_scale: Optional[list[float]] = None, **kwargs) -> None:
        """Initialize PatchScatterMapper.

        Parameters
        ----------
        zero_init : bool, optional
            Whether to initialise the weights of the readout to zero, by default False
        readout_scale : list[float], optional
            Multiplier of each output channel, applied in float32, by default None
        **kwargs : dict
            Arguments of :class:`PatchBaseMapper`
        """
        super().__init__(**kwargs)
        self.readout = self.layer_factory.Linear(self.in_channels_src, self.num_slots * self.out_channels_dst)
        nn.init.zeros_(self.readout.bias)
        if zero_init:
            nn.init.zeros_(self.readout.weight)
        if self.cpu_offload:
            self.readout = offload_wrapper(self.readout)

        if readout_scale is not None:
            readout_scale = torch.as_tensor(readout_scale, dtype=torch.float32)
            if readout_scale.shape != (self.out_channels_dst,) or not torch.all(
                torch.isfinite(readout_scale) & (readout_scale > 0)
            ):
                raise ValueError("Readout scales must be finite positive values for each output channel")
        self.register_buffer("readout_scale", readout_scale)

    def map_patches(self, x_src: Tensor, edge_attr: Tensor, edge_index: Adj, num_dst: int) -> Tensor:
        src, dst = edge_index.long()
        patches = self.readout(x_src).reshape(len(x_src), self.num_slots, self.out_channels_dst)
        return scatter(patches[src, edge_attr[:, 0].long()], dst, dim=0, dim_size=num_dst, reduce="mean")

    def post_process(self, x_dst: Tensor) -> Tensor:
        return x_dst if self.readout_scale is None else x_dst.float() * self.readout_scale.float()
