# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The patch mappers give the same outputs and gradients whether or not the grid is split.

Run with ``pytest --distributed [--distributed-world-size N]``.
"""

import pytest
import torch
import torch.distributed as dist

from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.layers.graph_provider import StaticGraphProvider
from anemoi.models.layers.mapper import PatchGatherMapper, PatchScatterMapper
from anemoi.models.layers.utils import load_layer_kernels
from tests.distributed._distributed_runner import _run_distributed_test
from tests.distributed.test_icosahedral_sharding import split_points
from tests.layers.mapper.test_patch_mapper import build_patch_graph

CHANNELS, WIDTH = 3, 8


def _build(mapper: str, num_slots: int) -> tuple[torch.nn.Module, StaticGraphProvider]:
    """A patch mapper and the provider of its edges."""
    graph = build_patch_graph(num_slots)
    common = dict(
        in_channels_dst=1, num_channels=WIDTH, num_slots=num_slots, layer_kernels=load_layer_kernels(instance=False)
    )
    if mapper == "gather":
        source, target, attributes = "data", "hidden", ["patch_slot", "edge_dirs"]
        layer = PatchGatherMapper(in_channels_src=CHANNELS, edge_dim=3, **common)
    else:
        source, target, attributes = "hidden", "data", ["patch_slot"]
        layer = PatchScatterMapper(in_channels_src=WIDTH, out_channels_dst=CHANNELS, **common)
    provider = StaticGraphProvider(
        graph[source, "to", target], attributes, graph[source].num_nodes, graph[target].num_nodes, 0
    )
    return layer, provider


def _split_matches_whole_grid(rank, world_size, device, group, mapper, num_slots, split):
    dtype, tolerance = (torch.float64, 1e-10) if device.type == "cpu" else (torch.float32, 1e-5)
    torch.manual_seed(0)
    layer, provider = (module.to(device, dtype) for module in _build(mapper, num_slots))
    num_src, num_dst = provider.edge_inc[:, 0].tolist()

    def run(x, src_sizes, dst_sizes, group):
        edge_attr, edge_index, edge_sizes = provider.get_edges(1, model_comm_group=group)
        out = layer(
            (x, x.new_zeros(dst_sizes[rank if group else 0], 1)),
            1,
            BipartiteGraphShardInfo(src_sizes, dst_sizes, edge_sizes),
            edge_attr,
            edge_index,
            model_comm_group=group,
            keep_x_dst_sharded=True,
        )
        return out[1] if mapper == "gather" else out

    def assert_close(actual, expected, name):
        atol = tolerance * expected.abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=0, atol=atol, msg=lambda m: f"{name}: {m}")

    x_ref = torch.randn(num_src, layer.in_channels_src, dtype=torch.float64).to(device, dtype).requires_grad_()
    out_ref = run(x_ref, [num_src], [num_dst], None)
    weights = torch.randn(out_ref.shape, dtype=torch.float64).to(device, dtype)
    (out_ref * weights).sum().backward()
    gradients_ref = {name: parameter.grad.clone() for name, parameter in layer.named_parameters()}
    layer.zero_grad()

    # The graph provider gives every rank the edges of a balanced split of the destination nodes.
    src_sizes, dst_sizes = split_points(num_src, world_size, split), split_points(num_dst, world_size, "balanced")
    own_src, own_dst = (slice(sum(sizes[:rank]), sum(sizes[: rank + 1])) for sizes in (src_sizes, dst_sizes))
    x = x_ref[own_src].detach().clone().requires_grad_()
    out = run(x, src_sizes, dst_sizes, group)
    (out * weights[own_dst]).sum().backward()

    assert_close(out, out_ref[own_dst].detach(), "output")
    assert_close(x.grad, x_ref.grad[own_src], "input gradient")
    for name, parameter in layer.named_parameters():
        dist.all_reduce(parameter.grad, group=group)
        assert_close(parameter.grad, gradients_ref[name], name)


@pytest.mark.distributed
@pytest.mark.parametrize("split", ["balanced", "uneven"])
@pytest.mark.parametrize("num_slots", [1, 7, 19])
@pytest.mark.parametrize("mapper", ["gather", "scatter"])
def test_split_matches_whole_grid(mapper, num_slots, split, distributed_backend, distributed_world_size) -> None:
    _run_distributed_test(
        _split_matches_whole_grid,
        backend=distributed_backend,
        world_size=distributed_world_size,
        mapper=mapper,
        num_slots=num_slots,
        split=split,
    )
