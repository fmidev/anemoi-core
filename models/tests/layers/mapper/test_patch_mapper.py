# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import pytest
import torch
from torch_geometric.data import HeteroData

from anemoi.graphs.edges import CutOffEdges, ReversedCutOffEdges
from anemoi.graphs.edges.attributes import EdgeDirection, PatchSlot
from anemoi.graphs.nodes import TriNodes
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.layers.graph_provider import StaticGraphProvider
from anemoi.models.layers.mapper import PatchGatherMapper, PatchScatterMapper
from anemoi.models.layers.utils import load_layer_kernels

RESOLUTION = 2  # of the tokens


def build_patch_graph(num_slots: int) -> HeteroData:
    """Data grid, tokens, and the edges between them in both directions."""
    graph = HeteroData()
    TriNodes(RESOLUTION + {1: 0, 7: 1, 19: 2}[num_slots], "data").update_graph(graph)
    TriNodes(RESOLUTION, "hidden").update_graph(graph)
    for builder in (
        CutOffEdges("data", "hidden", cutoff_distance_km=1070),
        ReversedCutOffEdges("hidden", "data", cutoff_distance_km=1070),
    ):
        builder.update_graph(graph)
        edges, nodes = graph[builder.name], (graph[builder.source_name], graph[builder.target_name])
        edges.patch_slot = PatchSlot()(nodes, edges.edge_index)
        edges.edge_dirs = EdgeDirection(legacy=False)(nodes, edges.edge_index)
    return graph.to("cpu")


def _edges(graph: HeteroData, source: str, target: str, batch_size: int = 1) -> dict:
    """Arguments of a patch mapper on these edges, with the slot as the only attribute."""
    provider = StaticGraphProvider(
        graph[source, "to", target], ["patch_slot"], graph[source].num_nodes, graph[target].num_nodes, 0
    )
    edge_attr, edge_index, _ = provider.get_edges(batch_size)
    return dict(batch_size=batch_size, shard_info=BipartiteGraphShardInfo(), edge_attr=edge_attr, edge_index=edge_index)


def _identity_mappers(num_slots: int, channels: int) -> tuple[PatchGatherMapper, PatchScatterMapper]:
    """Mappers whose tokens are the values in the slots."""
    width = channels * num_slots
    common = dict(num_slots=num_slots, num_channels=width, edge_dim=1, layer_kernels=load_layer_kernels(instance=False))
    gather = PatchGatherMapper(in_channels_src=channels, in_channels_dst=1, **common)
    scatter = PatchScatterMapper(in_channels_src=width, in_channels_dst=1, out_channels_dst=channels, **common)
    with torch.no_grad():
        gather.projection.weight.copy_(torch.eye(width))
        gather.projection.bias.zero_()
        scatter.readout.weight.copy_(torch.eye(width))
    return gather, scatter


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("num_slots", [1, 7, 19])
def test_scatter_inverts_gather(num_slots: int, batch_size: int):
    """With identity weights the tokens hold every value of their patch, and the readout returns it."""
    graph = build_patch_graph(num_slots)
    num_data, num_tokens = graph["data"].num_nodes, graph["hidden"].num_nodes
    gather, scatter = _identity_mappers(num_slots, channels=2)
    x = torch.randn(batch_size * num_data, 2)
    _, latent = gather((x, torch.zeros(batch_size * num_tokens, 1)), **_edges(graph, "data", "hidden", batch_size))
    x_back = scatter((latent, x), **_edges(graph, "hidden", "data", batch_size))
    torch.testing.assert_close(x_back, x, rtol=0, atol=1e-6)

    # Exact but at the points of the pentagons' rings
    point, token = graph["data", "to", "hidden"].edge_index
    ring = point[torch.bincount(token)[token] < num_slots]
    other = torch.ones(num_data, dtype=torch.bool).index_fill(0, ring.long(), False).repeat(batch_size)
    assert torch.equal(x_back[other], x[other])


@pytest.mark.parametrize("num_slots", [7, 19])
def test_pentagon_interpolation(num_slots: int):
    """A constant and a linear function of position reach the six slots of a pentagon's ring exactly."""
    graph = build_patch_graph(num_slots)
    edges = graph["data", "to", "hidden"]
    (point, token), slot = edges.edge_index.long(), edges.patch_slot.squeeze(-1).long()
    lat, lon = graph["data"].x.double().T
    position = torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), dim=1)
    x = torch.cat((torch.ones(len(position), 1), position), dim=1).float()
    gather, scatter = _identity_mappers(num_slots, channels=4)
    _, latent = gather((x, torch.zeros(graph["hidden"].num_nodes, 1)), **_edges(graph, "data", "hidden"))
    patches = latent.unflatten(1, (num_slots, 4)).double()
    torch.testing.assert_close(patches[..., 0], torch.ones_like(patches[..., 0]))

    pentagons = (torch.bincount(token) < num_slots).nonzero().squeeze(-1)
    assert len(pentagons) == 12
    for pentagon in pentagons:
        own = token == pentagon
        points = dict(zip(slot[own].tolist(), position[point[own]]))
        axis = points[0]
        for first in range(1, num_slots, 6):
            start = points[num_slots + first]
            for k in range(6):  # the ring's first point, turned about the token by 60 degrees k times
                angle = torch.deg2rad(torch.tensor(60.0 * k - 6 * (first == 7), dtype=torch.float64))
                turned = start * angle.cos() + axis.cross(start, dim=0) * angle.sin()
                turned = turned + axis * (axis @ start) * (1 - angle.cos())
                torch.testing.assert_close(patches[pentagon, first + k, 1:], turned, rtol=0, atol=1e-6)

    ones = scatter((torch.ones_like(latent), x), **_edges(graph, "hidden", "data"))
    torch.testing.assert_close(ones, torch.ones_like(ones))
