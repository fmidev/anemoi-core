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
    TriNodes(RESOLUTION + {7: 1, 19: 2}[num_slots], "data").update_graph(graph)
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


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("num_slots", [7, 19])
def test_scatter_inverts_gather(num_slots: int, batch_size: int):
    """With identity weights the tokens hold every value of their patch, and the readout returns it."""
    graph = build_patch_graph(num_slots)
    num_data, num_tokens = graph["data"].num_nodes, graph["hidden"].num_nodes
    width = 2 * num_slots
    common = dict(num_slots=num_slots, num_channels=width, edge_dim=1, layer_kernels=load_layer_kernels(instance=False))
    gather = PatchGatherMapper(in_channels_src=2, in_channels_dst=1, **common)
    scatter = PatchScatterMapper(in_channels_src=width, in_channels_dst=1, out_channels_dst=2, **common)
    with torch.no_grad():
        gather.projection.weight.copy_(torch.eye(width))
        gather.projection.bias.zero_()
        scatter.readout.weight.copy_(torch.eye(width))

    def edges(source: str, target: str) -> dict:
        provider = StaticGraphProvider(
            graph[source, "to", target], ["patch_slot"], graph[source].num_nodes, graph[target].num_nodes, 0
        )
        edge_attr, edge_index, _ = provider.get_edges(batch_size)
        return dict(
            batch_size=batch_size, shard_info=BipartiteGraphShardInfo(), edge_attr=edge_attr, edge_index=edge_index
        )

    x = 1 + torch.arange(2.0 * batch_size * num_data).reshape(-1, 2)
    _, latent = gather((x, torch.zeros(batch_size * num_tokens, 1)), **edges("data", "hidden"))
    assert (latent == 0).sum() == 2 * batch_size * 12 * (num_slots // 6)  # the absent slots of the pentagons
    assert torch.equal(scatter((latent, x), **edges("hidden", "data")), x)
