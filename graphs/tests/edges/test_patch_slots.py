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

from anemoi.graphs.edges import KNNEdges, PatchSlotEdges
from anemoi.graphs.nodes import TriNodes

TOKEN_RESOLUTION = 2


def _patches(graph: HeteroData, refinement: int, reverse: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Data node of every (token, slot), -1 where absent, and the geometry in the same order."""
    names = ("hidden", "data") if reverse else ("data", "hidden")
    builder = PatchSlotEdges(*names, TOKEN_RESOLUTION, reverse=reverse)
    edge_index = builder.compute_edge_index(graph[names[0]], graph[names[1]])
    data, token = edge_index.flip(0) if reverse else edge_index
    slot = builder.geometry[:, 0].long()
    shape = (graph["hidden"].num_nodes, {1: 7, 2: 19}[refinement])
    nodes = torch.full(shape, -1)
    nodes[token, slot] = data
    geometry = torch.zeros(*shape, 5)
    geometry[token, slot] = builder.geometry
    return nodes, geometry


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("refinement", [1, 2])
def test_patches_do_not_depend_on_the_order_of_the_data_nodes(refinement: int, reverse: bool):
    graph = HeteroData()
    TriNodes(TOKEN_RESOLUTION + refinement, "data").update_graph(graph)
    TriNodes(TOKEN_RESOLUTION, "hidden").update_graph(graph)
    nodes, geometry = _patches(graph, refinement, reverse)

    order = torch.randperm(graph["data"].num_nodes, generator=torch.Generator().manual_seed(0))
    graph["data"].x = graph["data"].x[order]
    permuted_nodes, permuted_geometry = _patches(graph, refinement, reverse)

    present = nodes >= 0
    assert (~present).sum() == 12 * {1: 1, 2: 3}[refinement]  # absent slots of the pentagons
    assert torch.equal(present, permuted_nodes >= 0)
    assert not torch.equal(nodes, permuted_nodes)
    assert torch.equal(order[permuted_nodes[present]], nodes[present])
    assert torch.equal(geometry, permuted_geometry)


@pytest.mark.parametrize("data_resolution", [TOKEN_RESOLUTION, TOKEN_RESOLUTION + 3])
def test_data_mesh_must_be_one_or_two_levels_finer(data_resolution: int):
    graph = HeteroData()
    TriNodes(data_resolution, "data").update_graph(graph)
    TriNodes(TOKEN_RESOLUTION, "hidden").update_graph(graph)
    with pytest.raises(ValueError, match="one or two levels finer"):
        PatchSlotEdges("data", "hidden", TOKEN_RESOLUTION).update_graph(graph)


@pytest.mark.parametrize("patches_first", [False, True])
def test_must_be_the_only_builder(patches_first: bool):
    graph = HeteroData()
    TriNodes(TOKEN_RESOLUTION + 1, "data").update_graph(graph)
    TriNodes(TOKEN_RESOLUTION, "hidden").update_graph(graph)
    builders = [KNNEdges("data", "hidden", 1), PatchSlotEdges("data", "hidden", TOKEN_RESOLUTION)]
    first, second = builders[::-1] if patches_first else builders
    first.update_graph(graph)
    with pytest.raises(ValueError, match="must be the only"):
        second.update_graph(graph)


def test_other_builders_can_use_the_attribute_name():
    """The builders of edges with an attribute called ``patch_geometry`` can still be combined."""
    graph = HeteroData()
    TriNodes(TOKEN_RESOLUTION + 1, "data").update_graph(graph)
    TriNodes(TOKEN_RESOLUTION, "hidden").update_graph(graph)
    KNNEdges("data", "hidden", 1).update_graph(graph)
    graph["data", "to", "hidden"].patch_geometry = torch.zeros(graph["data", "to", "hidden"].num_edges, 5)
    KNNEdges("data", "hidden", 2).update_graph(graph)
    assert graph["data", "to", "hidden"].num_edges == 2 * graph["hidden"].num_nodes
