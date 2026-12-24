# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import HeteroData
from torch_geometric.data.storage import NodeStorage

from anemoi.graphs.edges.builders.base import BaseEdgeConnectionBuilder
from anemoi.graphs.generate.icosahedral_diamonds import IcosahedralDiamonds, _unit
from anemoi.graphs.generate.transforms import latlon_rad_to_cartesian_np


def patch_slots(resolution: int, data_resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the patch of every token of a refined icosahedron, with labelled slots.

    The patch points are the vertices of the mesh refined to ``data_resolution``, one (7 slots) or two
    (19 slots) levels finer than the tokens. Slot 0 is the token itself. Slot 1 lies towards the token's
    neighbour nearest north, and the slots of a ring continue counter-clockwise viewed from outside.
    The last slot of each ring is absent at the 12 pentagons.

    Parameters
    ----------
    resolution : int
        Refinement level of the tokens.
    data_resolution : int
        Refinement level of the patch points, one or two levels finer than the tokens.

    Returns
    -------
    vertices : np.ndarray
        Unit vectors of the tokens, shape (tokens, 3).
    points : np.ndarray
        Unit vectors of the patch points, shape (edges, 3); a point shared by two tokens occurs twice.
    tokens : np.ndarray
        Token of each patch point, shape (edges,).
    geometry : np.ndarray
        Slot, angle from slot 1 in radians, distance relative to the mean of the ring, and sine and
        cosine of the angle of slot 1 from north, shape (edges, 5).
    """
    import trimesh

    if data_resolution - resolution not in (1, 2):
        raise ValueError(
            f"The data mesh must be one or two levels finer than the tokens, got levels {data_resolution} and {resolution}."
        )
    mesh = trimesh.creation.icosphere(subdivisions=resolution)
    vertices = mesh.vertices
    edges = mesh.edges_unique
    src, dst = np.concatenate((edges, edges[:, ::-1])).T
    lat = np.arcsin(vertices[:, 2])
    lon = np.arctan2(vertices[:, 1], vertices[:, 0])
    north = np.stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=1)
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=1)
    angle = np.arctan2(-np.sum(vertices[dst] * east[src], axis=1), np.sum(vertices[dst] * north[src], axis=1))
    order = np.lexsort((angle % (2 * np.pi), src))
    src, dst, angle = src[order], dst[order], angle[order]
    counts = np.bincount(src)
    start = np.cumsum(counts) - counts
    rank = np.arange(len(src)) - start[src]
    reference = np.full((len(vertices), 6), np.inf)
    reference[src, rank] = np.abs(angle)
    first = reference.argmin(axis=1)
    k = (rank - first[src]) % counts[src]
    neighbours = np.full((len(vertices), 6), -1)
    neighbours[src, k] = dst
    beta = np.zeros(len(vertices))
    beta[src[k == 0]] = angle[k == 0]
    centre = vertices[src]
    midpoint = _unit(centre + vertices[dst])
    points = [vertices, midpoint]
    tokens = [np.arange(len(vertices)), src]
    labels = [np.zeros(len(vertices), dtype=int), k + 1]
    if data_resolution - resolution == 2:
        following = neighbours[src, (k + 1) % counts[src]]
        other_midpoint = _unit(centre + vertices[following])
        points = [vertices, _unit(centre + midpoint), _unit(midpoint + other_midpoint), midpoint]
        tokens = [tokens[0], src, src, src]
        labels = [labels[0], k + 1, k + 7, k + 13]
    points, tokens, labels = map(np.concatenate, (points, tokens, labels))
    direction = np.arctan2(-np.sum(points * east[tokens], axis=1), np.sum(points * north[tokens], axis=1))
    direction = (direction - beta[tokens] + np.pi) % (2 * np.pi) - np.pi
    distance = np.arctan2(
        np.linalg.norm(np.cross(points, vertices[tokens]), axis=1), np.sum(points * vertices[tokens], axis=1)
    )
    direction[labels == 0] = 0
    for ring in range(1, max(labels) // 6 + 1):
        mask = (labels > 6 * (ring - 1)) & (labels <= 6 * ring)
        distance[mask] /= distance[mask].mean()
    geometry = np.column_stack((labels, direction, distance, np.sin(beta[tokens]), np.cos(beta[tokens])))
    return vertices, points, tokens, geometry


class PatchSlotEdges(BaseEdgeConnectionBuilder):
    """Connect the points of a refined icosahedron to the tokens, one or two levels coarser, whose patch they are in.

    The edges get the attribute ``patch_geometry`` with the slot and position of the point in the
    patch (see :func:`patch_slots`), which the patch mappers of anemoi-models read. It comes from
    the same computation as the connections, so this builder cannot be combined with others.

    Parameters
    ----------
    source_name : str
        The name of the source nodes.
    target_name : str
        The name of the target nodes.
    token_resolution : int
        Refinement level of the tokens. A patch has 7 slots if the points are one level finer, and 19
        if they are two levels finer.
    reverse : bool, optional
        Connect tokens to points instead of points to tokens, by default False.
    template_dataset : str, optional
        Zarr store with the token (``node_index``) and ``patch_geometry`` of every source node, for
        source nodes that are listed once per token and slot. Only for level 6. By default None.
    """

    def __init__(
        self,
        source_name: str,
        target_name: str,
        token_resolution: int,
        reverse: bool = False,
        template_dataset: str | None = None,
    ) -> None:
        super().__init__(source_name, target_name)
        self.token_resolution = token_resolution
        self.reverse = reverse
        self.template_dataset = template_dataset

    def compute_edge_index_from_coords(self, source_coords: torch.Tensor, target_coords: torch.Tensor) -> torch.Tensor:
        """Compute the edge index, and keep the patch geometry in the same order in ``self.geometry``."""
        data, hidden = (target_coords, source_coords) if self.reverse else (source_coords, target_coords)
        if self.template_dataset is not None:
            import zarr

            if self.reverse or self.token_resolution != 6:
                raise ValueError("Templates require forward R6 edges")
            store = zarr.open_group(self.template_dataset, mode="r")
            tokens = store["node_index"][:]
            geometry = store["patch_geometry"][:]
            coords = np.deg2rad(np.column_stack((store["latitudes"][:], store["longitudes"][:])))
            xyz = latlon_rad_to_cartesian_np(coords)
            data_xyz = latlon_rad_to_cartesian_np(data.cpu().numpy().astype(np.float64))
            hidden_xyz = latlon_rad_to_cartesian_np(hidden.cpu().numpy().astype(np.float64))
            centres = geometry[:, 0] == 0
            if len(tokens) != len(data_xyz) or not np.allclose(xyz, data_xyz, atol=1e-6):
                raise ValueError("Template data node ordering does not match metadata")
            if not np.array_equal(tokens[centres], np.arange(len(hidden_xyz))) or not np.allclose(
                xyz[centres], hidden_xyz, atol=1e-6
            ):
                raise ValueError("Template token ordering does not match metadata")
            slots = geometry[:, 0]
            if not np.isin(slots, np.arange(19)).all() or not np.isin(tokens, tokens[centres]).all():
                raise ValueError("Template slots must be from 0 to 18, and template tokens must be hidden nodes")
            if len(np.unique(np.column_stack((tokens, slots)), axis=0)) != len(tokens):
                raise ValueError("Template slots must be unique for each token")
            self.geometry = torch.as_tensor(geometry, dtype=torch.float32, device=self.device)
            return torch.as_tensor(np.stack((np.arange(len(tokens)), tokens)))
        data_resolution = IcosahedralDiamonds.from_num_points(len(data)).resolution
        vertices, points, tokens, geometry = patch_slots(self.token_resolution, data_resolution)
        data_xyz = latlon_rad_to_cartesian_np(data.cpu().numpy().astype(np.float64))
        hidden_xyz = latlon_rad_to_cartesian_np(hidden.cpu().numpy().astype(np.float64))
        distances, data_idx = cKDTree(data_xyz).query(points)
        hidden_distances, hidden_idx = cKDTree(hidden_xyz).query(vertices)
        if distances.max() > 1e-6 or hidden_distances.max() > 1e-6:
            raise ValueError("Patch mesh coordinates do not match graph nodes")
        if len(np.unique(data_idx)) != len(data_xyz) or len(np.unique(hidden_idx)) != len(hidden_xyz):
            raise ValueError("Patch mesh does not cover graph nodes")
        self.geometry = torch.as_tensor(geometry, dtype=torch.float32, device=self.device)
        edge_index = np.stack((data_idx, hidden_idx[tokens]))
        return torch.as_tensor(edge_index[::-1].copy() if self.reverse else edge_index)

    def compute_edge_index(self, source_nodes: NodeStorage, target_nodes: NodeStorage) -> torch.Tensor:
        """Compute the edge indices from the coordinates of the nodes."""
        return self.compute_edge_index_from_coords(source_nodes.x, target_nodes.x)

    def register_edges(self, graph: HeteroData) -> None:
        """Register the edges and their ``patch_geometry`` in the graph in-place."""
        if "edge_index" in graph[self.name]:
            raise ValueError("PatchSlotEdges must be the only edge builder")
        super().register_edges(graph)
        graph[self.name].patch_geometry = self.geometry
