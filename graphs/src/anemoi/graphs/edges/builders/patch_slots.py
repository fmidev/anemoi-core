# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from anemoi.graphs.edges.builders.base import BaseEdgeConnectionBuilder
from anemoi.graphs.generate.transforms import latlon_rad_to_cartesian_np


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def patch_slots(resolution, data_resolution=8):
    """Return mesh vertices and labelled patch positions and geometry.

    The patch points are the vertices of the mesh refined to ``data_resolution``, one (7 slots) or two
    (19 slots) levels finer than the tokens.

    Slot 1 is the coarse neighbour nearest north, with subsequent slots
    counter-clockwise viewed from outside. Pentagon rings end in an absent slot.
    """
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
    """Connect R8 data points and R6 or R7 tokens with labelled slots."""

    def __init__(self, source_name, target_name, token_resolution, reverse=False, template_dataset=None):
        super().__init__(source_name, target_name)
        if token_resolution not in (6, 7):
            raise ValueError("Token resolution must be 6 or 7")
        self.token_resolution = token_resolution
        self.data_resolution = 8
        self.reverse = reverse
        self.template_dataset = template_dataset

    def compute_edge_index_from_coords(self, source_coords, target_coords):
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
            self.geometry = torch.as_tensor(geometry, dtype=torch.float32, device=self.device)
            return torch.as_tensor(np.stack((np.arange(len(tokens)), tokens)))
        vertices, points, tokens, geometry = patch_slots(self.token_resolution, self.data_resolution)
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

    def compute_edge_index(self, source_nodes, target_nodes):
        return self.compute_edge_index_from_coords(source_nodes.x, target_nodes.x)

    def register_edges(self, graph):
        if "edge_index" in graph[self.name]:
            raise ValueError("PatchSlotEdges must be the sole edge builder")
        super().register_edges(graph)
        graph[self.name].patch_geometry = self.geometry
