# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Small patch-token graphs, models and batches for the sharding tests.

The token mesh is a refined icosahedron and the data grid is the same mesh refined once (7 slots per
token) or twice (19 slots), as for R7 and R6 tokens on R8 data. Pentagons, shared points and patches
cut by a partition boundary all occur.
"""

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch_geometric.data import HeteroData

from anemoi.graphs.edges import MultiScaleEdges
from anemoi.graphs.edges.builders.patch_slots import PatchSlotEdges, patch_slots
from anemoi.graphs.generate.transforms import cartesian_to_latlon_rad, latlon_rad_to_cartesian
from anemoi.graphs.nodes import TriNodes
from anemoi.models.data import Batch, TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.utils.config import DotDict

TOKEN_RESOLUTION = 2  # 162 tokens
LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
VARIABLES = {
    "data": ["a", "b", "q", "c", "f", "s", "d"],  # "f" varies in time, "s" is invariant, "d" is a diagnostic
    "templates": ["a", "b"],
    "extra": ["e", "f", "s"],  # on the grid of "data"
}
FORCINGS = {"data": ["f", "s"], "templates": [], "extra": ["f", "s"]}
MASKED = "b"  # its targets are missing at some points

CASES = {
    "7 slots, 1 hop": dict(num_slots=7, hops=1, options=False),
    "7 slots, 2 hops, all options": dict(num_slots=7, hops=2, options=True),
    "19 slots, 1 hop, all options": dict(num_slots=19, hops=1, options=True),
    "19 slots, 2 hops": dict(num_slots=19, hops=2, options=False),
    # One encoder reads two datasets on the same edges, and the second one conditions the processor.
    "7 slots, 1 hop, concat_channels": dict(num_slots=7, hops=1, options=True, concat_channels=True),
    # The same model with Anemoi's own mappers on the same edges.
    "graph transformer mappers": dict(num_slots=19, hops=1, options=False, upstream_mappers=True),
}


def build_patch_graph(num_slots: int, hops: int) -> HeteroData:
    """Data grid, templates (one node per token and slot), token mesh, and the edges between them."""
    refinement = {7: 1, 19: 2}[num_slots]
    graph = HeteroData()
    TriNodes(TOKEN_RESOLUTION + refinement, "data").update_graph(graph)
    TriNodes(TOKEN_RESOLUTION, "hidden").update_graph(graph)
    for source, target in (("data", "hidden"), ("hidden", "data")):
        builder = PatchSlotEdges(source, target, 6, reverse=source == "hidden")
        builder.token_resolution = TOKEN_RESOLUTION
        builder.data_resolution = TOKEN_RESOLUTION + refinement
        builder.update_graph(graph)
    MultiScaleEdges("hidden", "hidden", x_hops=hops, scale_resolutions=TOKEN_RESOLUTION).update_graph(graph)
    hidden2hidden = graph["hidden", "to", "hidden"]
    source, target = latlon_rad_to_cartesian(graph["hidden"].x)[hidden2hidden.edge_index]
    hidden2hidden.edge_dirs = target - source

    # Every template point belongs to one token, so its edges are not shared.
    _, points, _, _ = patch_slots(TOKEN_RESOLUTION, TOKEN_RESOLUTION + refinement)
    data2hidden = graph["data", "to", "hidden"]
    graph["templates"].x = torch.as_tensor(cartesian_to_latlon_rad(points), dtype=torch.float32)
    graph["templates", "to", "hidden"].edge_index = torch.stack((torch.arange(len(points)), data2hidden.edge_index[1]))
    graph["templates", "to", "hidden"].patch_geometry = data2hidden.patch_geometry

    graph["extra"].x = graph["data"].x
    graph["extra", "to", "hidden"].edge_index = data2hidden.edge_index
    graph["extra", "to", "hidden"].patch_geometry = data2hidden.patch_geometry
    return graph.to("cpu")


def _model_config(num_slots: int, options: bool, upstream_mappers: bool, concat_channels: bool) -> DictConfig:
    channels = 16
    kernels = {
        "LayerNorm": {"_target_": "torch.nn.LayerNorm", "normalized_shape": channels},
        "Linear": {"_target_": "torch.nn.Linear"},
        "Activation": {"_target_": "torch.nn.GELU"},
    }
    block = {
        "num_channels": channels,
        "num_chunks": 2,
        "mlp_hidden_ratio": 2,
        "num_heads": 2,
        "qk_norm": False,
        "cpu_offload": False,
        "graph_attention_backend": "pyg",
        "layer_kernels": kernels,
    }

    def mapper(name: str, **extra) -> dict:
        patch = {"num_channels": channels, "num_slots": num_slots, "layer_kernels": kernels}
        if upstream_mappers:
            name = {"Gather": "GraphTransformerForwardMapper", "Scatter": "GraphTransformerBackwardMapper"}[name]
            target, settings = f"anemoi.models.layers.mapper.{name}", {**block, "shard_strategy": "edges"}
        else:
            target, settings = f"anemoi.models.layers.patch_mapper.Patch{name}Mapper", patch
        return {
            "_target_": target,
            "trainable_size": 0,
            "sub_graph_edge_attributes": ["patch_geometry"],
            **settings,
            **extra,
        }

    processor_kernels = dict(kernels)
    if options:
        processor_kernels["LayerNorm"] = {
            "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
            "normalized_shape": channels,
            "condition_shape": 8,
            "zero_init": False,
            "autocast": False,
        }
    config = {
        "model": {"hidden_nodes_name": "hidden", "latent_skip": False},
        "processor": {
            "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
            "trainable_size": 2,
            "sub_graph_edge_attributes": ["edge_dirs"],
            "num_layers": 2,
            **block,
            "layer_kernels": processor_kernels,
        },
        "latent_aggregator": {"_target_": "anemoi.models.layers.aggregator.SumAggregator"},
        "encoders": {
            "0": {
                "source_datasets": ["data"],
                "dataset_fusing_strategy": "none",
                "mapper": mapper("Gather", **({"exclude_channels": [0]} if options else {})),
            }
        },
        "decoders": {
            "0": {
                "target_datasets": ["data"],
                "target_node_features": ["encoded_data", "target_forcings"],
                "mapper": mapper("Scatter", **({"readout_scale": [0.5, 2.0, 1.0, 0.1, 3.0]} if options else {})),
            }
        },
        "residual": {"datasets": {"data": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1}}},
        # The patch gather does not read the hidden node features.
        "node_trainable_parameters": {"data": 2, "templates": 0, "extra": 0, "hidden": 2 if upstream_mappers else 0},
        "bounding": {"datasets": {"data": []}},
    }
    if options:
        config["encoders"]["templates"] = {
            "source_datasets": ["templates"],
            "dataset_fusing_strategy": "none",
            "mapper": mapper("Gather"),
        }
        config["patch_forcing_conditioning"] = {
            "dataset": "data",
            "variables": ["f", "s"],
            "width": 8,
            "invariant_variables": ["s"],
        }
        bounding = {"normalizer": ["mean-std"], "match_normalizer": True, "min_val": [0.0]}
        config["bounding"]["datasets"]["data"] = [
            {
                "_target_": "anemoi.models.layers.bounding.NormalizedReluBounding",
                "variables": ["q"],
                **bounding,
            },
            {
                "_target_": "anemoi.models.layers.bounding.NormalizedHardtanhBounding",
                "variables": ["c"],
                "max_val": [1.0],
                **bounding,
            },
        ]
    if concat_channels:
        del config["encoders"]["templates"]
        config["encoders"]["0"].update(source_datasets=["data", "extra"], dataset_fusing_strategy="concat_channels")
        config["patch_forcing_conditioning"]["dataset"] = "extra"
    return OmegaConf.create(config)


def _statistics(name: str) -> dict[str, np.ndarray]:
    ones = np.ones(len(VARIABLES[name]))
    return {"mean": 0.5 * ones, "stdev": ones, "minimum": -ones, "maximum": ones}


def build_patch_model(
    num_slots: int,
    hops: int,
    options: bool,
    upstream_mappers: bool = False,
    concat_channels: bool = False,
    dtype: torch.dtype = torch.float64,
    mapper_settings: dict | None = None,
) -> torch.nn.Module:
    """A deterministic encoder-processor-decoder model with random weights that do not depend on ``dtype``."""
    datasets = ["data", "extra"] if concat_channels else ["data", "templates"] if options else ["data"]
    graph = build_patch_graph(num_slots, hops)
    config = _model_config(num_slots, options, upstream_mappers, concat_channels)
    for component in (*config.encoders.values(), *config.decoders.values()):
        component.mapper.update(mapper_settings or {})
    torch.manual_seed(1)
    model = AnemoiModelEncProcDec(
        model_config=config,
        static_graph_data=graph,
        dynamic_graph_config=DotDict({"nodes": {}, "edges": {}}),
        data_indices={
            name: IndexCollection(
                DictConfig({"forcing": FORCINGS[name], "diagnostic": ["d"] if name == "data" else [], "target": []}),
                {variable: index for index, variable in enumerate(VARIABLES[name])},
            )
            for name in datasets
        },
        statistics={name: _statistics(name) for name in datasets},
        n_step_input={name: 1 for name in datasets},
        n_step_output={name: 1 for name in datasets},
    )
    model.test_coordinates = {name: graph[name].x for name in datasets}
    with torch.no_grad():
        for parameter in model.parameters():  # the trainable node and edge attributes start at zero
            if not parameter.any():
                parameter.normal_(std=0.1)
    return model.to(dtype)


def synthetic_batch(model: torch.nn.Module, batch_size: int, dtype: torch.dtype, seed: int = 2) -> dict[str, Batch]:
    """Inputs, target forcings and targets on the whole grid; some targets of one channel are missing."""
    generator = torch.Generator().manual_seed(seed)

    def source(name: str, variables: list[str]) -> GriddedSource:
        coordinates = model.test_coordinates[name]
        columns = [VARIABLES[name].index(variable) for variable in variables]
        shape = (batch_size, 1, 1, len(coordinates), len(variables))
        return GriddedSource(
            name=name,
            variables=variables,
            layout=LAYOUT,
            statistics={key: value[columns] for key, value in _statistics(name).items()},
            values=torch.randn(shape, generator=generator, dtype=torch.float64).to(dtype),
            coordinates=coordinates.float(),
        )

    target = source("data", ["a", "b", "q", "c", "d"])
    target.values[..., ::5, target.name_to_index[MASKED]] = torch.nan
    return {
        "x": Batch({name: source(name, [v for v in VARIABLES[name] if v != "d"]) for name in model.test_coordinates}),
        "target_forcing": Batch({name: source(name, ["f", "s"]) for name in model.test_coordinates if FORCINGS[name]}),
        "target": Batch({"data": target}),
    }
