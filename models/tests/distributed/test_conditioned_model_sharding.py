# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The forcing-conditioned patch model gives the same output and gradients whether or not it is split.

Run with ``pytest --distributed [--distributed-world-size N]``.
"""

from copy import deepcopy

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from anemoi.graphs.edges import MultiScaleEdges
from anemoi.graphs.edges.attributes import EdgeDirection
from anemoi.models.data import Batch, TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.models.conditioned_encoder_processor_decoder import AnemoiForcingConditionedModelEncProcDec
from anemoi.utils.config import DotDict
from tests.distributed._distributed_runner import _run_distributed_test
from tests.distributed.test_model_sharding_gradients import (
    DTYPE,
    _flat_output,
    _forward,
    _local_rows,
    _loss,
    _shard_batch,
)
from tests.layers.mapper.test_patch_mapper import RESOLUTION, build_patch_graph

CHANNELS = 16
VARIABLES = ["a", "b", "f", "s"]  # "f" and "s" are forcings, "s" does not vary in time


def _model_config(num_slots: int, mlp_every: int = 1) -> DictConfig:
    kernels = {"Linear": {"_target_": "torch.nn.Linear"}, "Activation": {"_target_": "torch.nn.GELU"}}
    layer_norm = {
        "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
        "normalized_shape": CHANNELS,
        "condition_shape": 8,
        "zero_init": False,
        "autocast": False,
    }

    def mapper(name: str, attributes: list[str]) -> dict:
        return {
            "_target_": f"anemoi.models.layers.mapper.{name}",
            "num_channels": CHANNELS,
            "num_slots": num_slots,
            "sub_graph_edge_attributes": attributes,
            "layer_kernels": kernels,
        }

    return OmegaConf.create(
        {
            "model": {"hidden_nodes_name": "hidden", "latent_skip": False},
            "forcing_conditioning": {
                "dataset": "data",
                "input_variables": ["f", "s"],
                "target_variables": ["f"],
                "num_channels": 8,
            },
            "encoders": {
                "0": {
                    "source_datasets": ["data"],
                    "dataset_fusing_strategy": "none",
                    "mapper": mapper("PatchGatherMapper", ["patch_slot", "edge_dirs"]),
                }
            },
            "latent_aggregator": {"_target_": "anemoi.models.layers.aggregator.SumAggregator"},
            "processor": {
                "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
                "num_layers": 2,
                "num_chunks": 2,
                "num_channels": CHANNELS,
                "num_heads": 2,
                "mlp_every": mlp_every,
                "mlp_hidden_ratio": 2,
                "qk_norm": False,
                "cpu_offload": False,
                "graph_attention_backend": "pyg",
                "sub_graph_edge_attributes": ["edge_dirs"],
                "layer_kernels": {**kernels, "LayerNorm": layer_norm},
            },
            "decoders": {
                "0": {
                    "target_datasets": ["data"],
                    "target_node_features": ["encoded_data"],
                    "mapper": mapper("PatchScatterMapper", ["patch_slot"]) | {"readout_scale": [0.5, 2.0]},
                }
            },
            "residual": {"datasets": {"data": {"_target_": "anemoi.models.layers.residual.SkipConnection"}}},
            "node_trainable_parameters": {"data": 0, "hidden": 0},
            "bounding": {"datasets": {"data": []}},
        }
    )


def _build_model(num_slots: int, mlp_every: int = 1) -> tuple[torch.nn.Module, dict[str, Batch]]:
    """The model with random weights, and a batch of one sample."""
    graph = build_patch_graph(num_slots)
    MultiScaleEdges("hidden", "hidden", x_hops=1, scale_resolutions=RESOLUTION).update_graph(graph)
    edges, nodes = graph["hidden", "to", "hidden"], graph["hidden"]
    edges.edge_dirs = EdgeDirection(legacy=False)((nodes, nodes), edges.edge_index)
    statistics = {"mean": np.zeros(4), "stdev": np.ones(4), "minimum": -np.ones(4), "maximum": np.ones(4)}
    torch.manual_seed(0)
    model = AnemoiForcingConditionedModelEncProcDec(
        model_config=_model_config(num_slots, mlp_every),
        static_graph_data=graph.to("cpu"),
        dynamic_graph_config=DotDict({"nodes": {}, "edges": {}}),
        data_indices={
            "data": IndexCollection(
                DictConfig({"forcing": ["f", "s"], "diagnostic": [], "target": []}),
                {name: index for index, name in enumerate(VARIABLES)},
            )
        },
        statistics={"data": statistics},
        n_step_input={"data": 1},
        n_step_output={"data": 1},
    )

    def batch(variables: list[str]) -> Batch:
        source = GriddedSource(
            name="data",
            variables=variables,
            layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
            statistics={key: value[: len(variables)] for key, value in statistics.items()},
            values=torch.randn(1, 1, 1, graph["data"].num_nodes, len(variables), dtype=DTYPE),
            coordinates=graph["data"].x.cpu(),
        )
        return Batch({"data": source})

    batches = {"x": batch(VARIABLES), "target_forcing": batch(["f", "s"]), "noisy_target": batch(["a", "b"])}
    return model.to(DTYPE), batches


def _split_model_matches_whole_model(rank, world_size, device, group, num_slots, mlp_every=1):
    del device  # CPU only, for float64
    reference, batches = _build_model(num_slots, mlp_every)
    model = deepcopy(reference)
    output_ref = _forward(reference, batches, False, group=None)
    weights = {"data": torch.randn(_flat_output(output_ref["data"]).shape, dtype=DTYPE)}
    _loss(output_ref, weights, rows=None).backward()

    batches = {key: _shard_batch(batch, rank, world_size, group) for key, batch in batches.items()}
    rows = {"data": _local_rows(output_ref["data"], rank, world_size)}
    output = _forward(model, batches, False, group=group)
    _loss(output, weights, rows).backward()

    expected = _flat_output(output_ref["data"])[rows["data"]]
    torch.testing.assert_close(_flat_output(output["data"]), expected, rtol=1e-10, atol=1e-10)
    for (name, parameter), expected in zip(model.named_parameters(), reference.parameters(), strict=True):
        torch.distributed.all_reduce(parameter.grad, group=group)
        torch.testing.assert_close(
            parameter.grad, expected.grad, rtol=1e-10, atol=1e-10, msg=lambda message, name=name: f"{name}: {message}"
        )


@pytest.mark.distributed
@pytest.mark.parametrize("mlp_every", [1, 2])
@pytest.mark.parametrize("num_slots", [1, 7, 19])
def test_split_model_matches_whole_model(
    num_slots: int, mlp_every: int, distributed_backend: str, distributed_world_size: int
) -> None:
    if distributed_backend == "nccl":
        pytest.skip("Runs in float64 on the CPU.")
    _run_distributed_test(
        _split_model_matches_whole_model,
        backend=distributed_backend,
        world_size=distributed_world_size,
        num_slots=num_slots,
        mlp_every=mlp_every,
    )
