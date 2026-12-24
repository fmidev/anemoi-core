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
from pydantic import ValidationError
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import OffloadWrapper

from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.layers.mapper import PatchGatherMapper, PatchScatterMapper
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.models import AnemoiModelEncProcDec
from anemoi.models.models.ens_encoder_processor_decoder import AnemoiEnsModelEncProcDec
from anemoi.models.models.hierarchical import AnemoiModelEncProcDecHierarchical
from anemoi.models.models.transport_encoder_processor_decoder import AnemoiTransportModelEncProcDec
from anemoi.models.schemas.decoder import PatchScatterMapperSchema
from anemoi.models.schemas.encoder import PatchGatherMapperSchema
from anemoi.models.schemas.models import PatchForcingConditioningSchema
from tests.distributed import patch_model

NUM_SLOTS = 7
MAPPERS = {
    PatchGatherMapper: (("data", "hidden"), dict(in_channels_src=3, exclude_channels=[1])),
    PatchScatterMapper: (("hidden", "data"), dict(in_channels_src=8, out_channels_dst=3, readout_scale=[1, 2, 0.5])),
}


class OtherLinear(nn.Linear):
    """A layer kernel that is not the default one."""


@pytest.fixture(params=MAPPERS, ids=lambda cls: cls.__name__)
def mapper_cls(request) -> type:
    return request.param


@pytest.fixture(scope="module")
def graph():
    return patch_model.build_patch_graph(NUM_SLOTS, hops=1)


def _build(cls: type, kernels: dict | None = None, **settings) -> nn.Module:
    torch.manual_seed(0)
    kernels = load_layer_kernels(kernels, instance=False)
    kwargs = dict(in_channels_dst=2, num_channels=8, num_slots=NUM_SLOTS, edge_dim=5, layer_kernels=kernels)
    return cls(**{**kwargs, **MAPPERS[cls][1], **settings}).double()


def _run(mapper: nn.Module, graph) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Output and gradients on the small patch graph."""
    source, target = MAPPERS[type(mapper)][0]
    edges = graph[source, "to", target]
    order = torch.argsort(edges.edge_index[1], stable=True)
    num_src, num_dst = graph[source].num_nodes, graph[target].num_nodes
    x_src = torch.randn(num_src, mapper.in_channels_src, dtype=torch.float64, generator=torch.manual_seed(1))
    out = mapper(
        (x_src.requires_grad_(), x_src.new_zeros(num_dst, 2)),
        batch_size=1,
        shard_info=BipartiteGraphShardInfo(),
        edge_attr=edges.patch_geometry[order].double(),
        edge_index=edges.edge_index[:, order],
    )
    out = out[1] if isinstance(out, tuple) else out
    assert out.shape[0] == num_dst
    out.square().sum().backward()
    return out.detach(), [x_src.grad, *(parameter.grad for parameter in mapper.parameters())]


def _count_chunks(mapper: nn.Module, monkeypatch) -> list[int]:
    """Record the number of destination nodes of every chunk the mapper computes."""
    sizes, map_patches = [], mapper.map_patches

    def counted(x_src, edge_attr, edge_index, num_dst):
        sizes.append(num_dst)
        return map_patches(x_src, edge_attr, edge_index, num_dst)

    monkeypatch.setattr(mapper, "map_patches", counted)
    return sizes


@pytest.mark.parametrize("num_chunks", [1, 5, 800])  # 800 is more than there are nodes
@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_chunks_and_checkpointing(mapper_cls, graph, monkeypatch, num_chunks, gradient_checkpointing):
    """The mapper computes the requested chunks, again in the backward pass with checkpointing, to the same result."""
    expected, expected_gradients = _run(_build(mapper_cls, gradient_checkpointing=False), graph)
    mapper = _build(mapper_cls, num_chunks=num_chunks, gradient_checkpointing=gradient_checkpointing)
    sizes = _count_chunks(mapper, monkeypatch)
    out, gradients = _run(mapper, graph)

    assert len(sizes) == num_chunks * (2 if gradient_checkpointing else 1)
    assert sum(sizes[:num_chunks]) == len(out)
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-10)
    for gradient, expected_gradient in zip(gradients, expected_gradients, strict=True):
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-10, atol=1e-10)


def test_inference_chunks(mapper_cls, graph, monkeypatch):
    """ANEMOI_INFERENCE_NUM_CHUNKS_MAPPER applies to the patch mappers."""
    monkeypatch.setattr("anemoi.models.layers.mapper.NUM_CHUNKS_INFERENCE_MAPPER", 3)
    mapper = _build(mapper_cls, gradient_checkpointing=False)
    sizes = _count_chunks(mapper, monkeypatch)
    _run(mapper, graph)
    assert len(sizes) == 3


def test_layer_kernels(mapper_cls):
    mapper = _build(mapper_cls, kernels={"Linear": {"_target_": f"{__name__}.OtherLinear"}})
    linear = [module for module in mapper.modules() if isinstance(module, nn.Linear)]
    assert [type(module) for module in linear] == [OtherLinear]


def test_cpu_offload(mapper_cls):
    """The linear layer is wrapped as in the other layers, and the names in the state dict stay the same."""
    mapper = _build(mapper_cls, cpu_offload=True)
    assert sum(isinstance(module, OffloadWrapper) for module in mapper.modules()) == 1
    assert mapper.state_dict().keys() == _build(mapper_cls).state_dict().keys()


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="The wrapper needs pinned memory.")
def test_cpu_offload_does_not_change_the_result(mapper_cls, graph):
    expected, expected_gradients = _run(_build(mapper_cls), graph)
    out, gradients = _run(_build(mapper_cls, cpu_offload=True), graph)
    assert torch.equal(out, expected)
    assert all(torch.equal(*pair) for pair in zip(gradients, expected_gradients, strict=True))


@pytest.mark.parametrize("schema", [PatchGatherMapperSchema, PatchScatterMapperSchema])
def test_schema_takes_the_settings(schema):
    target = f"anemoi.models.layers.mapper.{schema.__name__.removesuffix('Schema')}"
    settings = dict(cpu_offload=False, gradient_checkpointing=False, num_chunks=4, num_channels=8, num_slots=7)
    config = schema(_target_=target, **settings)
    assert (config.num_chunks, config.gradient_checkpointing) == (4, False)


@pytest.mark.parametrize(
    ("model_cls", "name"),
    [
        (AnemoiEnsModelEncProcDec, "ensemble"),
        (AnemoiTransportModelEncProcDec, "transport"),
        (AnemoiModelEncProcDecHierarchical, "hierarchical"),
    ],
)
def test_forcing_conditioning_is_refused(monkeypatch, model_cls, name):
    """Only the deterministic model conditions its processor on the forcings."""
    monkeypatch.setattr(patch_model, "AnemoiModelEncProcDec", model_cls)
    monkeypatch.setattr(model_cls, "_assert_hidden_nodes_name", lambda self: None)
    model_config = patch_model._model_config

    def ensemble_config(*args):
        config = model_config(*args)
        config.condition_on_residual = False
        config.noise_injector = {"_target_": "anemoi.models.layers.ensemble.NoOpNoiseInjector"}
        return config

    monkeypatch.setattr(patch_model, "_model_config", ensemble_config)
    with pytest.raises(ValueError, match=f"conditioning is not supported for {name} models"):
        patch_model.build_patch_model(NUM_SLOTS, 1, options=True)


def test_forcing_conditioning_refuses_repeated_variables(monkeypatch):
    model_config = patch_model._model_config

    def repeated(*args):
        config = model_config(*args)
        config.patch_forcing_conditioning.variables = ["f", "f", "s"]
        return config

    monkeypatch.setattr(patch_model, "_model_config", repeated)
    with pytest.raises(ValueError, match="distinct"):
        patch_model.build_patch_model(NUM_SLOTS, 1, options=True)


@pytest.mark.parametrize("settings", [{"variables": []}, {"variables": ["f"], "invariant": ["f"]}])
def test_forcing_conditioning_schema_refuses(settings):
    with pytest.raises(ValidationError):
        PatchForcingConditioningSchema(dataset="data", **settings)


@pytest.mark.parametrize("invariant", [None, ["f", "s"]])
def test_forcing_conditioning_reads_only_the_times_it_needs(monkeypatch, invariant):
    """Without input variables the input may have two steps; if all are invariant no target forcings are needed."""
    model_config = patch_model._model_config

    def config_with_invariants(*args):
        config = model_config(*args)
        config.patch_forcing_conditioning.invariant_variables = invariant
        return config

    monkeypatch.setattr(patch_model, "_model_config", config_with_invariants)
    model = patch_model.build_patch_model(NUM_SLOTS, 1, options=True)
    batches = patch_model.synthetic_batch(model, 1, torch.float64)
    x, target_forcings = dict(batches["x"].items()), dict(batches["target_forcing"].items())
    latent = torch.zeros(162, 16, dtype=torch.float64)  # one row per token

    def condition(x, target_forcings):
        return model._patch_forcing_condition(x, target_forcings, latent, batch_size=1, shard_sizes_hidden=None)

    expected = condition(x, target_forcings)
    if invariant is None:
        x["data"] = x["data"].clone(values=x["data"].values.repeat(1, 2, 1, 1, 1))
    else:
        target_forcings = {}
    assert torch.equal(condition(x, target_forcings), expected)


def test_forcing_conditioning_is_built():
    assert AnemoiModelEncProcDec is patch_model.AnemoiModelEncProcDec
    assert hasattr(patch_model.build_patch_model(NUM_SLOTS, 1, options=True), "forcing_patch_projection")
