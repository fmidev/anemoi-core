# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Patch-token mappers and models give the same results whether or not they are sharded.

Each rank runs the mapper or model once alone on the whole grid and once sharded across the process
group, and compares outputs, loss, gradients and the parameters after three optimiser steps. The
sharded gradients are combined as training combines them (see ``test_model_sharding_gradients.py``).
One case runs Anemoi's graph transformer mappers on the same edges with the same tolerances.

Run with ``pytest --distributed [--distributed-world-size N]``.
"""

from copy import deepcopy
from itertools import product
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from anemoi.models.data import Batch
from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
from anemoi.models.distributed.graph import halo_exchange, reduce_tensor, shard_tensor
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.layers import mapper as mapper_module
from anemoi.models.layers.graph_provider import StaticGraphProvider
from anemoi.models.layers.mapper import PatchGatherMapper, PatchScatterMapper
from anemoi.models.layers.utils import load_layer_kernels
from tests.distributed._distributed_runner import _run_distributed_test
from tests.distributed.patch_model import CASES, build_patch_graph, build_patch_model, synthetic_batch

TOLERANCE = {torch.float64: 1e-10, torch.float32: 1e-5}
NUM_STEPS = 3
SETTINGS = {
    "no checkpointing": dict(gradient_checkpointing=False),
    "5 chunks": dict(num_chunks=5),
    "5 chunks, no checkpointing": dict(num_chunks=5, gradient_checkpointing=False),
}


def _assert_close(actual, expected, dtype, name, scale=None):
    """Compare relative to the largest entry of ``expected``, or to ``scale`` if that is larger."""
    largest = max(expected.abs().max().item(), scale or 0.0)
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=TOLERANCE[dtype] * largest, msg=lambda message: f"{name}: {message}"
    )


def _local(sizes: list[int], rank: int) -> slice:
    return slice(sum(sizes[:rank]), sum(sizes[: rank + 1]))


# --- mappers -------------------------------------------------------------------------------------


def _build_mappers(num_slots: int, num_channels: int, dtype: torch.dtype, device: torch.device, identity: bool = False):
    """Gather and scatter mappers with their graph providers; ``identity`` copies the slot values unchanged."""
    graph = build_patch_graph(num_slots, hops=1)
    num_data, num_tokens = graph["data"].num_nodes, graph["hidden"].num_nodes
    providers = [
        StaticGraphProvider(graph[src, "to", dst], ["patch_geometry"], graph[src].num_nodes, graph[dst].num_nodes, 0)
        for src, dst in (("data", "hidden"), ("hidden", "data"))
    ]
    width = num_slots * num_channels
    torch.manual_seed(3)
    common = dict(num_slots=num_slots, num_channels=width, edge_dim=5, layer_kernels=load_layer_kernels(instance=False))
    gather = PatchGatherMapper(in_channels_src=num_channels, in_channels_dst=1, **common)
    scatter = PatchScatterMapper(in_channels_src=width, in_channels_dst=1, out_channels_dst=num_channels, **common)
    if identity:
        with torch.no_grad():
            gather.projection.weight.copy_(torch.eye(width, gather.projection.in_features))
            gather.projection.bias.zero_()
            scatter.readout.weight.copy_(torch.eye(width))
    mappers = torch.nn.ModuleList([gather, scatter]).to(device, dtype)
    return mappers, [p.to(device, dtype) for p in providers], num_data, num_tokens


def _gather(mapper, provider, x_data, sizes, num_nodes, batch_size, group):
    """Token latents of this rank; ``sizes`` are the shard sizes of ``x_data``, or None if it is replicated."""
    x_token = x_data.new_zeros(batch_size * num_nodes[1], 1)
    token_sizes = None
    if group is not None:
        token_sizes = get_balanced_partition_sizes(len(x_token), group.size())
        x_token = shard_tensor(x_token, 0, token_sizes, group)
    edge_attr, edge_index, edge_sizes = provider.get_edges(batch_size, model_comm_group=group)
    x_src, latent = mapper(
        (x_data, x_token),
        batch_size,
        BipartiteGraphShardInfo(sizes, token_sizes, edge_sizes),
        edge_attr,
        edge_index,
        model_comm_group=group,
        keep_x_dst_sharded=True,
    )
    assert x_src is x_data
    return latent


def _scatter(mapper, provider, latent, sizes, num_nodes, batch_size, group):
    """Values at the points of this rank, or at all points if ``sizes`` is None."""
    num_data, num_tokens = (batch_size * n for n in num_nodes)
    token_sizes = None if group is None else get_balanced_partition_sizes(num_tokens, group.size())
    num_rows = num_data if sizes is None else sizes[group.rank()]
    edge_attr, edge_index, edge_sizes = provider.get_edges(batch_size, model_comm_group=group)
    return mapper(
        (latent, latent.new_zeros(num_rows, 1)),
        batch_size,
        BipartiteGraphShardInfo(token_sizes, sizes, edge_sizes),
        edge_attr,
        edge_index,
        model_comm_group=group,
        keep_x_dst_sharded=sizes is not None,
    )


def _run_mappers(mappers, providers, x_data, sizes, num_nodes, batch_size, group):
    """Gather to the tokens and scatter back."""
    latent = _gather(mappers[0], providers[0], x_data, sizes, num_nodes, batch_size, group)
    return latent, _scatter(mappers[1], providers[1], latent, sizes, num_nodes, batch_size, group)


def _check_mappers(*, rank, world_size, device, group, num_slots, batch_size):
    for dtype, sharded in product(TOLERANCE, (True, False)):
        _compare_mappers(rank, world_size, device, group, num_slots, batch_size, dtype, sharded)


def _compare_mappers(rank, world_size, device, group, num_slots, batch_size, dtype, sharded):
    mappers, providers, *num_nodes = _build_mappers(num_slots, 3, dtype, device)
    reference = deepcopy(mappers)
    generator = torch.Generator().manual_seed(4)
    x_full = torch.randn(batch_size * num_nodes[0], 3, generator=generator, dtype=torch.float64).to(device, dtype)
    weights = torch.randn(x_full.shape, generator=generator, dtype=torch.float64).to(device, dtype)

    x_ref = x_full.clone().requires_grad_()
    latent_ref, out_ref = _run_mappers(reference, providers, x_ref, None, num_nodes, batch_size, None)
    (out_ref * weights).sum().backward()

    sizes = get_balanced_partition_sizes(len(x_full), world_size)
    own = _local(sizes, rank) if sharded else slice(None)
    x = x_full[own].clone().requires_grad_()
    latent, out = _run_mappers(mappers, providers, x, sizes if sharded else None, num_nodes, batch_size, group)
    (out * weights[own]).sum().backward()

    token_sizes = get_balanced_partition_sizes(batch_size * num_nodes[1], world_size)
    _assert_close(latent, latent_ref[_local(token_sizes, rank)].detach(), dtype, "tokens")
    _assert_close(out, out_ref[own].detach(), dtype, "output")
    _assert_close(x.grad, x_ref.grad[own], dtype, "input gradient")
    for (name, parameter), expected in zip(mappers.named_parameters(), reference.parameters(), strict=True):
        gradient = parameter.grad.clone()
        dist.all_reduce(gradient, group=group)
        _assert_close(gradient, expected.grad, dtype, name)


@pytest.mark.distributed
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("num_slots", [7, 19])
def test_sharded_mappers_match_whole_grid(distributed_backend, distributed_world_size, num_slots, batch_size):
    _run_distributed_test(
        _check_mappers,
        backend=distributed_backend,
        world_size=distributed_world_size,
        num_slots=num_slots,
        batch_size=batch_size,
    )


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("num_slots", [7, 19])
def test_scatter_inverts_gather_unsharded(num_slots, batch_size):
    mappers, providers, *num_nodes = _build_mappers(num_slots, 2, torch.float64, "cpu", identity=True)
    x = torch.arange(2.0 * batch_size * num_nodes[0], dtype=torch.float64).reshape(-1, 2) + 1
    _, out = _run_mappers(mappers, providers, x, None, num_nodes, batch_size, None)
    assert torch.equal(out, x)


def _check_round_trip(*, rank, world_size, device, group, num_slots, batch_size):
    mappers, providers, *num_nodes = _build_mappers(num_slots, 2, torch.float64, device, identity=True)
    x = torch.arange(2.0 * batch_size * num_nodes[0], dtype=torch.float64, device=device).reshape(-1, 2) + 1
    sizes = get_balanced_partition_sizes(len(x), world_size)
    x_local = x[_local(sizes, rank)]
    _, out = _run_mappers(mappers, providers, x_local, sizes, num_nodes, batch_size, group)
    assert torch.equal(out, x_local)
    _, out = _run_mappers(mappers, providers, x, None, num_nodes, batch_size, group)
    assert torch.equal(out, x)


@pytest.mark.distributed
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("num_slots", [7, 19])
def test_scatter_inverts_gather(distributed_backend, distributed_world_size, num_slots, batch_size):
    _run_distributed_test(
        _check_round_trip,
        backend=distributed_backend,
        world_size=distributed_world_size,
        num_slots=num_slots,
        batch_size=batch_size,
    )


# --- controls: broken exchanges that the comparisons above must detect -----------------------------


def _exchange_without_one_owner(x, halo_info, group):
    """Halo exchange that loses the rows of the first rank this rank receives from."""
    out = halo_exchange(x, halo_info, group).clone()
    owner = next((rank for rank, count in enumerate(halo_info.recv_counts) if count), None)
    if owner is not None:
        out[halo_info.num_local_src_nodes + sum(halo_info.recv_counts[:owner]) :][: halo_info.recv_counts[owner]] = 0
    return out


def _scatter_own_tokens(mapper, provider, latent, sizes, num_nodes, group, add_over_ranks):
    """Average over the tokens of this rank only, without or with a sum of these averages over the ranks."""
    own_tokens = _local(get_balanced_partition_sizes(num_nodes[1], group.size()), group.rank())
    edge_attr, edge_index, _ = provider.get_edges(1)
    own = (edge_index[0] >= own_tokens.start) & (edge_index[0] < own_tokens.stop)
    edges = edge_index[:, own] - edge_index.new_tensor([[own_tokens.start], [0]])
    out = mapper.map_patches(latent, edge_attr[own], edges, num_nodes[0])
    if add_over_ranks:
        dist.all_reduce(out, group=group)
    return out[_local(sizes, group.rank())]


def _check_controls(*, rank, world_size, device, group, num_slots):
    mappers, providers, *num_nodes = _build_mappers(num_slots, 3, torch.float64, device)
    generator = torch.Generator().manual_seed(5)
    x, latent = (
        torch.randn(rows, width, generator=generator, dtype=torch.float64).to(device)
        for rows, width in ((num_nodes[0], 3), (num_nodes[1], mappers[1].in_channels_src))
    )
    sizes, token_sizes = (get_balanced_partition_sizes(n, world_size) for n in num_nodes)
    own, own_tokens = _local(sizes, rank), _local(token_sizes, rank)
    expected = {
        "gather": _gather(mappers[0], providers[0], x, None, num_nodes, 1, None)[own_tokens],
        "scatter": _scatter(mappers[1], providers[1], latent, None, num_nodes, 1, None)[own],
    }

    def error(name, actual):
        """Largest error over all ranks, relative to the largest expected value."""
        relative = (actual - expected[name]).abs().max() / expected[name].abs().max()
        dist.all_reduce(relative, op=dist.ReduceOp.MAX, group=group)
        return relative.item()

    def gather():
        return _gather(mappers[0], providers[0], x[own], sizes, num_nodes, 1, group)

    def scatter():
        return _scatter(mappers[1], providers[1], latent[own_tokens], sizes, num_nodes, 1, group)

    with torch.no_grad():
        assert error("gather", gather()) < TOLERANCE[torch.float64]
        assert error("scatter", scatter()) < TOLERANCE[torch.float64]
        with mock.patch.object(mapper_module, "halo_exchange", _exchange_without_one_owner):
            assert error("gather", gather()) > 0.01, "a halo without one owner was not detected in the gather"
            assert error("scatter", scatter()) > 0.01, "a halo without one owner was not detected in the scatter"
        args = (mappers[1], providers[1], latent[own_tokens], sizes, num_nodes, group)
        no_exchange = _scatter_own_tokens(*args, add_over_ranks=False)
        assert error("scatter", no_exchange) > 0.01, "a scatter without the exchange was not detected"
        average_first = _scatter_own_tokens(*args, add_over_ranks=True)
        assert error("scatter", average_first) > 0.01, "averaging before the exchange was not detected"


@pytest.mark.distributed
@pytest.mark.parametrize("num_slots", [7, 19])
def test_comparison_detects_broken_exchange(distributed_backend, distributed_world_size, num_slots):
    _run_distributed_test(
        _check_controls, backend=distributed_backend, world_size=distributed_world_size, num_slots=num_slots
    )


# --- whole models --------------------------------------------------------------------------------


def _forward(model, batches, group):
    return model(
        batches["x"],
        batches["target_forcing"],
        {name: source.template() for name, source in batches["target"].items()},
        model_comm_group=group,
    )["data"].values


def _loss(output, target, group, first_row=0):
    """Weighted squared error without the missing targets, summed over the grid and averaged over the batch."""
    missing = torch.isnan(target)
    error = (output.masked_fill(missing, 0) - target.masked_fill(missing, 0)).square()
    rows = torch.arange(first_row, first_row + output.shape[-2], dtype=output.dtype)
    loss = (error * (1 + torch.sin(rows)[:, None] / 2)).mean(-1).sum(-1).mean() / 1000
    return loss if group is None else reduce_tensor(loss, group)


def _train(model, batches, group, keep_batch_sharded=True, num_models=1):
    """Three optimiser steps; returns the first output, the losses and the gradients of the first step."""
    # AdamW divides by the size of the gradient, so in float32 it turns the round-off in the zero gradients
    # of the attention key biases into steps of the order of the learning rate.
    if next(model.parameters()).dtype == torch.float64:
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    else:
        optimiser = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
    loss_group, first_row = None, 0
    if group is not None and keep_batch_sharded:
        batches = {
            key: Batch({name: source.shard(group) for name, source in batch.items()}) for key, batch in batches.items()
        }
        sizes = batches["target"]["data"].shard_sizes
        loss_group, first_row = group, _local(sizes, group.rank()).start
    first_output, first_gradients, losses = None, None, []
    for _ in range(NUM_STEPS):
        optimiser.zero_grad()
        output = _forward(model, batches, group)
        loss = _loss(output, batches["target"]["data"].values, loss_group, first_row)
        loss.backward()
        if group is not None:
            for name, parameter in model.named_parameters():
                if "trainable" not in name:
                    parameter.grad *= group.size()
                dist.all_reduce(parameter.grad)  # DDP averages over all ranks of all models
                parameter.grad /= group.size() * num_models
        losses.append(loss.detach())
        if first_output is None:
            first_output = output.detach()
            first_gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
        optimiser.step()
    return first_output, torch.stack(losses), first_gradients


def _compare_gradients(actual, expected, dtype):
    # The key biases of the attention have zero gradients up to round-off, hence the absolute part.
    scale = 1e-2 * max(gradient.abs().max().item() for gradient in expected.values())
    for name, gradient in expected.items():
        _assert_close(actual[name], gradient, dtype, f"gradient of {name}", scale)


def _check_model(*, rank, world_size, device, group, case):
    for dtype, keep_batch_sharded in product(TOLERANCE, (True, False)):
        _compare_models(rank, world_size, group, case, dtype, keep_batch_sharded)


def _compare_models(rank, world_size, group, case, dtype, keep_batch_sharded):
    model = build_patch_model(**CASES[case], dtype=dtype)
    reference = deepcopy(model)
    batches = synthetic_batch(model, 1, dtype)
    output_ref, losses_ref, gradients_ref = _train(reference, batches, None)
    output, losses, gradients = _train(model, batches, group, keep_batch_sharded)

    if keep_batch_sharded:
        output_ref = output_ref[..., _local(get_balanced_partition_sizes(output_ref.shape[-2], world_size), rank), :]
    _assert_close(output, output_ref, dtype, "output")
    _assert_close(losses, losses_ref, dtype, "loss")
    _compare_gradients(gradients, gradients_ref, dtype)
    for (name, parameter), expected in zip(model.named_parameters(), reference.parameters(), strict=True):
        _assert_close(parameter.detach(), expected.detach(), dtype, f"{name} after {NUM_STEPS} steps")


@pytest.mark.distributed
@pytest.mark.parametrize("case", list(CASES))
def test_sharded_model_matches_whole_model(distributed_backend, distributed_world_size, case):
    if distributed_backend != "gloo":
        pytest.skip("The comparison runs on CPU only.")
    _run_distributed_test(
        _check_model,
        backend=distributed_backend,
        world_size=distributed_world_size,
        case=case,
    )


def _check_settings(*, rank, world_size, device, group, case):
    """Chunks and activation checkpointing change neither the output nor the gradients."""
    dtype = torch.float64
    results = []
    for settings in (None, *SETTINGS.values()):
        model = build_patch_model(**CASES[case], dtype=dtype, mapper_settings=settings)
        mappers = [*model.encoder.values(), *model.decoder.values()]
        counters = [mock.Mock(side_effect=mapper.map_patches) for mapper in mappers]
        for mapper, counter in zip(mappers, counters):
            mapper.map_patches = counter
        results.append(_train(model, synthetic_batch(model, 1, dtype), group))
        settings = settings or {}
        passes = 2 if settings.get("gradient_checkpointing", True) else 1  # the backward pass computes them again
        expected_calls = NUM_STEPS * settings.get("num_chunks", 1) * passes
        assert [counter.call_count for counter in counters] == [expected_calls] * len(mappers)
    output_ref, losses_ref, gradients_ref = results[0]
    for name, (output, losses, gradients) in zip(SETTINGS, results[1:], strict=True):
        _assert_close(output, output_ref, dtype, f"output with {name}")
        _assert_close(losses, losses_ref, dtype, f"loss with {name}")
        _compare_gradients(gradients, gradients_ref, dtype)


SETTINGS_CASES = ["7 slots, 2 hops, all options", "19 slots, 1 hop, all options"]


@pytest.mark.parametrize("case", SETTINGS_CASES)
def test_mapper_settings_do_not_change_the_whole_model(case):
    _check_settings(rank=0, world_size=1, device="cpu", group=None, case=case)


@pytest.mark.distributed
@pytest.mark.parametrize("case", SETTINGS_CASES)
def test_mapper_settings_do_not_change_the_sharded_model(distributed_backend, distributed_world_size, case):
    if distributed_backend != "gloo":
        pytest.skip("The comparison runs on CPU only.")
    _run_distributed_test(_check_settings, backend=distributed_backend, world_size=distributed_world_size, case=case)


def _check_data_parallel(*, rank, world_size, device, group, case):
    """Two models of two ranks, one sample each, against one model on the batch of both samples."""
    dtype = torch.float64
    groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    model = build_patch_model(**CASES[case], dtype=dtype)
    reference = deepcopy(model)
    batches = synthetic_batch(model, 2, dtype)
    _, losses_ref, gradients_ref = _train(reference, batches, None)

    sample = rank // 2
    own = {
        key: Batch({name: s.clone(values=s.values[sample : sample + 1]) for name, s in batch.items()})
        for key, batch in batches.items()
    }
    _, losses, gradients = _train(model, own, groups[sample], num_models=2)
    dist.all_reduce(losses)
    _assert_close(losses / world_size, losses_ref, dtype, "loss")
    _compare_gradients(gradients, gradients_ref, dtype)
    for (name, parameter), expected in zip(model.named_parameters(), reference.parameters(), strict=True):
        _assert_close(parameter.detach(), expected.detach(), dtype, f"{name} after {NUM_STEPS} steps")


@pytest.mark.distributed
@pytest.mark.parametrize("case", list(CASES))
def test_two_sharded_models_match_a_batch_of_two(distributed_backend, case):
    if distributed_backend != "gloo":
        pytest.skip("The comparison runs on CPU only.")
    _run_distributed_test(_check_data_parallel, backend=distributed_backend, world_size=4, case=case)


def _check_group_sizes(*, rank, world_size, device, group, case):
    """A state dict written by a sharded model gives equal outputs for any number of ranks per model."""
    dtype = torch.float64
    model = build_patch_model(**CASES[case], dtype=dtype)
    batches = synthetic_batch(model, 1, dtype)
    _train(model, batches, group)
    state = [model.state_dict()]
    dist.broadcast_object_list(state)
    with torch.no_grad():
        expected = _forward(model, batches, group)
        alone = [dist.new_group([other]) for other in range(world_size)][rank]
        for other_group in (None, alone):
            other = build_patch_model(**CASES[case], dtype=dtype)
            other.load_state_dict(state[0])
            output = _forward(other, batches, other_group)
            _assert_close(output, expected, dtype, "output with one rank per model")
            if other_group is None:
                whole = output
        # A group of one rank takes the same path as no group.
        assert torch.equal(output, whole)


@pytest.mark.distributed
@pytest.mark.parametrize("case", list(CASES))
def test_state_dict_does_not_depend_on_group_size(distributed_backend, distributed_world_size, case):
    if distributed_backend != "gloo":
        pytest.skip("The comparison runs on CPU only.")
    _run_distributed_test(_check_group_sizes, backend=distributed_backend, world_size=distributed_world_size, case=case)
