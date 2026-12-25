# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from typing import Optional

import einops
import torch
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.data.batch import Batch
from anemoi.models.data.sources import BaseTemplate, Source
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.layers.mapper import PatchGatherMapper
from anemoi.models.models import AnemoiModelEncProcDec
from anemoi.utils.config import DotDict


class AnemoiForcingConditionedModelEncProcDec(AnemoiModelEncProcDec):
    """Encoder-processor-decoder model whose processor is conditioned on the forcings of each token's patch.

    The forcings at the input and the target time are gathered on the edges of a
    :class:`~anemoi.models.layers.mapper.PatchGatherMapper` encoder and projected to the condition of the
    processor's layer norms (:class:`~anemoi.models.layers.normalization.ConditionalLayerNorm`).
    """

    def _build_networks(self, model_config: DotDict, static_graph: HeteroData, dynamic_graph_config: DotDict) -> None:
        """Builds the model components."""
        super()._build_networks(model_config, static_graph, dynamic_graph_config)

        config = model_config.forcing_conditioning
        self.conditioning_dataset = config.dataset
        self.conditioning_input_variables = list(config.input_variables)
        self.conditioning_target_variables = list(config.target_variables)
        encoder = self.dataset2encoder[config.dataset]
        self.forcing_conditioner = PatchGatherMapper(
            in_channels_src=len(config.input_variables) + len(config.target_variables),
            in_channels_dst=self.input_dim_latent,
            num_channels=config.num_channels,
            num_slots=self.encoder[encoder].num_slots,
            edge_dim=1,  # the slot
            layer_kernels=model_config.encoders[encoder].mapper.layer_kernels,
        )

    def _condition(
        self, batch: Batch, target_forcings: Batch, model_comm_group: Optional[ProcessGroup] = None
    ) -> torch.Tensor:
        """Compute the condition of each token of this rank, shape (tokens, channels)."""

        def rows(source: Source, variables: list[str]) -> torch.Tensor:
            values = source.values[..., [source.name_to_index[name] for name in variables]]
            return einops.rearrange(values, "batch 1 ensemble grid vars -> (batch ensemble grid) vars")

        inputs = batch[self.conditioning_dataset]
        forcings = torch.cat(
            [
                rows(inputs, self.conditioning_input_variables),
                rows(target_forcings[self.conditioning_dataset], self.conditioning_target_variables),
            ],
            dim=-1,
        )
        batch_size = batch.batch_size * batch.ensemble_size
        _, x_hidden, shard_sizes_hidden = self._initial_hidden_latent(
            self._get_active_hidden_name(list(batch.keys())),
            batch_size=batch_size,
            device=batch.device,
            model_comm_group=model_comm_group,
        )
        edge_attr, edge_index, edge_shard_sizes = self.encoder_graph_provider[self.conditioning_dataset].get_edges(
            batch_size=batch_size, model_comm_group=model_comm_group
        )
        _, condition = self.forcing_conditioner(
            (forcings, x_hidden),
            batch_size=batch_size,
            shard_info=BipartiteGraphShardInfo(
                src_nodes=inputs.shard_sizes, dst_nodes=shard_sizes_hidden, edges=edge_shard_sizes
            ),
            edge_attr=edge_attr[:, :1],
            edge_index=edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=True,
        )
        return condition

    def forward(
        self,
        batch: Batch,
        target_forcings: Batch,
        target_template: dict[str, BaseTemplate],
        *,
        model_comm_group: Optional[ProcessGroup] = None,
        **kwargs,
    ) -> Batch:
        """Forward pass of the model, see :meth:`AnemoiModelEncProcDec.forward`."""
        condition = self._condition(batch, target_forcings, model_comm_group)
        return super().forward(
            batch,
            target_forcings,
            target_template,
            model_comm_group=model_comm_group,
            processor_kwargs={"cond": condition},
            **kwargs,
        )
