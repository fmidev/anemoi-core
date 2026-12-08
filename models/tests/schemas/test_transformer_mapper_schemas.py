# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
from pydantic import ValidationError

from anemoi.models.schemas.decoder import GraphTransformerDecoderSchema
from anemoi.models.schemas.decoder import TransformerDecoderSchema
from anemoi.models.schemas.encoder import GraphTransformerEncoderSchema
from anemoi.models.schemas.encoder import TransformerEncoderSchema

MAPPERS = {
    TransformerEncoderSchema: "anemoi.models.layers.mapper.TransformerForwardMapper",
    TransformerDecoderSchema: "anemoi.models.layers.mapper.TransformerBackwardMapper",
}


def _mapper_config(target: str, **extra) -> dict:
    return {
        "_target_": target,
        "num_channels": 32,
        "num_chunks": 1,
        "num_heads": 4,
        "mlp_hidden_ratio": 4,
        "qk_norm": False,
        "cpu_offload": False,
        "window_size": None,
        "dropout_p": 0.0,
        "attention_implementation": "scaled_dot_product_attention",
        **extra,
    }


@pytest.mark.parametrize("schema", list(MAPPERS))
def test_transformer_mapper_accepts_its_own_fields(schema) -> None:
    config = schema(**_mapper_config(MAPPERS[schema], qk_norm=True, rotary_embeddings={"max_frequency": 30.0}))
    assert config.qk_norm


@pytest.mark.parametrize("schema", list(MAPPERS))
def test_transformer_mapper_refuses_fields_it_does_not_know(schema) -> None:
    with pytest.raises(ValidationError, match="num_head"):
        schema(**_mapper_config(MAPPERS[schema], num_head=4))


@pytest.mark.parametrize(
    ("schema", "mapper_name"),
    [
        (GraphTransformerEncoderSchema, "GraphTransformerForwardMapper"),
        (GraphTransformerDecoderSchema, "GraphTransformerBackwardMapper"),
    ],
)
def test_graph_transformer_mapper_depth(schema, mapper_name) -> None:
    config = {
        "_target_": f"anemoi.models.layers.mapper.{mapper_name}",
        "num_channels": 32,
        "num_chunks": 1,
        "num_heads": 4,
        "mlp_hidden_ratio": 4,
        "qk_norm": False,
        "cpu_offload": False,
    }
    if schema is GraphTransformerDecoderSchema:
        config["initialise_data_extractor_zero"] = False

    assert schema(**config).num_layers == 1
    assert schema(**config, num_layers=3).model_dump(by_alias=True)["num_layers"] == 3
    for invalid_depth in (0, -1, 1.5, True):
        with pytest.raises(ValidationError, match="num_layers"):
            schema(**config, num_layers=invalid_depth)
