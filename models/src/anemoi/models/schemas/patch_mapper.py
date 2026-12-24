# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#


from typing import Literal

from pydantic import Field, NonNegativeInt, PositiveFloat

from .common_components import PointWiseMapperComponent


class PatchGatherMapperSchema(PointWiseMapperComponent):
    target_: Literal["anemoi.models.layers.patch_mapper.PatchGatherMapper"] = Field(..., alias="_target_")
    num_channels: NonNegativeInt
    num_slots: Literal[7, 19]
    exclude_channels: list[NonNegativeInt] = Field(default_factory=list)
    sub_graph_edge_attributes: list[str] = Field(default_factory=lambda: ["patch_geometry"])


class PatchScatterMapperSchema(PointWiseMapperComponent):
    target_: Literal["anemoi.models.layers.patch_mapper.PatchScatterMapper"] = Field(..., alias="_target_")
    num_channels: NonNegativeInt
    num_slots: Literal[7, 19]
    sub_graph_edge_attributes: list[str] = Field(default_factory=lambda: ["patch_geometry"])
    zero_init: bool = False
    readout_scale: list[PositiveFloat] | None = Field(
        default=None, description="Multipliers for decoder output channels before the residual"
    )
