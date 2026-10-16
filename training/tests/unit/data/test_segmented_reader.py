# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for the reader that keeps samples within stitched forecast segments."""

import datetime as dt
from unittest.mock import patch

import numpy as np
import pytest
from omegaconf import OmegaConf

from anemoi.training.data.readers import SegmentedDataReader, create_reader


class FakeGriddedDataset:
    def __init__(self, *, num_dates: int = 10, missing: set[int] | None = None) -> None:
        self.shape = (1, 1, 1, num_dates)
        self.dates = np.datetime64("2020-01-01T00", "s") + np.arange(num_dates) * np.timedelta64(1, "h")
        self.frequency = dt.timedelta(hours=1)
        self.missing = missing or set()
        self.variables = ["x"]
        self.name_to_index = {"x": 0}
        self.resolution = "test"
        self.grids = [1]
        self.latitudes = np.array([0.0])
        self.longitudes = np.array([0.0])
        self.statistics = {}
        self._data = np.arange(num_dates, dtype=np.float32).reshape(1, 1, 1, num_dates)

    def __getitem__(self, key: tuple) -> np.ndarray:
        return self._data[key]

    def metadata(self) -> dict:
        return {}

    def supporting_arrays(self) -> dict:
        return {}


def _reader(
    *,
    num_dates: int = 10,
    missing: set[int] | None = None,
    reference_date: str = "2020-01-01T00",
) -> SegmentedDataReader:
    fake = FakeGriddedDataset(num_dates=num_dates, missing=missing)
    with patch("anemoi.training.data.readers.base.open_dataset", return_value=fake):
        return SegmentedDataReader(
            dataset_config="fake.zarr",
            segment_length=4,
            reference_date=reference_date,
        )


def test_grid_size_is_a_python_int() -> None:
    reader = _reader()
    reader.data.shape = (*reader.data.shape[:-1], np.int64(1))

    assert type(reader.grid_size) is int


def test_anchors_do_not_cross_segment_boundaries() -> None:
    reader = _reader()

    anchors = reader.valid_anchors([-1, 0, 1])

    np.testing.assert_array_equal(anchors.sequences, [0, 0, 1, 1])
    np.testing.assert_array_equal(anchors.positions, [1, 2, 1, 2])
    np.testing.assert_array_equal(
        anchors.times,
        np.array(["2020-01-01T01", "2020-01-01T02", "2020-01-01T05", "2020-01-01T06"], dtype="datetime64[s]"),
    )


def test_absolute_reference_phase_survives_start_date_trimming() -> None:
    reader = _reader(num_dates=8, reference_date="2019-12-31T22")

    assert reader.num_sequences == 3
    assert [reader.sequence_length(i) for i in range(reader.num_sequences)] == [2, 4, 2]


def test_missing_dates_are_excluded_within_segments() -> None:
    reader = _reader(missing={2})

    anchors = reader.valid_anchors([0])

    hours = (anchors.times - np.datetime64("2020-01-01T00", "s")).astype("timedelta64[h]").astype(np.int64)
    np.testing.assert_array_equal(hours, [0, 1, 3, 4, 5, 6, 7, 8, 9])


def test_factory_dispatches_segmented_config() -> None:
    config = OmegaConf.create(
        {
            "dataset_config": {"dataset": "fake.zarr"},
            "segmented": {
                "segment_length": 4,
                "reference_date": "2020-01-01T00",
                "sampling": {"stride": 2},
            },
        },
    )
    fake = FakeGriddedDataset()
    with patch("anemoi.training.data.readers.base.open_dataset", return_value=fake):
        reader = create_reader(config)

    assert isinstance(reader, SegmentedDataReader)
    assert reader.sampling == {"stride": 2}


def test_trajectory_and_segmented_are_mutually_exclusive() -> None:
    config = {
        "dataset_config": {"dataset": "fake.zarr"},
        "trajectory": {},
        "segmented": {"segment_length": 4, "reference_date": "2020-01-01"},
    }

    with pytest.raises(ValueError, match="either 'trajectory' or 'segmented'"):
        create_reader(config)
