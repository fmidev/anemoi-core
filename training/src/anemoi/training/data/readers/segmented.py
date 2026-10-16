# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime as dt
import logging

import numpy as np
from rich.tree import Tree

from anemoi.models.data.sample import GriddedSample
from anemoi.training.data.readers.gridded import GriddedDataReader
from anemoi.training.data.usable_indices import ReaderAnchors, get_usable_indices
from anemoi.training.utils.time_indices import TimeIndices

LOGGER = logging.getLogger(__name__)


class SegmentedDataReader(GriddedDataReader):
    """Gridded valid-time series split into independent fixed-length segments.

    This is for datasets built by stitching successive forecast segments into a regular
    date axis. Samples are restricted to one segment so their time window cannot cross
    from one forecast initialisation to another.
    """

    def __init__(
        self,
        dataset_config: str | dict,
        start: dt.datetime | int | None = None,
        end: dt.datetime | int | None = None,
        segment_length: int | None = None,
        reference_date: str | dt.datetime | None = None,
        sampling: dict | None = None,
        tendency_statistics_file: str | None = None,
    ) -> None:
        super().__init__(
            dataset_config,
            start=start,
            end=end,
            tendency_statistics_file=tendency_statistics_file,
        )
        if segment_length is None or int(segment_length) < 1:
            msg = f"segmented.segment_length must be a positive number of steps, got {segment_length}."
            raise ValueError(msg)
        if reference_date is None:
            msg = "segmented.reference_date (a date on which a segment starts) is required."
            raise ValueError(msg)

        self.segment_length = int(segment_length)
        self.reference_date = np.datetime64(reference_date, "s")
        self.sampling = sampling if sampling is not None else {"stride": 1}

        dates = np.asarray(self.dates).astype("datetime64[s]")
        if len(dates) == 0:
            msg = "Segmented dataset has no dates."
            raise ValueError(msg)
        step = np.timedelta64(int(self.frequency.total_seconds()), "s")
        if len(dates) > 1 and not np.all(np.diff(dates) == step):
            msg = "Segmented dataset requires a regular date axis matching its frequency."
            raise ValueError(msg)
        offset_from_reference = dates[0] - self.reference_date
        if offset_from_reference % step != np.timedelta64(0, "s"):
            msg = (
                f"reference_date {self.reference_date} is not on the dataset date grid "
                f"(first date {dates[0]}, frequency {step})."
            )
            raise ValueError(msg)

        # Number of positions from the first opened date to the next absolute segment
        # boundary. Keeping this phase absolute makes start/end filtering harmless.
        first_boundary = int(-(offset_from_reference // step) % self.segment_length)
        starts = list(range(first_boundary, len(dates), self.segment_length))
        if first_boundary > 0:
            starts.insert(0, 0)
        self._sequence_starts = np.asarray(starts, dtype=np.int64)
        self._sequence_lengths = np.diff(np.append(self._sequence_starts, len(dates))).astype(np.int64)

        LOGGER.info(
            "SegmentedDataReader: %d dates, %d segments (length=%d, first-boundary-offset=%d, reference=%s).",
            len(dates),
            self.num_sequences,
            self.segment_length,
            first_boundary,
            self.reference_date,
        )

    @property
    def num_sequences(self) -> int:
        """Number of (possibly partial) segments in the opened date range."""
        return len(self._sequence_starts)

    def sequence_length(self, sequence: int = 0) -> int:
        """Number of dates in a segment."""
        return int(self._sequence_lengths[sequence])

    def _global_positions(self, sequence: int, positions: TimeIndices) -> TimeIndices:
        """Translate positions within a segment to positions on the dataset date axis."""
        start = int(self._sequence_starts[sequence])
        length = self.sequence_length(sequence)
        if isinstance(positions, slice):
            if (positions.start is not None and not 0 <= positions.start <= length) or (
                positions.stop is not None and not 0 <= positions.stop <= length
            ):
                msg = f"Slice {positions} is outside segment {sequence} of length {length}."
                raise IndexError(msg)
            first, stop, stride = positions.indices(length)
            return slice(start + first, start + stop, stride)
        if isinstance(positions, (int, np.integer)):
            position = int(positions)
            if not 0 <= position < length:
                msg = f"Position {position} is outside segment {sequence} of length {length}."
                raise IndexError(msg)
            return start + position
        positions = np.asarray(positions, dtype=np.int64)
        if np.any((positions < 0) | (positions >= length)):
            msg = f"Positions are outside segment {sequence} of length {length}."
            raise IndexError(msg)
        result = start + positions
        return result.tolist() if isinstance(positions, np.ndarray) else result

    def valid_anchors(self, relative_indices: list[int] | np.ndarray) -> ReaderAnchors:
        """Return anchors whose requested time window fits inside each segment."""
        relative_indices = np.asarray(relative_indices, dtype=np.int64)
        missing = {int(i) for i in self.missing}
        sequence_rows: list[np.ndarray] = []
        position_rows: list[np.ndarray] = []
        for sequence, (start, length) in enumerate(zip(self._sequence_starts, self._sequence_lengths, strict=True)):
            start, length = int(start), int(length)
            segment_missing = {index - start for index in missing if start <= index < start + length}
            positions = get_usable_indices(segment_missing, int(length), relative_indices)
            if len(positions):
                sequence_rows.append(np.full(len(positions), sequence, dtype=np.int64))
                position_rows.append(positions)

        if not sequence_rows:
            empty = np.empty(0, dtype=np.int64)
            return ReaderAnchors(times=np.empty(0, dtype="datetime64[s]"), sequences=empty, positions=empty)

        sequences = np.concatenate(sequence_rows)
        positions = np.concatenate(position_rows)
        global_positions = self._sequence_starts[sequences] + positions
        return ReaderAnchors(
            times=np.asarray(self.dates).astype("datetime64[s]")[global_positions],
            sequences=sequences,
            positions=positions,
        )

    def get_sample(self, sequence: int, positions: TimeIndices) -> GriddedSample:
        """Load positions from one segment, mapped to the underlying date axis."""
        return super().get_sample(0, self._global_positions(sequence, positions))

    def tree(self, prefix: str = "") -> Tree:
        tree = super().tree(prefix)
        tree.add(f"Segments: {self.num_sequences} (length {self.segment_length})")
        tree.add(f"Sampling: {self.sampling}")
        return tree
