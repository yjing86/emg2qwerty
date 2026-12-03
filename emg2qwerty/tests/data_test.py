# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import h5py
import numpy as np
import pytest

from emg2qwerty.data import LabelData, WindowedEMGDataset


@pytest.mark.parametrize(
    "text, labels",
    [
        ("aa", [0, 0]),
        ("ab", [0, 1]),
        ("", []),
        ("\n\r\b\x08", [95, 95, 94, 94]),
        ("⏎\na⌫\b", [95, 95, 0, 94, 94]),
        ("’“”—", [68, 63, 63, 74]),
    ],
)
def test_label_data(text: str, labels: list[int]):
    label_data1 = LabelData.from_str(text)
    label_data2 = LabelData.from_labels(labels)

    assert label_data1 == label_data2
    assert label_data1.text == label_data2.text
    assert list(label_data1.labels) == labels
    assert list(label_data2.labels) == labels

    assert LabelData.from_str(text + text) == label_data1 + label_data2
    assert LabelData.from_labels(labels + labels) == label_data1 + label_data2


@pytest.mark.parametrize(
    "session_length, expected_windows",
    [(0, 0), (3, 0), (4, 1), (5, 1), (6, 2)],
)
def test_dataset_counts_complete_windows(tmp_path, session_length, expected_windows):
    path = tmp_path / "session.hdf5"
    samples = np.zeros(
        session_length,
        dtype=[("time", "f8"), ("emg_left", "f4", (16,)), ("emg_right", "f4", (16,))],
    )
    samples["time"] = np.arange(session_length) / 2000
    with h5py.File(path, "w") as file:
        group = file.create_group("emg2qwerty")
        group.attrs["condition"] = "on_keyboard"
        group.attrs["keystrokes"] = "[]"
        group.create_dataset("timeseries", data=samples)

    dataset = WindowedEMGDataset(path, window_length=4, stride=2)
    assert len(dataset) == expected_windows
    for index in range(expected_windows):
        emg, _ = dataset[index]
        assert emg.shape[0] == 4
    with pytest.raises(IndexError):
        dataset[expected_windows]
