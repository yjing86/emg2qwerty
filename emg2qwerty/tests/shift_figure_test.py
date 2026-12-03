import json

import pytest

from scripts.make_shift_figure import EXPECTED, read_runs


def write_evaluation(path, **metadata):
    counts = dict(reference_chars=1, substitutions=0, deletions=0, insertions=0)
    item = dict(
        session="test",
        start_sample=0,
        stop_sample=1,
        reference="a",
        prediction="a",
        **counts,
    )
    conditions = [
        dict(left=left, right=right, items=[item], cer_pct=0, **counts)
        for left, right in sorted(EXPECTED)
    ]
    evaluation = dict(
        complete_split=True, split="test", seed=0, conditions=conditions, **metadata
    )
    path.write_text(json.dumps(evaluation))


@pytest.mark.parametrize(
    "run_id, checkpoint",
    [
        ("E5", "epoch-39.ckpt"),
        ("E2b", "E2b.ckpt"),
        ("custom-run", "epoch-39.ckpt"),
    ],
)
def test_reject_mislabeled_study_run(tmp_path, run_id, checkpoint):
    path = tmp_path / "test.json"
    write_evaluation(path, run_id=run_id, checkpoint=checkpoint)

    with pytest.raises(ValueError) as error:
        read_runs([f"E1={path}"])

    for detail in (str(path), "E1", run_id):
        assert detail in str(error.value)


@pytest.mark.parametrize(
    "metadata",
    [
        {"run_id": "E5"},
        {"run_id": "epoch-39", "checkpoint": "epoch-39.ckpt"},
        {},
    ],
)
def test_read_matching_or_unidentified_study_run(tmp_path, metadata):
    path = tmp_path / "test.json"
    write_evaluation(path, **metadata)

    assert list(read_runs([f"E5={path}"])) == ["E5"]
