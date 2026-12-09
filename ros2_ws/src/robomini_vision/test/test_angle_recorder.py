import csv

from robomini_vision.angle_recorder import FIELDS, AngleRecorder


def test_recorder_writes_header_and_rows(tmp_path):
    path = tmp_path / "angles.csv"
    rec = AngleRecorder(str(path))
    rec.write(wall_time=1.0, gt_theta=0.5, obs_theta=0.51,
              pred_now=0.49, fire=False, visible=True)
    rec.close()

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert set(rows[0]) == set(FIELDS)
    assert float(rows[0]["gt_theta"]) == 0.5
    assert rows[0]["fire"] == "0"
    assert rows[0]["visible"] == "1"
