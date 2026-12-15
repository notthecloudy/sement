import json

import cv2
import numpy as np
import pytest

from sement.cli import main
from conftest import rect_mask, shirt_image, write_png


def run(capsys, argv):
    code = main(argv)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_end_to_end(tmp_path, capsys):
    img_path = tmp_path / "source.png"
    write_png(img_path, shirt_image())
    project = tmp_path / "proj"

    code, out, err = run(capsys, ["init", str(project), str(img_path), "--kind", "photo"])
    assert code == 0, err
    info = json.loads(out)
    assert info["source"]["width"] == 64

    mask_path = tmp_path / "shirt.png"
    write_png(mask_path, rect_mask())
    mj = tmp_path / "masks.json"
    mj.write_text(json.dumps([{"label": "shirt", "mask": str(mask_path)}]))
    code, out, err = run(capsys, ["import-masks", str(project), str(mj)])
    assert code == 0, err
    regions = json.loads(out)
    assert regions[0]["label"] == "shirt" and regions[0]["custom"] is False  # seed term

    preview = tmp_path / "preview.png"
    code, out, err = run(capsys, [
        "recolour", str(project), "--label", "shirt", "--target", "#8B0000",
        "--preview", str(preview),
    ])
    assert code == 0, err
    res = json.loads(out)
    assert res["committed"] is False and preview.exists()
    result_id = res["result_id"]

    # still uncommitted
    code, out, err = run(capsys, ["inspect", str(project)])
    assert code == 0, err
    assert json.loads(out)["head_op"] == -1

    code, out, err = run(capsys, ["commit", str(project), "--result", result_id])
    assert code == 0, err
    assert json.loads(out)["head_op"] == 0

    exported = tmp_path / "export.png"
    code, out, err = run(capsys, ["export", str(project), str(exported)])
    assert code == 0, err
    src = cv2.imread(str(img_path))
    exp = cv2.imread(str(exported))
    mask = rect_mask() > 0
    assert np.array_equal(exp[~mask], src[~mask])
    assert not np.array_equal(exp[mask], src[mask])

    hist = tmp_path / "h.json"
    code, out, err = run(capsys, ["history", str(project)])
    assert code == 0, err
    assert len(json.loads(out)["ops"]) == 1

    code, out, err = run(capsys, ["undo", str(project)])
    assert code == 0, err
    assert json.loads(out)["head_op"] == -1
    exported2 = tmp_path / "export2.png"
    code, _, err = run(capsys, ["export", str(project), str(exported2)])
    assert code == 0, err
    assert np.array_equal(cv2.imread(str(exported2)), src)


def test_cli_capabilities_honest(tmp_path, capsys):
    code, out, err = run(capsys, ["capabilities"])
    assert code == 0, err
    caps = {c["id"]: c for c in json.loads(out)}
    assert caps["manual"]["status"] == "available"
    assert caps["classical-telea"]["status"] == "available"
    assert caps["grounding-sam"]["status"] == "missing_weights"
    assert caps["sd2-inpaint"]["status"] == "missing_weights"


def test_cli_coded_error_nonzero_json_stderr(tmp_path, capsys):
    img_path = tmp_path / "s.png"
    write_png(img_path, shirt_image())
    project = tmp_path / "proj"
    assert main(["init", str(project), str(img_path)]) == 0
    capsys.readouterr()
    code, out, err = run(capsys, [
        "recolour", str(project), "--label", "nope", "--target", "#FF0000",
        "--preview", str(tmp_path / "p.png"),
    ])
    assert code != 0
    payload = json.loads(err)
    assert payload["code"] == "E_NO_TARGET"
