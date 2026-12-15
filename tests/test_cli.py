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


def test_cli_verify_and_gc(tmp_path, capsys):
    from sement.store import CASStore

    project = _cli_project(tmp_path, capsys)
    code, out, err = run(capsys, ["verify", str(project)])
    assert code == 0, err
    report = json.loads(out)
    assert report["ok"] is True

    orphan = CASStore(project).put_bytes(b"orphan-cli-gc")
    code, out, err = run(capsys, ["gc", str(project)])
    assert code == 0, err
    dry = json.loads(out)
    assert dry["dry_run"] is True and orphan in dry["candidates"]
    assert CASStore(project).exists(orphan)

    code, out, err = run(capsys, ["gc", str(project), "--apply"])
    assert code == 0, err
    applied = json.loads(out)
    assert orphan in applied["deleted"]
    assert not CASStore(project).exists(orphan)

    # tampered blob: verify exits nonzero with ok=False report
    from sement.engine import Engine

    mask_hash = Engine(project).manifest.regions[0].mask_blob
    CASStore(project).path_for(mask_hash).write_bytes(b"tampered")
    code, out, err = run(capsys, ["verify", str(project)])
    assert code == 1
    assert json.loads(out)["ok"] is False


def test_cli_degraded_commit_requires_confirm(tmp_path, capsys):
    project = _cli_project(tmp_path, capsys)
    code, out, err = run(capsys, [
        "fill", str(project), "--label", "shirt", "--preview", str(tmp_path / "p.png"),
    ])
    assert code == 0, err
    result_id = json.loads(out)["result_id"]
    assert json.loads(out)["degraded"] is True

    code, out, err = run(capsys, ["commit", str(project), "--result", result_id])
    assert code != 0
    assert json.loads(err)["code"] == "E_DEGRADED_CONFIRM_REQUIRED"

    code, out, err = run(capsys, [
        "commit", str(project), "--result", result_id, "--confirm-degraded",
    ])
    assert code == 0, err
    assert json.loads(out)["head_op"] == 0

    # inline --commit flow honours the same gate (fresh project: a fill
    # commit marks its region stale, so reuse would refuse for stale instead)
    sub = tmp_path / "second"
    sub.mkdir()
    img2 = sub / "s.png"
    write_png(img2, shirt_image())
    project2 = sub / "proj"
    assert main(["init", str(project2), str(img2)]) == 0
    capsys.readouterr()
    write_png(sub / "shirt.png", rect_mask())
    (sub / "m.json").write_text(json.dumps(
        [{"label": "shirt", "mask": str(sub / "shirt.png")}]))
    assert main(["import-masks", str(project2), str(sub / "m.json")]) == 0
    capsys.readouterr()
    code, out, err = run(capsys, [
        "fill", str(project2), "--label", "shirt", "--commit",
        "--preview", str(sub / "p2.png"),
    ])
    assert code != 0
    assert json.loads(err)["code"] == "E_DEGRADED_CONFIRM_REQUIRED"
    code, out, err = run(capsys, [
        "fill", str(project2), "--label", "shirt", "--commit", "--confirm-degraded",
        "--preview", str(sub / "p3.png"),
    ])
    assert code == 0, err
    assert json.loads(out)["committed"] is True


def test_cli_capabilities_honest(tmp_path, capsys):
    code, out, err = run(capsys, ["capabilities"])
    assert code == 0, err
    caps = {c["id"]: c for c in json.loads(out)}
    assert caps["manual"]["status"] == "available"
    assert caps["classical-telea"]["status"] == "available"
    assert caps["grounding-sam"]["status"] == "missing_weights"
    assert caps["sd-inpaint"]["status"] == "missing_weights"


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


def _cli_project(tmp_path, capsys):
    img_path = tmp_path / "s.png"
    write_png(img_path, shirt_image())
    project = tmp_path / "proj"
    assert main(["init", str(project), str(img_path)]) == 0
    mask_path = tmp_path / "shirt.png"
    write_png(mask_path, rect_mask())
    mj = tmp_path / "masks.json"
    mj.write_text(json.dumps([{"label": "shirt", "mask": str(mask_path)}]))
    assert main(["import-masks", str(project), str(mj)]) == 0
    capsys.readouterr()
    return project


def test_cli_fill_sd_missing_provider_coded_error(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("SEMENT_SD_INPAINT_MODEL", raising=False)
    project = _cli_project(tmp_path, capsys)
    manifest_before = (project / "manifest.json").read_text()

    code, _out, err = run(capsys, [
        "fill", str(project), "--label", "shirt", "--provider", "sd-inpaint",
        "--prompt", "short black hair", "--seed", "42",
        "--preview", str(tmp_path / "p.png"),
    ])
    assert code != 0
    assert json.loads(err)["code"] == "E_PROVIDER_MISSING"
    assert (project / "manifest.json").read_text() == manifest_before
    assert not (project / "pending.json").exists()

    # Missing prompt in the light env surfaces the same engine coded error
    # (availability gate fires before the provider prompt check).
    code, _out, err = run(capsys, [
        "fill", str(project), "--label", "shirt", "--provider", "sd-inpaint",
    ])
    assert code != 0
    assert json.loads(err)["code"] == "E_PROVIDER_MISSING"
    assert (project / "manifest.json").read_text() == manifest_before

    code, out, err = run(capsys, ["inspect", str(project)])
    assert code == 0, err
    assert json.loads(out)["head_op"] == -1


def test_cli_fill_sd_fake_provider_threads_params(tmp_path, capsys, monkeypatch):
    import sement.engine as engine_mod

    from sement.providers.base import ProviderInfo

    seen = {}

    class FakeSd:
        def inpaint(self, image, mask, params=None):
            seen.update(params or {})
            out = np.array(image, copy=True)
            out[np.asarray(mask) > 0] = (10, 20, 30)
            return out, None, {
                "provider": "sd-inpaint", "provider_id": "sd-inpaint",
                "degraded": False,
            }

    info = ProviderInfo(id="sd-inpaint", kind="inpaint", version="1",
                        licence_spdx="CreativeML-OpenRAIL-M",
                        status="available", reason=None)
    monkeypatch.setattr(engine_mod, "get_provider_info", lambda pid: info)
    monkeypatch.setattr(engine_mod, "get_provider", lambda pid: FakeSd())

    project = _cli_project(tmp_path, capsys)
    code, out, err = run(capsys, [
        "fill", str(project), "--label", "shirt", "--provider", "sd-inpaint",
        "--prompt", "short black hair", "--negative-prompt", "blurry, lowres",
        "--seed", "7", "--steps", "12", "--guidance", "5.5",
        "--preview", str(tmp_path / "p.png"),
    ])
    assert code == 0, err
    payload = json.loads(out)
    assert payload["provider"] == "sd-inpaint"
    assert payload["degraded"] is False
    assert payload["committed"] is False and payload["head_op"] == -1
    assert seen["prompt"] == "short black hair"
    assert seen["negative_prompt"] == "blurry, lowres"
    assert seen["seed"] == 7 and seen["steps"] == 12 and seen["guidance"] == 5.5

    code, out, err = run(capsys, [
        "commit", str(project), "--result", payload["result_id"],
    ])
    assert code == 0, err
    assert json.loads(out)["head_op"] == 0
