import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


def _load_benchmark():
    path = Path(__file__).resolve().parent.parent / "experiments" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("sement_benchmark", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bench():
    return _load_benchmark()


def _write_png(path, arr):
    assert cv2.imwrite(str(path), arr), f"failed to write {path}"
    return path


def _minimal_assets(tmp_path):
    img = np.full((64, 64, 3), (180, 180, 180), dtype=np.uint8)
    img[16:48, 16:48] = (220, 80, 30)  # BGR blue-ish shirt
    img_path = _write_png(tmp_path / "source.png", img)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255
    mask_path = _write_png(tmp_path / "shirt_mask.png", mask)
    return img_path, mask_path


def _case(cid, operation, params, image="source.png", mask="shirt_mask.png"):
    return {
        "id": cid,
        "category": "synthetic_photo_like",
        "image": image,
        "mask": mask,
        "label": "shirt",
        "operation": operation,
        "params": params,
        "licence": "CC0-1.0",
        "source_url": "",
        "author": "test_benchmark",
        "notes": "Synthetic fixture: tests mechanics/pixel preservation, "
                 "not semantic model quality.",
    }


def test_benchmark_manifest_metrics_and_repeat(bench, tmp_path):
    _minimal_assets(tmp_path)
    cases = [
        _case("recolour_case", "recolour",
              {"target_hex": "#FF0000", "strength": 1.0, "feather_px": 2.0}),
        _case("warp_case", "warp",
              {"anchor": {"x": 16, "y": 32}, "tip": {"x": 47, "y": 32},
               "target_tip": {"x": 55, "y": 32}, "feather_px": 2.0,
               "hole_fill": "classical"}),
        _case("fill_case", "fill", {"radius": 3, "feather_px": 2.0}),
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(cases))

    report = bench.run_benchmark(manifest, repeat_check=True)

    assert set(report) >= {"run_header", "cases", "summary"}
    header = report["run_header"]
    for key in ("timestamp_utc", "git_commit", "python_version", "platform",
                "cpu_count", "gpu", "package_versions"):
        assert key in header
    assert set(header["package_versions"]) == {"numpy", "Pillow", "opencv"}
    assert header["package_versions"]["numpy"]

    summary = report["summary"]
    assert summary["total"] == 3
    assert summary["passed"] == 3
    assert summary["failed"] == 0
    assert summary["outside_diff_all_zero"] is True

    by_id = {c["id"]: c for c in report["cases"]}
    for cid in ("recolour_case", "warp_case", "fill_case"):
        c = by_id[cid]
        assert c["status"] == "ok", c
        assert c["outside_diff_pixels"] == 0, c
        assert c["outside_diff_max"] == 0, c
        assert c["outside_diff"]["max_absdiff"] == 0
        assert len(c["input_sha256"]) == 64
        assert len(c["output_sha256"]) == 64
        assert int(c["input_sha256"], 16) >= 0
        assert c["image_size"] == {"width": 64, "height": 64}
        assert c["wall_time_s"] >= 0
        assert 0.0 <= c["inside_changed_coverage"] <= 1.0
        assert c["inside_mean_absdiff"] >= 0
        assert c["category"] == "synthetic_photo_like"
        assert c["licence"] == "CC0-1.0"
        assert c["repeat_check"]["deterministic_match"] is True, c
        assert c["repeat_check"]["second_sha256"] == c["output_sha256"]

    recolour = by_id["recolour_case"]
    assert recolour["inside_changed_coverage"] > 0
    assert recolour["target_lab_distance_after"] < recolour["target_lab_distance_before"]

    warp = by_id["warp_case"]
    assert warp["engine_metrics"]["scale"] == pytest.approx(
        (55 - 16) / (47 - 16), rel=1e-6)
    assert warp["hole_fraction"] is not None

    fill = by_id["fill_case"]
    assert fill["degraded"] is True
    assert fill["provider"] in ("classical-telea", "fill") or fill["actual_provider"]


def test_benchmark_missing_file_recorded_as_error(bench, tmp_path):
    _minimal_assets(tmp_path)
    cases = [
        _case("missing_case", "recolour",
              {"target_hex": "#FF0000", "strength": 1.0},
              image="does_not_exist.png", mask="shirt_mask.png"),
        _case("good_case", "recolour",
              {"target_hex": "#00FF00", "strength": 1.0, "feather_px": 2.0}),
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(cases))

    report = bench.run_benchmark(manifest)
    by_id = {c["id"]: c for c in report["cases"]}
    assert by_id["missing_case"]["status"] == "error"
    assert by_id["missing_case"]["error_code"]
    assert by_id["missing_case"]["error_message"]
    assert by_id["good_case"]["status"] == "ok"
    assert report["summary"]["total"] == 2
    assert report["summary"]["passed"] == 1
    assert report["summary"]["failed"] == 1

    out_json = tmp_path / "results.json"
    rc = bench.main(["--manifest", str(manifest), "--out", str(out_json)])
    assert rc != 0
    written = json.loads(out_json.read_text())
    assert {c["id"]: c["status"] for c in written["cases"]} == {
        "missing_case": "error", "good_case": "ok"}


def test_synthetic_demo_generation(bench, tmp_path):
    out = tmp_path / "demo"
    manifest_path = bench.generate_synthetic_demo(out)
    assert manifest_path.is_file()
    cases = json.loads(manifest_path.read_text())
    categories = {c["category"] for c in cases}
    assert categories == {
        "synthetic_photo_like", "synthetic_anime_like",
        "synthetic_render_like", "pixel_art_synthetic"}
    assert {c["operation"] for c in cases} == {"recolour", "warp", "fill"}
    for c in cases:
        assert (out / c["image"]).is_file()
        assert (out / c["mask"]).is_file()
        assert "not semantic model quality" in c["notes"]
        for key in ("id", "category", "image", "mask", "label", "operation",
                    "params", "licence", "source_url", "author", "notes"):
            assert key in c
