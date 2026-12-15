import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import rect_mask, shirt_image, write_png
from sement import cli, mcp_server as ms
from sement.engine import Engine
from sement.providers.base import ProviderInfo
from sement.providers.grounding_sam import (
    GroundingSamProvider,
    grounding_sam_provider_info,
)
from sement.registry import capabilities_dict, get_provider, get_provider_info, is_available
from sement.schema import ProviderMissingError


class FakeGDINOProcessor:
    def __init__(self, boxes_by_text, state):
        self.boxes_by_text = boxes_by_text
        self.state = state

    def __call__(self, text=None, images=None, return_tensors=None):
        self.state["texts"].append(text)
        return {"text": text}

    def post_process_grounded_object_detection(
            self, outputs, threshold=None, text_threshold=None, target_sizes=None):
        data = self.boxes_by_text.get(outputs["text"], {"boxes": [], "scores": []})
        return [{"boxes": data["boxes"], "scores": data["scores"]}]


class FakeGDINOModel:
    def __init__(self, state):
        self.state = state

    def __call__(self, **kwargs):
        return kwargs

    def close(self):
        self.state["events"].append("gdino_close")


class FakeSAMProcessor:
    def __init__(self, state):
        self.state = state

    def __call__(self, images=None, input_boxes=None, return_tensors=None):
        return {"input_boxes": input_boxes, "size": images.size if images else None}

    def post_process_masks(self, pred_masks, original_sizes=None):
        (h, w), = original_sizes
        box = pred_masks
        mask = np.zeros((h, w), dtype=np.float32)
        if tuple(box) not in self.state["empty_boxes"]:
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 1.0
        return [mask]


class FakeSAMModel:
    def __init__(self, state):
        self.state = state

    def __call__(self, multimask_output=False, **kwargs):
        box = kwargs["input_boxes"][0][0]
        self.state["sam_boxes"].append(list(box))
        iou = self.state["ious"].get(tuple(box), 0.9)
        return SimpleNamespace(pred_masks=list(box), iou_scores=[iou])

    def close(self):
        self.state["events"].append("sam_close")


def _fake_provider(boxes_by_text, ious=None, empty_boxes=()):
    state = {
        "texts": [], "sam_boxes": [], "events": [],
        "ious": ious or {}, "empty_boxes": set(empty_boxes),
    }

    def gdino_factory(model_dir, dtype, device):
        state["events"].append("gdino_factory")
        state["gdino_args"] = (model_dir, dtype, device)
        return FakeGDINOProcessor(boxes_by_text, state), FakeGDINOModel(state)

    def sam_factory(model_dir, dtype, device):
        state["events"].append("sam_factory")
        return FakeSAMProcessor(state), FakeSAMModel(state)

    provider = GroundingSamProvider(gdino_factory=gdino_factory, sam_factory=sam_factory)
    return provider, state


def _img(h=48, w=64):
    return np.full((h, w, 3), (180, 180, 180), dtype=np.uint8)


def _boxes():
    return {
        "hair.": {"boxes": [[10, 10, 20, 20], [-5, 2, 70, 30]], "scores": [0.4, 0.88]},
        "face.": {"boxes": [[8, 8, 20, 20]], "scores": [0.86]},
        "arm.": {"boxes": [[0, 0, 10, 10]], "scores": [0.10]},
        "ghost.": {"boxes": [[30, 30, 44, 44]], "scores": [0.99]},
    }


# --- registry / availability (env matrix, weights-first) ---

def test_registry_env_unset_is_missing_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SEMENT_GDINO_MODEL", raising=False)
    monkeypatch.delenv("SEMENT_SAM2_MODEL", raising=False)
    info = get_provider_info("grounding-sam")
    assert info.status == "missing_weights"
    assert info.id == "grounding-sam"
    assert info.kind == "segment"
    assert info.licence_spdx == "Apache-2.0"
    assert "SEMENT_GDINO_MODEL" in info.reason
    assert "SEMENT_SAM2_MODEL" in info.reason
    assert "IDEA-Research/grounding-dino-tiny" in info.reason
    assert "facebook/sam2.1-hiera-small" in info.reason
    assert is_available("grounding-sam") is False
    assert get_provider("grounding-sam") is None
    caps = {c["id"]: c for c in capabilities_dict()
            if c["id"] == "grounding-sam"}
    assert caps["grounding-sam"]["status"] == "missing_weights"


def test_registry_one_env_unset_is_missing_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    gdino = tmp_path / "gdino"
    gdino.mkdir()
    (gdino / "config.json").write_text("{}")
    monkeypatch.setenv("SEMENT_GDINO_MODEL", str(gdino))
    monkeypatch.delenv("SEMENT_SAM2_MODEL", raising=False)
    info = get_provider_info("grounding-sam")
    assert info.status == "missing_weights"
    assert "SEMENT_SAM2_MODEL" in info.reason


def test_registry_dummy_dirs_without_config_is_missing_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, var in (("gdino", "SEMENT_GDINO_MODEL"), ("sam", "SEMENT_SAM2_MODEL")):
        d = tmp_path / name
        d.mkdir()
        monkeypatch.setenv(var, str(d))
    info = grounding_sam_provider_info()
    assert info.status == "missing_weights"
    assert "SEMENT_GDINO_MODEL" in info.reason
    assert "SEMENT_SAM2_MODEL" in info.reason
    assert "config.json" in info.reason


def test_registry_dummy_dirs_with_config_not_missing_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, var in (("gdino", "SEMENT_GDINO_MODEL"), ("sam", "SEMENT_SAM2_MODEL")):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text("{}")
        monkeypatch.setenv(var, str(d))
    info = grounding_sam_provider_info()
    # available with generative extra (+CUDA optional), unavailable without it
    assert info.status in {"available", "unavailable"}
    assert info.status != "missing_weights"


def test_registry_nonexistent_dirs_is_missing_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMENT_GDINO_MODEL", str(tmp_path / "nope-g"))
    monkeypatch.setenv("SEMENT_SAM2_MODEL", str(tmp_path / "nope-s"))
    assert grounding_sam_provider_info().status == "missing_weights"


# --- provider with fake factories ---

def test_segment_trailing_period_top_box_threshold_clipping_and_iou():
    provider, state = _fake_provider(
        _boxes(), ious={(8.0, 8.0, 20.0, 20.0): 0.77},
        empty_boxes={(30.0, 30.0, 44.0, 44.0)})
    drafts = provider.segment(_img(), ["hair.", "face", "arm", "ghost"])

    assert state["texts"] == ["hair.", "face.", "arm.", "ghost."]
    assert all(t.endswith(".") for t in state["texts"])
    # arm below threshold and ghost (empty mask) skipped; no faked regions
    assert [d.label for d in drafts] == ["hair", "face"]

    hair, face = drafts
    # top box = argmax score (second box), clipped to 64x48 image bounds
    assert state["sam_boxes"][0] == [0.0, 2.0, 64.0, 30.0]
    assert hair.bbox == [0, 2, 64, 30]
    assert int((hair.mask > 0).sum()) == 64 * 28
    assert hair.mask.dtype == np.uint8
    assert hair.confidence.detection == pytest.approx(0.88)
    assert hair.confidence.label is None  # no label==detection aliasing (ADR-0007)
    assert hair.confidence.mask_iou_pred == pytest.approx(0.9)

    assert face.bbox == [8, 8, 20, 20]
    assert int((face.mask > 0).sum()) == 12 * 12
    assert face.confidence.detection == pytest.approx(0.86)
    assert face.confidence.label is None
    assert face.confidence.mask_iou_pred == pytest.approx(0.77)

    for d in drafts:
        assert d.provenance.source == "model"
        assert d.provenance.provider_id == "grounding-sam"
        assert d.provenance.provider_version == "1"
        assert len(d.mask_bytes) > 0
    assert provider.info.status == "available"


def test_segment_releases_gdino_before_sam_and_keeps_sam_resident():
    provider, state = _fake_provider(_boxes())
    provider.segment(_img(), ["face"])
    events = state["events"]
    assert events.index("gdino_factory") < events.index("gdino_close")
    assert events.index("gdino_close") < events.index("sam_factory")
    # SAM stays resident on the instance across calls (ADR-0009).
    assert "sam_close" not in events
    provider.segment(_img(), ["face"])
    assert state["events"].count("gdino_factory") == 2  # GDINO per call
    assert state["events"].count("sam_factory") == 1  # SAM cached
    provider.unload()
    assert "sam_close" in state["events"]
    provider.segment(_img(), ["face"])
    assert state["events"].count("sam_factory") == 2  # reloaded after unload


def test_segment_threshold_drop_never_loads_sam():
    provider, state = _fake_provider(_boxes())
    drafts = provider.segment(_img(), ["hair", "face"], threshold=0.95)
    assert drafts == []
    assert "sam_factory" not in state["events"]
    assert state["texts"] == ["hair.", "face."]


def test_segment_empty_prompts_returns_empty():
    provider, state = _fake_provider(_boxes())
    assert provider.segment(_img(), []) == []
    assert provider.segment(_img(), None) == []
    assert "gdino_factory" not in state["events"]


# --- engine analyse ---

def _engine_fake_provider():
    boxes = {
        "hair.": {"boxes": [[4, 4, 20, 20]], "scores": [0.9]},
        "face.": {"boxes": [[24, 24, 40, 40]], "scores": [0.8]},
    }
    provider, _state = _fake_provider(boxes, ious={(4.0, 4.0, 20.0, 20.0): 0.91})
    return provider


def test_engine_analyse_stores_proposals_and_record(shirt_project):
    engine = shirt_project["engine"]
    fake = _engine_fake_provider()
    accepted_before = [r.id for r in engine.manifest.regions]
    result = engine.analyse(["hair", "face"], provider=fake)

    proposals = result["proposals"]
    assert list(result) == proposals
    assert [p.prompt for p in proposals] == ["hair", "face"]
    assert all(p.label is None for p in proposals)
    assert result["provider"] == "grounding-sam"
    for p in proposals:
        assert p.stale is False
        assert p.status == "proposal"
        assert engine.store.exists(p.mask_blob)
        mask = engine.region_mask(p)
        assert int(mask.sum()) > 0
        assert p.appearance is not None
        assert p.appearance.mean_lab is not None and len(p.appearance.mean_lab) == 3
        assert p.provenance.provider_id == "grounding-sam"
        assert p.provenance.source == "model"
        assert p.provenance.prompt == p.prompt
        assert p.source_head_op == -1
    assert proposals[0].confidence.mask_iou_pred == pytest.approx(0.91)
    assert proposals[0].confidence.detection == pytest.approx(0.9)
    assert proposals[0].confidence.label is None

    # analyse never touches accepted regions or characters
    assert [r.id for r in engine.manifest.regions] == accepted_before
    assert [r.label for r in engine.manifest.regions] == ["shirt"]
    assert [p.id for p in engine.manifest.proposals] == [p.id for p in proposals]

    assert len(engine.manifest.analyses) == 1
    record = engine.manifest.analyses[0]
    assert record["provider_id"] == "grounding-sam"
    assert record["labels"] == ["hair", "face"]
    assert record["proposal_ids"] == [p.id for p in proposals]
    assert record["region_ids"] == [p.id for p in proposals]
    assert record["ts"]
    assert "replaced_regions" not in record

    # second analyse appends proposals; accepted regions still untouched
    result2 = engine.analyse(["hair"], provider=fake)
    assert [p.prompt for p in result2["proposals"]] == ["hair"]
    assert [r.label for r in engine.manifest.regions] == ["shirt"]
    assert len(engine.manifest.proposals) == 3
    assert len(engine.manifest.analyses) == 2
    assert any("single-figure" in w for w in result2["warnings"])


def test_engine_analyse_missing_provider_no_writes(shirt_project, monkeypatch):
    monkeypatch.delenv("SEMENT_GDINO_MODEL", raising=False)
    monkeypatch.delenv("SEMENT_SAM2_MODEL", raising=False)
    engine = shirt_project["engine"]
    before = (engine.project_dir / "manifest.json").read_text()
    with pytest.raises(ProviderMissingError) as excinfo:
        engine.analyse(["hair"])
    assert excinfo.value.code == "E_PROVIDER_MISSING"
    assert (engine.project_dir / "manifest.json").read_text() == before


def test_engine_analyse_unknown_label_warns_not_fakes(shirt_project):
    engine = shirt_project["engine"]
    fake = _engine_fake_provider()
    result = engine.analyse(["hair", "nonexistent-thing"], provider=fake)
    assert [p.prompt for p in result["proposals"]] == ["hair"]
    assert [r.label for r in engine.manifest.regions] == ["shirt"]  # untouched
    assert any("nonexistent-thing" in w for w in result["warnings"])


# --- CLI ---

def test_cli_analyse_missing_provider_coded_error(shirt_project, monkeypatch, capsys):
    monkeypatch.delenv("SEMENT_GDINO_MODEL", raising=False)
    monkeypatch.delenv("SEMENT_SAM2_MODEL", raising=False)
    rc = cli.main(["analyse", str(shirt_project["project"]), "--labels", "hair,face"])
    out, err = capsys.readouterr()
    assert rc == 1
    payload = json.loads(err.strip().splitlines()[-1])
    assert payload["code"] == "E_PROVIDER_MISSING"
    assert out == ""


def test_cli_analyse_success_summary(shirt_project, monkeypatch, capsys):
    import sement.engine as engine_mod

    fake = _engine_fake_provider()
    info = ProviderInfo(id="grounding-sam", kind="segment", version="1",
                        licence_spdx="Apache-2.0", status="available", reason=None)
    monkeypatch.setattr(engine_mod, "get_provider_info", lambda pid: info)
    monkeypatch.setattr(engine_mod, "get_provider", lambda pid: fake)
    rc = cli.main(["analyse", str(shirt_project["project"]),
                   "--labels", "hair,face", "--threshold", "0.25"])
    out, _err = capsys.readouterr()
    assert rc == 0
    payload = json.loads(out)
    assert payload["provider"] == "grounding-sam"
    assert "regions_created" not in payload
    assert [r["prompt"] for r in payload["proposals"]] == ["hair", "face"]
    first = payload["proposals"][0]
    assert first["id"] and first["bbox"] == [4, 4, 20, 20]
    assert first["label"] is None
    assert first["source_head_op"] == -1
    assert first["confidence"]["detection"] == pytest.approx(0.9)
    assert first["confidence"]["label"] is None
    assert "warnings" in payload


# --- MCP analyse ---

def _mcp_workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    write_png(ws / "source.png", shirt_image())
    write_png(ws / "shirt_mask.png", rect_mask())
    (ws / "masks.json").write_text(
        json.dumps({"masks": [{"label": "shirt", "mask": "shirt_mask.png"}]}))
    assert "error_code" not in ms.import_image(ws, "proj", "source.png")
    assert "error_code" not in ms.import_manual_masks(ws, "proj", "masks.json")
    return ws


def test_mcp_analyse_labels_missing_provider_honest(tmp_path, monkeypatch):
    monkeypatch.delenv("SEMENT_GDINO_MODEL", raising=False)
    monkeypatch.delenv("SEMENT_SAM2_MODEL", raising=False)
    ws = _mcp_workspace(tmp_path)
    res = ms.analyse(ws, "proj", labels=["hair"], provider="grounding-sam")
    assert "error_code" not in res, res
    assert res["ml_analysis_performed"] is False
    assert [r["label"] for r in res["regions"]] == ["shirt"]  # unchanged, not faked
    assert any("grounding-sam" in w for w in res["warnings"]), res["warnings"]

    no_labels = ms.analyse(ws, "proj")
    assert no_labels["ml_analysis_performed"] is False
    assert [r["label"] for r in no_labels["regions"]] == ["shirt"]


def test_mcp_analyse_labels_available_provider_runs(tmp_path, monkeypatch):
    import sement.engine as engine_mod

    ws = _mcp_workspace(tmp_path)
    fake = _engine_fake_provider()
    info = ProviderInfo(id="grounding-sam", kind="segment", version="1",
                        licence_spdx="Apache-2.0", status="available", reason=None)
    monkeypatch.setattr(ms, "get_provider_info", lambda pid: info)
    monkeypatch.setattr(engine_mod, "get_provider_info", lambda pid: info)
    monkeypatch.setattr(engine_mod, "get_provider", lambda pid: fake)
    res = ms.analyse(ws, "proj", labels=["hair"], provider="grounding-sam")
    assert "error_code" not in res, res
    assert res["ml_analysis_performed"] is True
    assert res["provider"] == "grounding-sam"
    assert [r["prompt"] for r in res["proposals"]] == ["hair"]
    assert res["proposals"][0]["label"] is None
    assert res["proposals"][0]["display_label"] == "hair"
    assert res["proposals"][0]["confidence"]["detection"] == pytest.approx(0.9)
    assert res["proposals"][0]["confidence"]["label"] is None
    # accepted regions unchanged by analyse
    assert [r["label"] for r in res["regions"]] == ["shirt"]


# --- real integration (gated) ---

@pytest.mark.skipif(
    not (os.environ.get("SEMENT_GDINO_MODEL") and os.environ.get("SEMENT_SAM2_MODEL")),
    reason="SEMENT_GDINO_MODEL/SEMENT_SAM2_MODEL not set; real weights required",
)
def test_real_grounding_sam_synthetic():
    img = np.full((128, 128, 3), (200, 200, 200), dtype=np.uint8)
    img[32:96, 32:96] = (30, 80, 220)
    provider = GroundingSamProvider()
    assert provider.info.status == "available", provider.info.reason
    drafts = provider.segment(img, ["rectangle"], threshold=0.05)
    assert isinstance(drafts, list)
    for d in drafts:
        assert d.mask.shape == (128, 128)
        assert len(d.bbox) == 4
        assert int((d.mask > 0).sum()) > 0
        assert d.confidence.detection is not None
