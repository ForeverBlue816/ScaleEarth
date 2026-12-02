import json
import subprocess
import sys
from pathlib import Path

import torch

from scaleearth.data.collator import GSDVQACollator
from scaleearth.data.dataset import build_messages, fit_pixels, supervise_assistant_turns

ROOT = Path(__file__).resolve().parents[1]


def _run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "tools" / script), *map(str, args)],
                          capture_output=True, text=True)


def _xben_fixture(tmp_path, n_images=6, per_image=5, pad=40):
    """Mimic the release: a long run of inactive stubs, then one-line JSON arrays."""
    questions = [{"id": i, "active": False} for i in range(pad)]
    answers = [{"id": i, "active": False} for i in range(pad)]
    qid = pad
    for img in range(n_images):
        for k in range(per_image):
            lc = k == 0
            questions.append({"id": qid, "date_added": 1.5, "img_id": 1000 + img, "people_id": 0,
                              "type": "LC" if lc else "presence",
                              "question": f"Which classes are in image {img}?" if lc else f"Is thing {k} present?",
                              "answers_ids": [qid], "active": True})
            answers.append({"id": qid, "date_added": 1.5, "question_id": qid, "people_id": 0,
                            "answer": "pastures, {x} and forests" if lc else ("yes" if (qid % 2) else "no"),
                            "active": True})
            qid += 1
    q, a = tmp_path / "q.json", tmp_path / "a.json"
    q.write_text(json.dumps({"questions": questions}))
    a.write_text(json.dumps({"answers": answers}))
    return q, a


def test_xben_converter_balances_images_and_is_deterministic(tmp_path):
    q, a = _xben_fixture(tmp_path)
    out1, out2 = tmp_path / "o1.json", tmp_path / "o2.json"
    for out in (out1, out2):
        r = _run("convert_rsvqa.py", "--dataset", "xben", "--questions", q, "--answers", a, "--output", out,
                 "--max-samples", 8)
        assert r.returncode == 0, r.stderr
    recs = json.loads(out1.read_text())
    assert recs == json.loads(out2.read_text())
    assert len(recs) == 8
    per_image = {}
    for rec in recs:
        per_image[rec["image"]] = per_image.get(rec["image"], 0) + 1
        assert rec["gsd"] == 10.0 and rec["source"] == "rsvqa_xben"
        assert rec["image"].startswith("RSVQAxBEN/Images/1") and rec["image"].endswith(".tif")
        human, gpt = rec["conversations"]
        assert human["value"].startswith("<image>\n") and human["value"].count("<image>") == 1
        if rec["question_type"] == "presence":
            assert gpt["value"] in ("yes", "no")
    # every image is used once before any image is used twice
    assert len(per_image) == 6 and sorted(per_image.values()) == [1, 1, 1, 1, 2, 2]


def test_xben_converter_streams_across_chunk_boundaries(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    from convert_rsvqa import iter_json_array

    q, _ = _xben_fixture(tmp_path)
    expected = json.loads(q.read_text())["questions"]
    for chunk in (7, 64, 1 << 20):
        assert list(iter_json_array(str(q), "questions", chunk_size=chunk)) == expected


def test_geollava_prepare_injects_gsd_and_fixes_placeholders(tmp_path):
    mc = "pick one\nThe answer is:"
    raw = [
        {"id": 1, "image": ["ft3_synthetic/FAIR1M2.0/train/a.jpg"],
         "conversations": [{"from": "human", "value": "<image>\n" + mc}, {"from": "gpt", "value": "A"}]},
        {"id": 2, "image": ["ft3_synthetic/loveda/test/b.jpg"],
         "conversations": [{"from": "human", "value": "<image>\n" + mc}, {"from": "gpt", "value": "B"}]},
        {"id": 3, "image": ["HRSCD-4/x-changing1.jpg", "HRSCD-4/x-changing2.jpg"],
         "conversations": [{"from": "human", "value": "<image>\n" + mc}, {"from": "gpt", "value": "C"}]},
        {"id": 4, "image": ["DOTA-3/p-1.jpg"],
         "conversations": [{"from": "human", "value": "<image>\n" + mc}, {"from": "gpt", "value": "D"}]},
        {"id": 5, "image": ["HRSCD-2006-2/y.jpg"],
         "conversations": [{"from": "human", "value": "<image>\n" + mc}, {"from": "gpt", "value": "A"}]},
        {"id": 6, "image": ["mystery/z.jpg"],
         "conversations": [{"from": "human", "value": "<image>\n" + mc}, {"from": "gpt", "value": "A"}]},
    ]
    src, out = tmp_path / "raw.json", tmp_path / "out.json"
    src.write_text(json.dumps(raw))
    r = _run("prepare_geollava8k.py", "--input", src, "--output", out)
    assert r.returncode == 0, r.stderr
    recs = {x["id"]: x for x in json.loads(out.read_text())}
    assert recs[1]["gsd"] == [0.3, 0.8] and recs[1]["source"] == "FAIR1M2.0"
    assert recs[1]["image"] == ["GeoLLaVA-8K/ft3_synthetic/FAIR1M2.0/train/a.jpg"]
    assert recs[2]["gsd"] == 0.3
    assert recs[3]["gsd"] == 0.5 and recs[3]["conversations"][0]["value"].count("<image>") == 2
    assert recs[4]["gsd"] == [0.1, 4.5] and recs[5]["source"] == "HRSCD"
    assert recs[6]["gsd"] == -1 and recs[6]["source"] == "unknown"

    # idempotent on its own output
    out2 = tmp_path / "out2.json"
    assert _run("prepare_geollava8k.py", "--input", out, "--output", out2).returncode == 0
    assert json.loads(out2.read_text()) == json.loads(out.read_text())


def test_check_data_flags_bad_records(tmp_path):
    good = {"image": "a.png", "gsd": 10.0,
            "conversations": [{"from": "human", "value": "<image>\nq"}, {"from": "gpt", "value": "a"}]}
    bad = {"image": ["a.png", "b.png"], "gsd": 0.5,
           "conversations": [{"from": "human", "value": "<image>\nq"}, {"from": "gpt", "value": "a"}]}
    for name, anns, code in (("good", [good], 0), ("bad", [good, bad], 1)):
        ann = tmp_path / f"{name}.json"
        ann.write_text(json.dumps(anns))
        cfg = tmp_path / f"{name}_cfg.json"
        cfg.write_text(json.dumps([{"annotation_path": str(ann), "data_path": str(tmp_path), "source": "t"}]))
        r = _run("check_data.py", cfg)
        assert r.returncode == code, r.stdout + r.stderr


class _Tok:
    ids = {"<|im_start|>": 1, "<|im_end|>": 2, "assistant": 3}

    def convert_tokens_to_ids(self, t):
        return self.ids[t]


def test_only_assistant_turns_are_supervised():
    # <s>user \n q "assistant"(as a word in the question) </s> \n <s>assistant \n A1 A2 </s> \n  (x2 turns)
    ids = torch.tensor([1, 9, 8, 50, 3, 2, 8, 1, 3, 8, 60, 61, 2, 8, 1, 9, 8, 51, 2, 8, 1, 3, 8, 62, 2, 8])
    labels = supervise_assistant_turns(ids, _Tok())
    kept = [(i, int(v)) for i, v in enumerate(labels) if v != -100]
    assert kept == [(10, 60), (11, 61), (12, 2), (13, 8), (23, 62), (24, 2), (25, 8)]


def test_build_messages_checks_image_slots():
    ann = {"image": ["a.png", "b.png"],
           "conversations": [{"from": "human", "value": "<image>\n<image>\nwhat changed?"},
                             {"from": "gpt", "value": "a road"}]}
    msgs = build_messages(ann)
    assert [c["type"] for c in msgs[0]["content"]] == ["image", "image", "text"]
    assert msgs[1] == {"role": "assistant", "content": [{"type": "text", "text": "a road"}]}
    ann["image"] = ["a.png"]
    try:
        build_messages(ann)
        raise AssertionError("expected a ValueError")
    except ValueError:
        pass


def test_collator_pads_and_carries_gsd():
    items = [
        {"input_ids": torch.tensor([5, 6, 7]), "labels": torch.tensor([-100, 6, 7]), "gsd_lo": 10.0, "gsd_hi": 10.0,
         "image_counts": 1, "source_ids": 0, "pixel_values": torch.zeros(4, 8), "image_grid_thw": torch.tensor([[1, 2, 2]])},
        {"input_ids": torch.tensor([5, 6]), "labels": torch.tensor([-100, 6]), "gsd_lo": 0.3, "gsd_hi": 0.8,
         "image_counts": 2, "source_ids": 1, "pixel_values": torch.zeros(12, 8),
         "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 4]])},
    ]
    b = GSDVQACollator(pad_token_id=0)(items)
    assert b["input_ids"].tolist() == [[5, 6, 7], [5, 6, 0]]
    assert b["labels"].tolist() == [[-100, 6, 7], [-100, 6, -100]]
    assert b["attention_mask"].tolist() == [[True, True, True], [True, True, False]]
    assert b["pixel_values"].shape == (16, 8) and b["image_grid_thw"].shape == (3, 3)
    assert b["image_counts"].tolist() == [1, 2]
    assert torch.allclose(b["gsd_lo"], torch.tensor([10.0, 0.3])) and torch.allclose(b["gsd_hi"], torch.tensor([10.0, 0.8]))


def test_fit_pixels_shares_the_budget():
    from PIL import Image

    img = Image.new("RGB", (4000, 2000))
    small = fit_pixels(img, 1_000_000)
    assert small.size[0] * small.size[1] <= 1_000_000
    assert abs(small.size[0] / small.size[1] - 2.0) < 0.01
    assert fit_pixels(img, 10_000_000) is img


def test_rsvqa_presets_keep_every_question_and_merge_splits(tmp_path):
    q, a = _xben_fixture(tmp_path)  # same release format as LR / HR
    # a second "split" file with one more image
    q2, a2 = tmp_path / "q2.json", tmp_path / "a2.json"
    q2.write_text(json.dumps({"questions": [
        {"id": 900, "img_id": 77, "type": "count", "question": "How many roads?", "answers_ids": [900], "active": True},
        {"id": 901, "img_id": 77, "type": "count", "question": "ignored", "answers_ids": [901], "active": False}]}))
    a2.write_text(json.dumps({"answers": [
        {"id": 900, "question_id": 900, "answer": "3", "active": True}]}))
    out = tmp_path / "hr.json"
    r = _run("convert_rsvqa.py", "--dataset", "hr", "--questions", q, q2, "--answers", a, a2, "--output", out)
    assert r.returncode == 0, r.stderr
    recs = json.loads(out.read_text())
    assert len(recs) == 6 * 5 + 1
    last = recs[-1]
    assert last["id"] == "rsvqa_hr/900" and last["image"] == "RSVQA_HR/Data/77.tif"
    assert last["gsd"] == 0.15 and last["source"] == "rsvqa_hr"
    assert last["conversations"][1]["value"] == "3"
    assert all(x["conversations"][0]["value"].endswith("single word or phrase.") for x in recs)

    out = tmp_path / "lr.json"
    assert _run("convert_rsvqa.py", "--dataset", "lr", "--questions", q, "--answers", a, "--output", out).returncode == 0
    rec = json.loads(out.read_text())[0]
    assert rec["gsd"] == 10.0 and rec["image"].startswith("RSVQA_LR/Images_LR/")


def test_index_image_sizes_and_cost_estimates(tmp_path):
    from PIL import Image

    (tmp_path / "img").mkdir()
    Image.new("RGB", (640, 320)).save(tmp_path / "img" / "a.jpg")
    Image.new("RGB", (120, 120)).save(tmp_path / "img" / "b.png")
    ann = tmp_path / "ann.json"
    conv = [{"from": "human", "value": "<image>\nq"}, {"from": "gpt", "value": "a"}]
    ann.write_text(json.dumps([{"image": "img/a.jpg", "conversations": conv, "gsd": 0.5},
                               {"image": ["img/b.png"], "conversations": conv, "gsd": 10.0},
                               {"image": "img/missing.jpg", "conversations": conv, "gsd": 1.0}]))
    out = tmp_path / "sizes.json"
    r = _run("index_image_sizes.py", "--annotations", ann, "--image-root", tmp_path, "--output", out)
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text()) == {"img/a.jpg": [640, 320], "img/b.png": [120, 120]}


def test_jpeg_draft_decode_never_goes_below_the_budget(tmp_path):
    from PIL import Image

    from scaleearth.data.dataset import load_rgb

    path = tmp_path / "big.jpg"
    Image.new("RGB", (4000, 3000), (10, 120, 200)).save(path)
    full = load_rgb(str(path))
    assert full.size == (4000, 3000)
    small = load_rgb(str(path), max_pixels=1_000_000)  # an 1/2 DCT scale still covers the budget
    assert small.size == (2000, 1500) and small.mode == "RGB"
    assert load_rgb(str(path), max_pixels=20_000_000).size == (4000, 3000)
