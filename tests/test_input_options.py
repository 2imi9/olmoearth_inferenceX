"""A map read from a file that holds more than the map: one band of several (--band, --confidence-band),
probabilities stored as integers (--score-max), and a mask of the pixels to keep (--mask, --mask-band). Each reading
must equal the plain map it stands for, be recorded in the sample's sidecar only when given, and be read again by
estimate, certify and sample --extend. Built from .npy arrays except the last two tests."""
import csv
import json
import shlex

import numpy as np
import pytest

from oe_inferencex import cli

H = W = 64


def _files(tmp_path, seed=0):
    """A binary probability map p, the same as 0-255 bytes, a stack of [p, noise, coverage] whose third band is 0 on
    the left quarter, and a truth that differs from the map more often where the map is less sure."""
    rng = np.random.default_rng(seed)
    logit = rng.normal(0, 2.0, (H, W))
    logit[:, W // 2:] *= 3                                          # an unsure half and a sure half
    p = 1 / (1 + np.exp(-logit))
    byte = np.rint(p * 255).astype(np.uint8)
    cover = np.ones((H, W))
    cover[:, : W // 4] = 0
    np.save(tmp_path / "p.npy", p)
    np.save(tmp_path / "byte.npy", byte)
    np.save(tmp_path / "byte_float.npy", byte.astype(np.float32) / np.float32(255))
    np.save(tmp_path / "stack.npy", np.stack([p, rng.random((H, W)), cover]))
    np.save(tmp_path / "byte_stack.npy", np.stack([byte, (cover * 7).astype(np.uint8)]))
    np.save(tmp_path / "cover.npy", cover)
    np.save(tmp_path / "p_masked.npy", np.where(cover > 0, p, np.nan))
    cls = (p > 0.5).astype(int)
    flip = rng.random((H, W)) < (0.5 - np.abs(p - 0.5)) * 0.8
    np.save(tmp_path / "truth.npy", np.where(flip, 1 - cls, cls))
    return p, byte, cover


def _run(command, capsys):
    try:
        cli.main(shlex.split(command))
    except SystemExit as e:
        if e.code not in (0, None):
            return "EXIT " + str(e)
    return capsys.readouterr().out


def _review(d, b="05"):
    return [(r["window_row"], r["window_col"], r["confidence"]) for r in csv.DictReader(open(f"{d}/review_set_{b}pct.csv"))]


def _label(path, truth, patch=4):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        i, j = int(r["window_row"]), int(r["window_col"])
        ref = int(np.bincount(truth[i * patch:(i + 1) * patch, j * patch:(j + 1) * patch].ravel()).argmax())
        r["wrong"] = int(ref != int(r["map_class"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_each_reading_equals_the_plain_map_it_stands_for(tmp_path, monkeypatch, capsys):
    """--band 1 of the stack is p; --score-max 255 of the bytes is bytes / 255; --mask leaves out the left quarter, as
    NaN there does."""
    _files(tmp_path)
    monkeypatch.chdir(tmp_path)
    for name, cmd in (("p", "p.npy"), ("band", "stack.npy --band 1"), ("bf", "byte_float.npy"),
                      ("bytes", "byte.npy --score-max 255"), ("pm", "p_masked.npy"),
                      ("mask", "p.npy --mask cover.npy"), ("maskband", "p.npy --mask stack.npy --mask-band 3")):
        assert "EXIT" not in _run(f"assess {cmd} --out {name}", capsys), name
    assert _review("band") == _review("p")
    assert _review("bytes") == _review("bf")
    assert _review("mask") == _review("pm") == _review("maskband")
    s = json.load(open("mask/assessment.json"))
    assert s["n_windows"] == 256 - 64 and s["inputs"]["mask"].endswith("cover.npy")
    assert "mask" not in json.load(open("p/assessment.json"))["inputs"]     # nothing recorded when not given
    said = _run("assess byte.npy --out raw", capsys)
    assert "which is not a probability map" in said and "--score-max V" in said


def test_a_product_in_one_file_reads_as_its_two_layers(tmp_path, monkeypatch, capsys):
    """A class band and a confidence band in one file, read with --band and --confidence-band, rank as the two
    files do."""
    rng = np.random.default_rng(3)
    classes = rng.integers(0, 4, (H, W)).astype(np.int16)
    conf = rng.random((H, W))
    np.save(tmp_path / "classes.npy", classes)
    np.save(tmp_path / "conf.npy", conf)
    np.save(tmp_path / "product.npy", np.stack([classes.astype(np.float64), conf]))
    monkeypatch.chdir(tmp_path)
    assert "EXIT" not in _run("assess classes.npy --confidence conf.npy --out two", capsys)
    assert "EXIT" not in _run("assess product.npy --band 1 --confidence product.npy --confidence-band 2 --out one",
                              capsys)
    assert _review("one") == _review("two")
    said = _run("assess product.npy --confidence product.npy --out x", capsys)
    assert "pick one band of a multi-band file with --band" in said


def test_the_labelled_route_reads_the_map_again_as_it_was_drawn(tmp_path, monkeypatch, capsys):
    """sample records the options; certify reads the map again with them, and says so when the mask has moved; a
    sample drawn without them records none."""
    _files(tmp_path)
    truth = np.load(tmp_path / "truth.npy")
    monkeypatch.chdir(tmp_path)
    opts = "--band 1 --score-max 255 --mask byte_stack.npy --mask-band 2"
    printed = _run(f"sample byte_stack.npy {opts} --design random --budget 80 --out s.csv", capsys)
    assert "EXIT" not in printed
    side = json.load(open("s.json"))
    assert side["band"] == 1 and side["score_max"] == 255 and side["mask_band"] == 2
    assert side["mask"].endswith("byte_stack.npy") and side["n_population"] == 256 - 64
    _label("s.csv", truth)
    assert _run("estimate s.csv", capsys).startswith("error rate ")
    assert "EXIT" not in _run("certify s.csv --alpha 0.2", capsys)
    plain = _run("sample byte_float.npy --design random --budget 80 --out t.csv", capsys)
    assert "EXIT" not in plain
    t = json.load(open("t.json"))
    assert not {"band", "score_max", "confidence_band", "mask", "mask_band"} & set(t)
    np.save(tmp_path / "mask_only.npy", np.load(tmp_path / "byte_stack.npy")[1])
    printed = _run("sample byte.npy --score-max 255 --mask mask_only.npy --design random --budget 80 --out u.csv",
                   capsys)
    assert "EXIT" not in printed
    _label("u.csv", truth)
    (tmp_path / "mask_only.npy").rename(tmp_path / "moved.npy")
    said = _run("certify u.csv --alpha 0.2", capsys)
    assert "EXIT" in said and "the mask the sample was drawn with is needed again" in said


def test_extend_reads_the_map_the_same_way(tmp_path, monkeypatch, capsys):
    """A sequential sample's printed extension carries the options; an extension without them is refused by name."""
    _files(tmp_path)
    monkeypatch.chdir(tmp_path)
    printed = _run("sample stack.npy --band 1 --mask cover.npy --design sequential --anchor 0.3 --seed 7 --budget 60 "
                   "--out s.csv", capsys)
    assert "EXIT" not in printed and "--band 1" in printed and "--mask " in printed
    said = _run("sample stack.npy --design sequential --seed 7 --budget 90 --extend s.csv --out s.csv", capsys)
    assert "EXIT" in said and "--band, --mask differ" in said
    assert "EXIT" not in _run("sample stack.npy --band 1 --mask cover.npy --design sequential --seed 7 --budget 90 "
                              "--extend s.csv --out s.csv", capsys)
    assert len(list(csv.DictReader(open("s.csv")))) == 90


def test_plan_prints_the_sample_command_with_the_options(tmp_path, monkeypatch, capsys):
    _files(tmp_path)
    monkeypatch.chdir(tmp_path)
    printed = _run("plan byte.npy --score-max 255 --mask cover.npy --width 0.1", capsys)
    assert "EXIT" not in printed and "--score-max 255 --mask cover.npy" in printed


@pytest.mark.parametrize("command, said", [
    ("assess stack.npy --band 0 --out x", "--band counts bands from 1"),
    ("assess stack.npy --band 4 --out x", "band 4 asked for; the array has 3 band(s)"),
    ("assess p.npy --band 2 --out x", "band 2 asked for; the array has 1 band(s)"),
    ("assess p.npy --confidence-band 2 --out x", "--confidence-band picks a band of the --confidence file"),
    ("assess p.npy --mask-band 2 --out x", "--mask-band picks a band of the --mask file"),
    ("assess byte.npy --score-max 0 --out x", "--score-max is the stored value that stands for probability 1"),
    ("assess byte.npy --score-max 255 --logits --out x", "logits are not probabilities"),
    ("assess byte.npy --score-max 100 --out x", "which is not a probability map"),
    ("assess p.npy --mask stack.npy --out x", "has 3 bands; name the one to read with --mask-band"),
    ("assess p.npy --mask small.npy --out x", "has shape (8, 8); the map is (64, 64)"),
    ("assess p.npy --mask zeros.npy --out x", "no valid pixel of the map is inside --mask"),
    ("sample stack.npy --band 1 --seed-from-map --budget 50 --out x.csv", "a certificate reads the map as it is stored"),
    ("sample p.npy --other p.npy --mask cover.npy --budget 50 --out x.csv", "--other reads two class maps"),
    ("plan --windows 200 --band 1 --width 0.1", "--windows does not read"),
])
def test_refusals(tmp_path, monkeypatch, capsys, command, said):
    _files(tmp_path)
    np.save(tmp_path / "small.npy", np.ones((8, 8)))
    np.save(tmp_path / "zeros.npy", np.zeros((H, W)))
    monkeypatch.chdir(tmp_path)
    out = _run(command, capsys)
    assert out.startswith("EXIT") and said in out, out


def test_a_certificate_refuses_a_sample_read_with_the_options(tmp_path, monkeypatch, capsys):
    """sample refuses --seed-from-map with them; a sidecar given one by hand is refused by certificate too. On the
    quick-start map with test_certificate's draw, which certifies a zone, so the refusal is the one reached."""
    pytest.importorskip("rasterio")
    import importlib.util
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("quickstart_map", os.path.join(root, "examples", "quickstart_map.py"))
    qs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qs)
    monkeypatch.chdir(tmp_path)
    qs.write_maps()
    assert "EXIT" not in _run("sample scores.tif --design random --budget 315 --target 0.5 --seed-from-map "
                              "--alpha 0.05 --out s.csv", capsys)
    qs.label("s.csv")
    assert "EXIT" not in _run("certify s.csv --alpha 0.05", capsys)
    zone = json.load(open("s_zone.json"))
    assert zone.get("coverage") is not None or zone.get("certified_share_of_map")
    side = json.load(open("s.json"))
    side["band"] = 1
    json.dump(side, open("s.json", "w"))
    said = _run("certificate s_zone.json --date 2024-06-01 --out cert", capsys)
    assert "EXIT" in said and "drawn reading the map with --band" in said


def test_a_geotiff_band_reads_alone(tmp_path, monkeypatch, capsys):
    """On a GeoTIFF, --band reads that band with the file's grid, as the band written alone reads."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    p, _, cover = _files(tmp_path)
    profile = dict(driver="GTiff", height=H, width=W, dtype="float32", crs="EPSG:32633",
                   transform=from_origin(500000, 4000000, 10, 10))
    with rasterio.open(tmp_path / "stack.tif", "w", count=2, **profile) as dst:
        dst.write(np.stack([p, cover]).astype(np.float32))
    with rasterio.open(tmp_path / "p.tif", "w", count=1, **profile) as dst:
        dst.write(p.astype(np.float32), 1)
    monkeypatch.chdir(tmp_path)
    assert "EXIT" not in _run("assess p.tif --mask stack.tif --mask-band 2 --out one", capsys)
    assert "EXIT" not in _run("assess stack.tif --band 1 --mask stack.tif --mask-band 2 --out two", capsys)
    assert _review("one") == _review("two")
    assert json.load(open("two/assessment.json"))["n_windows"] == 256 - 64


def test_the_mask_on_a_product_and_in_scale(tmp_path, monkeypatch, capsys):
    """--mask on the product route leaves the masked windows out; scale reads --band, --score-max and --mask as assess
    does, and records them."""
    p, _, _ = _files(tmp_path)
    rng = np.random.default_rng(5)
    np.save(tmp_path / "classes.npy", rng.integers(0, 3, (H, W)).astype(np.int16))
    np.save(tmp_path / "conf.npy", rng.random((H, W)))
    monkeypatch.chdir(tmp_path)
    assert "EXIT" not in _run("assess classes.npy --confidence conf.npy --mask cover.npy --out pm", capsys)
    assert json.load(open("pm/assessment.json"))["n_windows"] == 256 - 64
    assert "EXIT" not in _run("scale byte_stack.npy --band 1 --score-max 255 --mask cover.npy --out opts.json", capsys)
    np.save(tmp_path / "bf_masked.npy", np.where(np.load(tmp_path / "cover.npy") > 0,
                                                 np.load(tmp_path / "byte_float.npy"), np.nan).astype(np.float32))
    assert "EXIT" not in _run("scale bf_masked.npy --out bf.json", capsys)
    a, b = json.load(open("opts.json")), json.load(open("bf.json"))
    assert a["per_patch"] == b["per_patch"]
    assert a["inputs"]["band"] == 1 and a["inputs"]["score_max"] == 255 and a["inputs"]["mask"].endswith("cover.npy")
    assert "band" not in b["inputs"]


def test_certify_does_not_write_over_the_mask(tmp_path, monkeypatch, capsys):
    """The sample's mask is an input certify reads again; its zone mask may not replace it."""
    _files(tmp_path)
    truth = np.load(tmp_path / "truth.npy")
    monkeypatch.chdir(tmp_path)
    assert "EXIT" not in _run("sample p.npy --mask cover.npy --design random --budget 80 --out s.csv", capsys)
    _label("s.csv", truth)
    said = _run("certify s.csv --alpha 0.2 --out cover.json", capsys)
    assert "EXIT" in said and "would overwrite the input" in said and "cover.npy" in said
    assert np.array_equal(np.load(tmp_path / "cover.npy"), np.load(tmp_path / "stack.npy")[2])


def test_a_geotiff_band_takes_the_file_no_data_and_a_mask_must_share_the_grid(tmp_path, monkeypatch, capsys):
    """A byte GeoTIFF tagged no-data 0: --band 1 leaves a stored 0 out, --nodata -1 keeps it. A mask of the right shape
    on a shifted grid is refused."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    _, byte, cover = _files(tmp_path)
    byte = np.clip(byte, 1, 255).astype(np.uint8)       # no stored 0 but the block below
    byte[:8, :8] = 0                                                 # four windows of a stored probability 0
    profile = dict(driver="GTiff", height=H, width=W, dtype="uint8", crs="EPSG:32633", nodata=0,
                   transform=from_origin(500000, 4000000, 10, 10))
    with rasterio.open(tmp_path / "change.tif", "w", count=2, **profile) as dst:
        dst.write(np.stack([byte, np.ones((H, W), np.uint8)]))
    shifted = dict(profile, transform=from_origin(500640, 4000000, 10, 10), count=1)
    with rasterio.open(tmp_path / "shifted.tif", "w", **shifted) as dst:
        dst.write(np.ones((H, W), np.uint8), 1)
    monkeypatch.chdir(tmp_path)
    assert "EXIT" not in _run("assess change.tif --band 1 --score-max 255 --out tagged", capsys)
    assert "EXIT" not in _run("assess change.tif --band 1 --score-max 255 --nodata -1 --out kept", capsys)
    assert json.load(open("tagged/assessment.json"))["n_windows"] == 256 - 4
    assert json.load(open("kept/assessment.json"))["n_windows"] == 256
    said = _run("assess change.tif --band 1 --score-max 255 --mask shifted.tif --out x", capsys)
    assert "EXIT" in said and "is not on the first map's grid" in said
