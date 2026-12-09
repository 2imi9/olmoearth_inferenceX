"""How a map is read from a file that holds more than the map: one band of several, probabilities stored as integers,
and a mask of the pixels to keep. A sample's sidecar records these options only when they were given, so a sample drawn
without them reads, and is checked, as before."""
import math

import numpy as np

from oe_inferencex.common.maps import _check_scores
from oe_inferencex.common.output import _num_arg, _where
from oe_inferencex.common.raster import _same_grid, read_raster

INPUT_KEYS = ("band", "score_max", "confidence_band", "mask", "mask_band")
INPUT_FLAGS = {k: "--" + k.replace("_", "-") for k in INPUT_KEYS}


def _input_parser_args(p):
    p.add_argument("--band", type=int, default=None, metavar="N",
                   help="read band N (counted from 1) of the map file and no other: the class band of a multi-band "
                        "product, or the one probability band of a binary map. The file's no-data value then applies "
                        "to that band alone (pass --nodata with a value it never holds, such as -1, to keep a stored "
                        "0). Default: every band")
    p.add_argument("--score-max", type=float, default=None, metavar="V",
                   help="the map stores probabilities as numbers from 0 to V (255 for a byte map, 10000 for some "
                        "products); they are divided by V before anything is read from them")
    p.add_argument("--confidence-band", type=int, default=None, metavar="N",
                   help="with --confidence: read band N (counted from 1) of that file; it may be the map's own file")
    p.add_argument("--mask", default=None, metavar="RASTER",
                   help="a raster on the map's grid: pixels where it is 0 or no-data are left out as no-data, and "
                        "every statement is about the rest (a product's coverage band, a land mask). It may be the "
                        "map's own file, with --mask-band")
    p.add_argument("--mask-band", type=int, default=None, metavar="N",
                   help="with --mask: the band of that file to read (needed when it has several)")


def _input_opts(args, command):
    """The input options given, checked together: {key: value} for each one set, none for a plain map."""
    opts = {k: getattr(args, k, None) for k in INPUT_KEYS}
    opts = {k: v for k, v in opts.items() if v is not None}
    for k in ("band", "confidence_band", "mask_band"):
        if k in opts and opts[k] < 1:
            raise SystemExit(f"{command}: {INPUT_FLAGS[k]} counts bands from 1, got {opts[k]}")
    if "confidence_band" in opts and not getattr(args, "confidence", None):
        raise SystemExit(f"{command}: --confidence-band picks a band of the --confidence file; give --confidence")
    if "mask_band" in opts and "mask" not in opts:
        raise SystemExit(f"{command}: --mask-band picks a band of the --mask file; give --mask")
    if "score_max" in opts:
        v = float(opts["score_max"])
        if not (math.isfinite(v) and v > 0):
            raise SystemExit(f"{command}: --score-max is the stored value that stands for probability 1, a positive "
                             f"number; got {v:g}")
        if getattr(args, "logits", False):
            raise SystemExit(f"{command}: --score-max rescales stored probabilities; logits are not probabilities")
        if getattr(args, "confidence", None):
            raise SystemExit(f"{command}: with --confidence the map is a class map, which --score-max does not apply "
                             "to; the band is ranked as it is stored, so it needs no rescaling")
    return opts


def _apply_mask(valid, shape, geo, opts, command):
    """`valid` without the pixels --mask leaves out (0 or no-data there); unchanged without --mask."""
    path = opts.get("mask")
    if path is None:
        return valid
    m, m_valid, geo_m = read_raster(path, None, band=opts.get("mask_band"))
    if m.ndim != 2:
        raise SystemExit(f"{command}: --mask {path} has {m.shape[0]} bands; name the one to read with --mask-band")
    if m.shape != tuple(shape):
        raise SystemExit(f"{command}: --mask {path} has shape {m.shape}; the map is {tuple(shape)}")
    _same_grid(geo, geo_m, path)
    kept = valid & m_valid & (m != 0)
    if not kept.any():
        raise SystemExit(f"{command}: no valid pixel of the map is inside --mask {path} (non-zero there)")
    return kept


def _read_scores(path, nodata, logits, opts, command):
    """A map of scores as every command reads it: the band chosen, divided by --score-max, the mask applied, then
    checked (probabilities in [0, 1], not a class map). Returns (scores, valid, geo)."""
    scores, valid, geo = read_raster(path, nodata, band=opts.get("band"))
    if opts.get("score_max") is not None:
        scores = scores.astype(np.float32) / np.float32(opts["score_max"])
    valid = _apply_mask(valid, scores.shape[-2:], geo, opts, command)
    _check_scores(scores, valid, logits, path)
    return scores, valid, geo


def _input_side(opts):
    """The options as a sidecar or result records them: the mask's path as _where gives it."""
    return {k: (_where(v) if k == "mask" else v) for k, v in opts.items()}


def _side_opts(side):
    """The options a sidecar records, as the readers take them; {} for a sample drawn without them."""
    return {k: side[k] for k in INPUT_KEYS if side.get(k) is not None}


def _input_argv(opts):
    """The options as a printed command gives them."""
    argv = []
    for k in INPUT_KEYS:
        if opts.get(k) is not None:
            argv += [INPUT_FLAGS[k], _num_arg(opts[k]) if k == "score_max" else str(opts[k])]
    return argv
