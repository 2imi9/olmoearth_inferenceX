# Usage

This page describes the inputs the package accepts, the `oe-inferencex` commands and the Python functions behind
them. The evidence for each method is in the research record's
[Findings](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/Findings.md) and, per experiment, in its
[Comparisons](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md).

## Installation

```bash
pip install olmoearth-inferencex            # the package; no torch
pip install "olmoearth-inferencex[geo]"     # with GeoTIFF input and output
```

The package requires Python 3.11 to 3.13. Without the `geo` extra, which brings rasterio, the commands read and write `.npy` arrays.

The input-condition layer below (`--condition`, `condition=`) and the MCP server (`oe-inferencex mcp`, the `mcp`
extra) are new in 1.4.0.

## Quick start

Every command below runs on 1.17.2. `scores.tif` is a map of per-class probabilities; add `--logits` for logits.

```bash
pip install "olmoearth-inferencex[geo]"
oe-inferencex demo                                   # a real map shipped with the package; needs no data
oe-inferencex assess scores.tif --out audit          # which windows to check first; no labels
oe-inferencex sample scores.tif --budget 300 --design random --out to_label.csv
# fill the `wrong` column of to_label.csv with 1 or 0 on every row
oe-inferencex estimate to_label.csv                  # the error rate with a 95% interval
oe-inferencex certify to_label.csv --alpha 0.10      # the certified zone
```

`--design random` lets one set of labels serve both `estimate` and `certify`. Without it `sample` stratifies by
confidence, which `estimate` reads and `certify` refuses.

The sections below go command by command. In short: `assess` says which windows to check first; `sample --design
random` and `estimate` how wrong the map is; the same labels and `certify` which part can be trusted; `sample --design
class` and `estimate --per-class` each class's accuracy and area; `sample --seed-from-map --alpha A`, `certify`,
`certificate` and `verify` a certified part someone else can check; `sample --other` and `estimate` which of two maps is
more accurate; and `plan` how many labels each needs. `certify` can return nothing, and says so;
[certify](#certify) gives the labels a level needs. The worked example below shows the lines these commands print on
a test map, and `examples/quickstart_map.py` writes that map and fills in its labels. Each command is described under
[Command line](#command-line).

### A worked example

The steps below run on a test map. Download the script that writes it:

```bash
curl -O https://raw.githubusercontent.com/2imi9/olmoearth_inferenceX/main/examples/quickstart_map.py
python quickstart_map.py
```

It writes three files. `scores.tif` is a synthetic four-class probability map of 256 x 256
pixels. Of its windows, 7.3% are wrong. `other.tif` is a second map of the same scene.
`truth.tif` holds the class that is really there. The lines below were printed on these files,
so you can run each command and compare. Without the package installed,
`uv run --with "olmoearth-inferencex[geo]" python quickstart_map.py` writes the same files.

**1. Which parts to check first.** No labels are needed. Add `--logits` if the scores are
logits.

```console
$ oe-inferencex assess scores.tif --out audit
4096 windows of 4 px; review sets 1%: 41, 5%: 205, 10%: 410; boundary windows 40.0%
wrote audit/assessment.json, explanation.json, review_set_*.csv, suspicion, boundary
```

`audit/review_set_05pct.csv` lists the 5% review set, least confident first, with each
window's pixel and map coordinates. There is one such file for 1% and for 10%.
`explanation.json` gives the cues of each of those windows: whether it sits on a boundary
between two classes of the map, and whether it is among the least confident 20%.
`suspicion.tif` is the ranking as a raster.

**2. How wrong the map is.** This needs labels, and `sample` picks the windows. Here 300, as the
recorded experiments used. When the same labels will go to `certify` at α = 5%, draw about 400 on a large map: at 300
even a perfect large map certifies a zone only about half the time (0.66 on this map's 4096 windows,
`plan.zone_level_probability`).

```console
$ oe-inferencex sample scores.tif --budget 300 --design random --out to_label.csv
300 windows to label of 4096 valid (random design); wrote to_label.csv and its .json. Fill the `wrong` column with 1 or 0 per window, or ? where a window cannot be judged (keep its row), then run: oe-inferencex estimate to_label.csv
warning: probability input: confidence ties where probabilities saturate. For two classes, logits avoid the ties; for more than two, keep the probabilities (exp76)
```

The warning is printed for every probability map. This one has four classes, so keep the
probabilities (see [Inputs](#inputs)).

Open `to_label.csv`. For each row, look at the window in imagery or on the ground. Set `wrong`
to 1 if `map_class` is not what is there, otherwise to 0, or `?` where it cannot be judged. To label
blind, hide the `map_class`, `confidence`, `stratum` and `condition` columns, write the class you see in
`reference_class`, and set `wrong` where the two differ. A random sample's rows come in the draw's random order; the
stratified designs write them stratum by stratum, so their order shows how sure the map was (confidence,
proportional), each window's input condition (condition) or its map class (class): show the reviewer a shuffled copy
and copy each label back to its row by `index`, never by position.
Fill every row, keep the row order,
and keep `to_label.json` beside the CSV. On the test map,
`python quickstart_map.py --label to_label.csv` does this from `truth.tif`.

```console
$ oe-inferencex estimate to_label.csv
error rate 7.0%, 95% interval 4.5% to 10.4% (half-width 2.9 points), from 300 labelled windows of 4096; exact hypergeometric interval (simple random sample of a finite map)
wrote to_label_estimate.json
```

`sample` does not write a `reference_class` column. Add one holding the class that is really
in each window, and `--per-class` gives each class's accuracy. The script adds it on the test
map.

**3. Which part can be trusted.** The same labels give a **certified zone**: the most confident
share of the map whose error rate is at most the level `--alpha`. The statement may be wrong for
at most 10% of the samples that could have been drawn (`--delta`).

```console
$ oe-inferencex certify to_label.csv --alpha 0.05
the 90% most confident windows (3686 of 4096, confidence margin >= 0.6661) are wrong at most 5% of the time; this statement fails on at most 10% of samples like this one (prefix rule; the exact upper bound on the zone's error rate at that level is 2.4%). Outside the zone nothing is certified.
prefix rule: fixed-sequence testing, valid on any map whatever the shape of its error rate; it stops at the first zone it cannot certify, so it certifies little when the most confident windows hold many errors, where the bonferroni rule can certify more; choose the rule before reading the labels, since running the other rule after seeing this zone is a second test
note: delta is the share of all samples, those that certify nothing included, on which a statement like this is wrong. Among the samples that do certify a zone, the share wrong can be larger, most of all when a zone's true error rate is just above alpha: there a zone is rarely certified, and when it is, it is often wrong. A certified zone is not a 1 - delta chance of being right.
wrote to_label_zone.json and the window mask to_label_zone.npy
```

In these lines `confidence margin` is the window's confidence (for this probability map, the
window mean of the top class probability), and `prefix rule` is the default test. `certify` can return nothing: with `--alpha 0.01` the same labels gave `no zone certified`.
It needs a sample drawn with `--design random`. Without that option `sample` stratifies by
confidence, which `estimate` reads and `certify` refuses.

**Two maps of one area**, on the same grid:

```console
$ oe-inferencex compare scores.tif other.tif --out diff
507 of 4096 windows differ (12.38%); on a boundary of a 2.6x as often as the agreeing windows
wrote diff/comparison.json, differing_windows.csv, disagreement
```

The second figure says that the differing windows sit on a class boundary of the first map
2.6 times as often as the agreeing windows. `compare` does not say which map is right there.
With a raster of labels it does: add `--labels truth.tif`. With labels on a few of the differing windows
instead, `sample scores.tif --other other.tif` and then `estimate` say which map is more accurate
([Which map is more accurate](#sample-and-estimate)).

## Inputs

A map is a GeoTIFF or `.npy` array of the scores a model's classification head produces before the argmax: `(H, W)`
probabilities or logits for a binary task, `(C, H, W)` per class otherwise. For a binary task logits are preferred,
because probabilities tie where they saturate; pass `--logits` (`is_logit=True` in Python). For a map of more than
two classes, pass probabilities to the command line: with `--logits` it ranks by the logit margin, and the package
warns that one minus the top probability ranks errors better ([exp76](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#which-confidence-which-statistic-which-aggregator-exp76));
in Python, `form="top1"` reads logits that way. Other maps are accepted with restrictions.

| Map | Accepted by |
|---|---|
| Hard class map with an exported confidence band, as published products ship them (LCMAP's `lcpri` with `lcpconf`) | `assess`, `sample`, `estimate` and `certify` with `--confidence BAND` (`assess_classmap` in Python). The band must rise with confidence; negate an uncertainty band first. `--confidence-range LOW HIGH` leaves out band values outside it, such as codes; without it the package cannot tell codes from confidences. The band ranks only the pixels it separates. `sample` then defaults to the random design, since the confidence design needs a top-1 probability |
| Hard class map alone | `compare`, and `sample`, `estimate` and `plan` with `--other` (which of two maps is more accurate); without a confidence there is no ranking, so no review set and no error rate of one map |
| Binary score in [0, 1] decided at 0.5, such as an OlmoEarth Studio `per_pixel_regression` output of a two-class task | Everything a binary probability map is, passed as one: windows are ranked by distance from 0.5, which needs no calibration, and a design-based estimate stays valid, since the score only allocates the labels. The score is not a probability of error, and no recorded experiment grades this case |
| Continuous map, such as a regression output | `compare`, and `sample` and `plan` with `--other`, at a cut-off named with `--threshold`; no recorded experiment grades this case. It has no margin, so no review set or error rate. The package cannot tell it from logits: passed with `--logits` it is ranked by its size, and from 1.14.1 a one-band map read as logits whose values all lie in [0, 1], or none below 0 (or none above), to rounding, carries a warning (on the terminal, in the JSON and through the MCP server) |

For a published product, pass the class map as the map and its confidence band with `--confidence`:

```bash
oe-inferencex assess lcpri_2018.tif --confidence lcpconf_2018.tif --confidence-range 1 100 --out audit
oe-inferencex sample lcpri_2018.tif --confidence lcpconf_2018.tif --confidence-range 1 100 --budget 300 --out to_label.csv
oe-inferencex certify to_label.csv --alpha 0.10      # after the reviewer has filled `wrong`
```

The range matters. LCMAP writes provenance codes from 151 into `lcpconf`; read as confidences they would rank above
every real one and sit at the top of any certified zone, where they are wrong more often than the rest
([exp93](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#the-certified-zone-on-a-published-product-exp93): 29.1% against 17.7%). Without
`--confidence-range` the whole band is read and a note says so. With it, the pixels outside are left out of the
population, so every rate and zone is about the rest: `estimate` and `certify` say how many were left out. The window's
class is the majority of its pixels' classes and its confidence the mean of the band over them, as for scores;
`estimate` and `certify` read both layers again from the paths the sample's sidecar records (`--confidence` there
points to a band that has moved). `--nodata` applies to the class map; the band's no-data is its own file's. On LCMAP,
300 random labels rarely certify a zone at a useful alpha (exp93: none on 87% of draws at half the error rate); a
larger sample, its budget chosen before any labelling, or `estimate` alone, may be the useful step.

**A map inside a larger file.** Some products keep several layers in one file, store probabilities as integers, or
mark no-data in another band. `assess`, `sample`, `plan` and `scale` take five options for this. A sample's sidecar
records them, `certify`, `estimate --per-class` and `--also-accept` read the map again with them, and `sample --extend`
refuses an extension that reads the map differently:

- `--band N` reads band N of the map file alone (counted from 1): the class band of a multi-band product, or the one
  probability band of a binary map. The file's no-data value then applies to that band alone, as it would to the band
  written to a file of its own: in a byte file tagged no-data 0, a probability stored as 0 is left out. Pass
  `--nodata` with a value the band never holds, such as `--nodata -1`, to keep those pixels.
- `--score-max V` divides the stored values by V, for probabilities kept as integers from 0 to V (255 for a byte map).
  Without it such a map is refused, since its values run above 1.
- `--confidence-band N` reads band N of the `--confidence` file, which may be the map's own file.
- `--mask RASTER` leaves out the pixels where that raster is 0 or no-data, and every statement is about the rest.
  `--mask-band N` picks its band; it may be the map's own file. The sidecar records where the mask is; if it moves,
  put it back there before `certify` or `estimate --per-class`.

```bash
# band 1 holds a change probability stored as 0 to 255; band 2 is 0 where the product has no data
oe-inferencex sample change.tif --band 1 --score-max 255 --mask change.tif --mask-band 2 --budget 300 --out to_label.csv
```

A certificate reads the map as it is stored, so `sample --seed-from-map` and `--other` refuse these options: write the
map, its band and the mask as one-band GeoTIFFs first. The package reads a band whole into memory, so cut a store that
covers a continent (a Zarr array, a large mosaic) to the area first, with `gdal_translate -projwin` or, for a
multidimensional store, `gdalmdimtranslate -subset`, and pass the GeoTIFF.

The package works on square windows of `--patch` pixels (default 4). A window's confidence is the mean over its valid
pixels of each pixel's confidence, and its class the majority class of its pixels; a window less than half valid is
left out. A pixel's confidence is its top class probability for class probabilities, the gap between its two highest
logits with `--logits` (with `form="top1"` in Python, the log of its top probability), and for a two-class map the
distance of the probability from 0.5, or the absolute logit. The experiments graded a close relative: the margin
between the two highest class probabilities of the window's mean probabilities. exp76 compares the forms. No-data comes from the raster's no-data value, from NaN, from `--nodata` or, since 1.17.2, from a GeoTIFF's mask (an
internal mask, a .msk file, or the alpha band of a two-band raster, which is then read as the mask, not as a band; a
raster of more bands reads an alpha band as data, since GDAL marks the 4th band of a 4-band 8-bit GeoTIFF alpha by
default). A certificate needs the mask inside the file or as a no-data value, since it carries no .msk file.

**The input condition.** Without a layer `assess` ranks every window with every other. Where part
of a map was predicted from an input combination the model was not trained on, such as radar alone under cloud for a
model trained on radar plus optical, the model can be confidently wrong there. On PASTIS such a probe of OlmoEarth Base
was 73.6% wrong, and 59.8% of its errors were at least as confident as the typical correct window with full input,
against 6.0% with full input. A probe trained on radar alone was 28.4% wrong and ranked its errors with an AUROC of
0.79, against 0.83 with full input; 3.9% of its errors reached the same threshold, which is set by the probe trained
on both. OlmoEarth Large's share rose only from 5.7% to 12.8-13.8%
([exp88](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#when-a-modality-is-missing-does-the-confidence-fall-with-the-accuracy-exp88)). If a
model can run with an input missing, compare confidence only between windows read from the same inputs, unless the
model was trained on that input combination. That exception was tested only for a separate probe trained on the
remaining input, not for one model trained with modality dropout. Even a model trained on each input can be wrong more often under one
input than under another (28.3% against 19.7% on a half-cloudy PASTIS map), so the error rate is worth estimating per
condition either way. A map
that records each pixel's input condition can pass it as `--condition` (`condition=` in Python), and each condition is
then also ranked on its own, among windows read from the same inputs. The layer is one integer band on the map's grid,
such as a cloud flag, the modalities present, a sensor id or an acquisition group. A negative value, NaN or the
raster's no-data records none. `--condition-names 0=clear 1=cloudy` names the values; the default name is the value
itself, and "unrecorded" is reserved. A window takes the condition held by most of its pixels that have a prediction
and a recorded condition. A tie, or no such pixel, makes it "unrecorded", and those windows form one more condition,
listed last. A layer with more than 64 values, or with values that are not integers, is refused: bin a continuous
layer, such as cloud fraction, first. A user who wants "any cloud makes the window cloudy" encodes that in the layer.
Fix the layer before labelling: a layer drawn around known errors makes every statement wrong. Do not assume that a
map read from optical input alone needs no layer. Unless its pipeline masked cloud as no-data before predicting, the
model predicted over the cloud, and there it can be confidently wrong. Pass the cloud flag as the layer.

The package refuses what it cannot rank, in Python as on the command line. Probability input outside [0, 1] raises
an error rather than being cut at 0.5 and scored. A review set whose cut-off falls inside a run of equal scores (a
hard mask, a quantized band, a constant map) carries `tied_at_cutoff` and a warning, since the order among the tied
windows is raster position. Without labels, the package does not report how wrong a map is; that requires a labelled
sample (`sample`, then `estimate` or `certify`).

## From an OlmoEarth model run with rslearn

An OlmoEarth model is run with rslearn: materialize the dataset's windows, then

```bash
rslearn model predict --config model.yaml       # the model config, with an RslearnWriter callback
```

run with the fine-tuned weights (pass `--ckpt_path`, or let the config's `management_dir` restore the best
checkpoint; otherwise the model predicts with its initial weights and its probabilities look plausible with no error),
writes each window's prediction into the dataset's output layer and marks it `completed`. `from-olmoearth` reads
that dataset and writes the files `assess` reads. It needs the `geo` extra (rasterio), and neither torch nor
rslearn. `olmoearth_run` runs rslearn and writes the same layout, so a dataset it left is read the same way. A
checkpoint run again under newer libraries may not give its earlier map: Ai2's FT-AWF v1, run under rslearn 0.1.17
with newer olmoearth_pretrain and torch, changed class at 14 of the 259 points of its earlier run, for a cause not
found ([exp111](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-blind-transfer-test-of-the-awf-fine-tunes-at-fresh-timesync-plots-exp111)).
Before comparing a new run with an older map, check the new run at points whose output is known.

```bash
oe-inferencex from-olmoearth path/to/dataset --out run --conditions
```

It reads every window in `windows/<group>/<name>/` whose output layer (`--layer`, default `output`) is marked
`completed`, and lists every other window in `run/olmoearth_output.json` with the reason. A segmentation output
becomes `scores_<EPSG>.tif`, one per CRS: the windows' probability bands pasted onto one grid, NaN where no window
predicted. A pixel whose bands are all 0, the fill rslearn leaves where no crop predicted, or all the raster's
no-data value, is NaN too. Two windows
that cover one pixel must agree there, or the read is refused. A per-window classification
(`layers/output/data.geojson`) becomes `window_probs.npy`, one column per window, with `window_probs.csv` naming each
column; `assess --patch 1` reads it, and its boundary column means nothing there. The command prints the `assess`
command that reads what it wrote. NaN is always read as no-data, so the command needs no `--nodata`.

**Probabilities.** By default rslearn's SegmentationTask writes one band of argmax class ids, and no published
OlmoEarth project changes that. A class map has no confidence to rank, so `from-olmoearth` refuses it and says how to
get probabilities. In `model.yaml`, set `output_probs: true` in the segmentation task's `init_args` and leave
`prob_scales` unset, since it rescales the probabilities so that they no longer sum to 1 (such a layer is refused too).
Then rerun `rslearn model predict --config model.yaml`. A config that sets
`output_layer_name_skip_inference_if_exists` (OlmoEarth's project configs do) skips every window whose layer of that
name is completed, so the rerun writes nothing: before it, remove the old output layer from each window, or write to
a new layer (the `RslearnWriter`'s `output_layer`, read with `--layer`) and unset the option or point it at that layer.

```yaml
          segment:                                    # data.init_args.task.init_args.tasks
            class_path: rslearn.train.tasks.segmentation.SegmentationTask
            init_args:
              output_probs: true                      # no prob_scales
```

The writer gives the output the dtype of the output layer's first band set. A float32 output layer, as AWF's
`dataset.json` declares, needs nothing more: the writer writes as many bands as the model outputs into the same
`layers/output/output/geotiff.tif`, whatever the layer's band list says. AWF's decoder
emits 10 channels; the tenth is the label fill value, never a training target. Only an integer output layer (uint8,
for instance) truncates the probabilities to 0 and 1: make its `dtype` float32 in the dataset's config, or give the
`RslearnWriter` a `layer_config` with one float32 band set of one band per channel, named without underscores, under
a new layer name read with `--layer`:

```yaml
    - class_path: rslearn.train.prediction_writer.RslearnWriter   # trainer.callbacks
      init_args:
        output_layer: probs
        layer_config:
          type: raster
          band_sets:
            - dtype: float32
              bands: [p0, p1, p2]                     # one per class
```

A rerun whose band names differ writes its band set beside the old one in `layers/<layer>/`, not over it; such a
window is skipped, so remove the old band-set directory first.

A per-window classification needs `prob_property: "probs"` in its task, as Forest Loss Driver sets;
`--prob-property` names another property. The class the task wrote is read too (`--class-property`, or the one other
property) and recorded beside the argmax in `window_probs.csv`; `assess` grades the argmax, so a run whose written
class is not the argmax (a two-class task with `positive_class_threshold` other than 0.5) is refused.

**Large areas.** The scores of one CRS are held in memory as one grid, up to 4 GiB. A run larger than that is read in
parts: `--window` takes shell patterns of window ids (`group/name`, e.g. `'default/*_12_*'`), and each part goes to
its own `--out`. `--group` reads whole window groups. For one error rate of a map in several rasters, one per CRS or
per part, see [One map in several rasters](#one-map-in-several-rasters).

**The condition layer.** With `--conditions`, `condition_<EPSG>.tif` lies on the scores' grid. Each pixel's code says,
for each input layer, in how many of the run's timesteps a scene covered the pixel: all, at least half, fewer, or
none. A timestep missing from a window counts as not covering it. Where every item group of a layer holds an SCL band,
the code also says in how many of the covered timesteps SCL marks cloud, shadow or cirrus: none, fewer than half, or
at least half. The input layers are those `config.json` gives a data source, or `--inputs`.
`run/olmoearth_conditions.json` holds each code's name, the rule, and the `--condition-names` argument the printed
command passes. OlmoEarth masks a
timestep missing from a whole window, but reads an uncovered or clouded pixel of a present timestep as valid input;
those are the conditions the layer records, so that `assess` ranks each of them on its own
([The input condition](#inputs)). The layer does not see what SCL does not flag (haze, smoke, snow), a scene from
another season than its period, or anything about the model. No published project stores SCL, so without it the
layer records coverage alone.

## From precomputed embeddings (OlmoEarth v1.3)

Ai2's [OlmoEarth v1.3 embeddings](https://source.coop/olmoearth/olmoearth-v1-3-embeddings) give one 128-dimensional
vector per 10 m pixel per year. A map made from them is a classifier fitted on labelled points and applied to an area.
Neither the embeddings nor their [report](https://allenai.org/papers/olmoearth-v1-3) carry a confidence, so the
scores this package reads are the classifier's probabilities.

- **Fit a classifier that writes probabilities.** Logistic regression is among the best readouts in the report's
  Table 1 and writes them directly. A kNN vote share takes only k + 1 values (21 for the report's kNN-20), so most
  windows tie and the ranking is coarse. Ridge regression writes scores, not probabilities.
- **The points the classifier was fitted on cannot say how accurate the map is.** They are not a random sample of
  the map, and the classifier has seen them. Draw a fresh sample with `sample` and label that.

`from-embeddings` does both steps for one area: it reads the box from Ai2's store on Source Cooperative (anonymous,
no account), fits logistic regression on your points and writes the class probabilities as a GeoTIFF on the store's
grid, with a sidecar naming each band's class. It needs the `embeddings` extra.

```bash
pip install "olmoearth-inferencex[geo,embeddings]"
oe-inferencex from-embeddings --points points.csv --bbox 14.95 44.95 15.05 45.05 --year 2025 --out scores.tif
oe-inferencex assess scores.tif --out audit
```

`points.csv` has the columns `lon`, `lat` and `class`. The box is west, south, east, north in degrees and must lie in
one UTM zone; it is limited to about a 10 km square at 10 m (`--max-pixels` raises the limit, and memory grows with
it). `--dims 64` reads half the data. Points outside the box or on a pixel with no embedding are left out and counted.
`--store` reads another store laid out the same way (a group per UTM zone, `proj:code`, `spatial:transform`,
`geoemb:quantization`), an s3:// URL or a local directory.

To use another classifier, read and dequantize the area as the
[dataset's README](https://source.coop/olmoearth/olmoearth-v1-3-embeddings) shows, then:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# v: (128, H, W) float, dequantized; NaN where the store has no data
# rows, cols, classes: the labelled pixels in the area, classes as ids 0 to C - 1, every one present
X = v[:, rows, cols].T
clf = LogisticRegression(max_iter=2000).fit(X, classes)

flat = v.reshape(v.shape[0], -1).T
ok = ~np.isnan(flat).any(1)
probs = np.full((len(clf.classes_), flat.shape[0]), np.nan, dtype=np.float32)
probs[:, ok] = clf.predict_proba(flat[ok]).T
np.save("scores.npy", probs.reshape(len(clf.classes_), *v.shape[1:]))
```

```bash
oe-inferencex assess scores.npy --out audit                                        # where to look first
oe-inferencex sample scores.npy --budget 300 --design random --out to_label.csv    # then fill `wrong`
oe-inferencex estimate to_label.csv                                                # how wrong the map is
```

NaN is read as no-data. To keep the map's coordinates, write `probs` as a GeoTIFF in the zone's CRS instead
(`proj:code` and `spatial:transform` in the zone's attributes).

Two preregistered experiments grade this route. In [exp112](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-map-made-from-olmoearth-v13-embeddings-at-lcmaps-probability-sample-exp112), logistic regression on the 2018 v1.3 embeddings of
1,000 random plots of LCMAP's reference sample was checked at 11,000 others. The map erred on 11.7% of them, its top
probability ranked those errors at AUROC 0.876 (the least confident 10% held 41.6% of them), and the interval, the
certified zone and the which-map route kept their guarantees. The fit points there were a random sample of the same
population, the favourable case.

In [exp113](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#train-on-five-territories-map-the-sixth-planteur-leave-one-island-out-with-three-embeddings-exp113)
the fit was carried to another area. It was fitted on other territories of Ai2's PLANTEUR crop-type benchmark and
applied to a held-out one, five times. The ranking held in all five (AUROC 0.74 to 0.88), and the labelled routes kept
their guarantees. But in three of them the map called nearly everything the majority class, so there the ranking
mostly found the crop land it missed. Reweighting the two worst (Guyane and Réunion) by the true class shares
did not repair them, and a label-free estimate of the shares was not to be trusted there ([exp114](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#prior-shift-or-feature-shift-splitting-exp113s-transfer-failure-with-bayes-rule-exp114)).
When a fit is carried to a new area, check its error rate and its per-class
accuracy with random labels before trusting its classes. A fit on a few points in one area, applied to that area, is
not graded. The 2018
vectors ran smaller than the dataset README says (median norm 3.08 against 3.4); carrying a fit across years is
untested, so fit and apply on one year.
The report also says that 2025, most of 2024 and small parts of 2019 and 2023 were computed before a fix for a faint seam
every 20.48 km; whether a classifier map errs more along those lines is not measured.

## Command line

`oe-inferencex <command> --help` lists each command's options. Outputs are JSON summaries, CSV tables of windows with
pixel and map coordinates, and rasters on the window grid (GeoTIFF for a GeoTIFF input, `.npy` otherwise). Each result
file (assessment.json, comparison.json, a sample's sidecar, and the JSON that estimate, certify, decide, plan and grade write)
ends with `written_by`: the package, its installed version and the command (from 1.14.1), so a result can be traced to
the release that wrote it; a file from an earlier release is read as before.

### demo

`oe-inferencex demo` assesses the expert-annotated Dynamic World tile shipped with the package and prints the share
of its errors each review budget contains. It writes `review_set.png`, the `assess` files (`audit/`) and the tile
(`sample_probabilities.npy`, `sample_truth.npy`) to `oe_inferencex_demo/`. `--made-up` uses a synthetic map.

### assess

`assess` ranks the windows of one map by the model's confidence, least confident first, and writes the review set at
each budget with the cues behind each window. On the demo tile:

```console
$ oe-inferencex assess oe_inferencex_demo/sample_probabilities.npy --patch 1 --out audit
16380 windows of 1 px; review sets 1%: 164, 5%: 819, 10%: 1638; boundary windows 36.8%
wrote audit/assessment.json, explanation.json, review_set_*.csv, suspicion, boundary
```

| File | Content |
|---|---|
| `assessment.json` | Window count, confidence quantiles, boundary share, `warnings`; per budget, the review set and `tied_at_cutoff`; `scope`, what the whole-map order does not show |
| `review_set_05pct.csv` | One per budget (`--budgets`, default 0.01 0.05 0.10): rank, window, pixel and map coordinates, confidence, boundary; with `--condition`, the window's `condition` last |
| `explanation.json` | The cues of each review window, each cue's measured enrichment (`quotes`), the windows no cue explains |
| `suspicion.tif`, `boundary.tif` | The ranking score and the boundary indicator |
| `review_set_05pct_by_condition.csv` | With `--condition`, one per budget: each condition's own review set: `condition`, `rank_in_condition`, window, pixel and map coordinates, confidence, boundary |
| `condition.tif` | With `--condition`: each window's condition value, -1 where none is recorded |

```bash
oe-inferencex assess scores.tif --logits --out audit --condition cloud_flag.tif --condition-names 0=clear 1=cloudy
```

Without `--condition`, `assessment.json` differs from 1.3.1's only by `scope` and by two corrected warning texts, on a
multi-class logit map and on a probability map (see the changelog); nothing `assess` prints changes. `scope`
says that a window predicted from an input combination the model was not trained on can be confidently wrong and come
late in the order (exp88). With
`--condition`, `assessment.json` also records `inputs.condition` and `inputs.condition_names` and adds `conditions`:
the rule above, the counts of windows tied between condition values (`n_windows_split`) and with none
(`n_windows_no_code`), and `per_condition`, which gives each condition's share of the map, its confidence quantiles,
its class shares, its share of each whole-map review set and its own review sets. A condition's review set is the
whole map's order kept to that condition, at the same budget of that condition's windows. The class shares are
descriptive only; no experiment has tested whether a difference between conditions signals errors. One printed line
lists every condition, with its share of the map and of the 5% review set, or of the review set whose budget is
nearest 5%. With two or more conditions, `scope` says that the whole-map sets rank the conditions together and that
the ranking inside a condition read from inputs the model was not trained on can be weak: on PASTIS the margin's AUROC
for errors was 0.59 for a probe trained on radar plus optical and run on radar alone, against 0.83 on both inputs and
0.79 for a probe trained on radar alone (exp88). Which condition is more accurate needs labels.

`--order boundary_first` reviews the windows on a class boundary first, then the interior, each by confidence; the
[Recipe](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/method/recipe.md) states when to use it. `--reference labels.tif`, an integer class raster on the same grid,
adds `against_reference`: the error rate, the errors captured at each budget, the AURC beside the random and oracle
baselines, and the caveat that another product's map used as a reference can flatter boundary-type signals
([exp18](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#dense-flood-masks-sen1floods11-exp18)).

**What the order was graded against.** The rankings of errors quoted above (exp112, exp113, exp88) were graded on
labels from the source the model or probe was trained on. So was a map from Ai2's fine-tuned AWF land-cover model,
run with Ai2's deployment configuration, which ranked its errors at an AUROC of 0.85 at Ai2's expert-placed validation
points, labelled in the same campaign as its training points
([exp98](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-re-run-of-ai2s-ft-awf-deployment-graded-at-ai2s-own-points-exp98)).
The research record also graded confidence against references made apart from the training labels. The same
configuration, on 2017 imagery, ranked its errors at 0.64 at 271 plots of an independent random sample, under a
one-to-one legend crosswalk, below the preregistered 0.70; the record's own v1.2 fine-tune scored 0.81 at Ai2's points
and 0.64 at these plots
([exp99](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-transfer-test-ai2s-ft-awf-deployment-configuration-on-2017-imagery-graded-at-an-independent-random-sample-exp99),
[exp103](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-second-model-of-the-same-task-exp98s-and-exp99s-rules-on-a-v12-fine-tune-exp103)).
The record cannot separate the year, the place, the legend and the move from expert-placed points to a random sample
as the cause, and at 890 fresh plots more than 100 km from the AWF area the v1.2 fine-tune reached 0.73
([exp111](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-blind-transfer-test-of-the-awf-fine-tunes-at-fresh-timesync-plots-exp111)).
Three published products' own confidences ranked their errors at 0.72 to 0.79 against reference samples made by
others, though the record notes that LCMAP's training and NLCD's points are related
([exp94](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#five-more-reference-samples-three-continents-seven-years-exp94)).
Ai2's Forest Loss Driver ranked its disagreements with MapBiomas Alerta's analysts at 0.77, except its confident
confusions between agriculture and mining
([exp104](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-second-task-ai2s-forest-loss-driver-model-at-2026-mapbiomas-alerta-alerts-exp104)).
Before relying on the order against a reviewer independent of the training labels, check it with a few of that
reviewer's labels: a random sample and `certify`, or a sample by confidence band (`--design profile --profile-by
confidence:3`).

### boundary

Is the map worse at its class edges than inside its patches? `boundary` writes the band of pixels within a given
distance of another class, as a condition layer on the map's grid; `sample` with that layer labels the band and the
interior separately, and `estimate` gives each its own exact interval (the condition design, graded in exp88).

```bash
oe-inferencex boundary scores.tif --width-m 20 --out band.tif
oe-inferencex sample scores.tif --condition band.tif --condition-names 0=interior 1=boundary --budget 300 --out to_label.csv
oe-inferencex estimate to_label.csv                  # after the reviewer has filled `wrong`
```

The width is in metres (`--width-m`, from a GeoTIFF's pixel size in its CRS's unit converted to metres, on a
projected CRS with a north-up grid; a map with no CRS, a degree CRS or a rotated grid takes `--width-px`) or pixels
(`--width-px`). A
reasonable width is the coarser of the map's and the reference's resolution, since a reference drawn on a coarser grid
disagrees with the map along every edge whatever the model does. The command prints the share of the map in the band:
how much the edges weigh depends on how large the patches are against the pixel. Fields of 30 ha at 10 m put a few
percent of their pixels in a one-pixel band, smallholder plots of a third of a hectare most of theirs. Whether an edge
error matters is the user's call: a field-boundary map is judged at its edges, a land-cover map mostly inside. A window
split evenly between band and interior counts as the condition `unrecorded`, as for any layer. No recorded experiment
grades the band itself.

### scale

At which window size can each class be seen? A window's class is the majority of its pixels', so a class whose
features are small against the window (a road a pixel wide, a pond, a hedge) loses that majority as the window grows:
its pixels sit in windows called something else, and a sample of windows that size grades only the part of it that
still holds a majority. `scale` assesses the map at several window sizes and prints, for each, the number of windows,
the share that border a window of another class (assess's boundary windows) and the median confidence; and, for each
class, its survival: the share of the pixels the map calls that class that sit in a valid window called it (a pixel
outside the window grid, or in a window that is mostly no-data, sits in none). Survival is 1 at 1 px; the first size
where it falls below half is named, with how much of the class sits there in windows called another class and how
much in no valid window (outside the window grid of that size, which drops the ragged right and bottom edge, or in a
window that is mostly no-data); the pixels outside the grid are printed beside each size. It need not fall steadily: a
plurality can return at a larger size. A size with no
window at least half valid is kept, with every survival 0. The warnings assess gives (a probability map passed as
logits, a ragged edge, a reference with more classes than the map) are written to the JSON, and the logit warnings are
printed as `assess` prints them.

```bash
oe-inferencex scale scores.tif                                   # window sizes 1 2 4 8 16 px
oe-inferencex scale scores.tif --patches 2 4 8 --reference truth.tif --out profile.json
```

On a GeoTIFF in a projected CRS with a north-up grid each size is also given in metres (converted from the CRS's
unit). With `--reference`, a class raster on the map's
grid, each size adds its error rate, the share of the errors in a 5% review and each class's producer's accuracy
(classes the reference holds and the map never draws included): a census of the reference, so no interval, and only as
right as the reference. A class the reference draws as small as
the map does drops out of the reference's windows too, so the error rate does not show its loss; survival does. On a
synthetic map a road one pixel wide graded at 0% error at every size while its survival was 0.00 from 4 px
(tests/test_scale.py). A product's class map takes `--confidence` as in `assess`.

`scale` zooms out only: the finest window is the sensor's pixel, and a class too small for it needs finer imagery.
Survival describes where the map draws a class, not where the class is. Use it to choose the window size (`--patch`)
before drawing a sample: a guaranteed error rate holds for the size the sample was drawn and labelled at.

### compare

`compare` measures where two maps of the same area differ and, with labels, which map is right where they differ.

```bash
oe-inferencex compare a.tif b.tif --out diff --labels reference.tif --groups tiles.tif
```

It writes `comparison.json` (`disagreement_rate`, `per_group` for the ids in `--groups`, `where` for the boundary
cue's enrichment among the differing windows, `dates`, `notes`), `differing_windows.csv` and `disagreement.tif` (NaN
where nothing was compared). `--labels` adds `graded`, computed over the windows with a majority label: `which_side`,
how often each map matches the label where they differ, and `crosstab`, the errors of `a` that `b` corrects, those it
adds and those both make.

Class maps are read as integers, a single-band probability map is cut at `--threshold` (0.5 when omitted), and a
multi-band score map is argmaxed; a continuous map outside [0, 1] needs `--threshold`. The maps, `--labels` and
`--groups` must share one grid; another CRS, pixel size or origin is refused, not resampled, since resampling
changes a map's values and its windows: put the maps on one grid by a rule fixed before any label is read. Windows are
compared where both maps predicted. A
window whose pixels split evenly between two classes goes to the more confident pixels, or is left out and noted
when either map is a hard class map.

**Dates.** Where two maps of the same ground at the same time differ, at least one is wrong; across dates the
difference can be real change on the ground. `--date-a` and `--date-b` take a date `YYYY-MM-DD` or a period
`YYYY-MM-DD/YYYY-MM-DD` (a composite or an annual map), and `dates.reading` states what a difference can mean. When
the dates differ, grading is refused until `--labels-date` gives the labels' date, because a window that changed is
right in one map and wrong in the other whatever either model did; `graded.graded_against` then names the map the
labels match in time.

**Which map is more accurate, with few labels.** Where two maps of the same time give the same class, both are right
or both are wrong, so their accuracies differ only through the windows where they differ. Label a random sample of
those:

```bash
oe-inferencex sample a.tif --other b.tif --budget 100 --out pairs.csv
# the reviewer writes in `reference_class` the class seen in each window (or ? where it cannot be judged);
# hide class_a and class_b to label blind
oe-inferencex estimate pairs.csv
```

The rows come in the draw's random order, so hiding `class_a` and `class_b` is all that labelling blind needs here. With
two classes every window holds one map's claim of each class, and a reviewer who knows the design may lean one way on
hard windows; windows where the maps agree, mixed in and kept in a file `estimate` never reads, hide that. Neither
effect was measured.

`estimate` then says which map is more accurate and by how much, as a 95% interval on the difference in accuracy, a
minus b, over the windows compared: both maps predict them, and where either map is a class map, windows split evenly
between two classes are left out (with scores on both sides a tie goes to the more confident pixels). Each map's share of the differing windows that is right gets its exact interval at 97.5%,
and the difference of the two, scaled by the differing windows' share of the map, covers at least 95% by the union
bound; it is conservative. A window marked `?` is counted for each map both ways. The maps are read as `compare`
reads them (class maps, probability maps cut at `--threshold`, or per-class scores argmaxed), and the windows are the
ones `compare` counts as differing. It does not give either map's accuracy: where the maps agree they are both right
or both wrong, and how often needs a random sample of all windows (`sample --design random` on each map). `certify`
refuses this sample. Nor do these labels grade either map's confidence: every labelled window is one where the maps
differ, so no window where the maps agree, right or wrong, is ever drawn. To check a map's confidence against a reviewer, label a
random sample of that map and run `certify`, or sample it by confidence band (`--design profile --profile-by
confidence:3`).

The verdict names the more accurate of these two maps on this area and date, and does not rank the models or recipes
that made them: another training seed, area, date or library version can give a different answer. One map is one
training run and one prediction: on the record, reseeding a probe moved 0.2 to 0.6% of the windows (exp63, exp83),
another crop offset or backbone version 2 to 4% (exp57), and a checkpoint run under newer libraries changed class at 14
of 259 points (exp111).

Across dates the identity fails. The reviewer writes one class per window, seen at one date, and both maps are graded
against it: where the ground changed between the two dates (a harvest, a flood, a season), the map of the other date is
counted wrong, and a window where the maps agree can be right in one and wrong in the other. For maps of different
dates, sample each map at random on its own (`sample --design random` on its scores, or on a product's class map with
its confidence band), label each at its own map's date, and estimate each: two error rates whose intervals do not hold
jointly. `compare` with `--date-a` and `--date-b` says which case two maps are in, and from 1.14.1 the next steps of
`compare` (through the MCP server) and of `decide` follow the dates.

Which map it names (from 1.10.0): while the labels are at most a fifth of the differing windows, the exact sign test on
the labelled windows where one map is right, two-sided at 5%, printed with its p-value and counts; it names the less
accurate map at most 2.5% of the time. A window marked `?` counts against the map the test would name. The interval
is then the size of the difference: wider than the test, it can include 0 when the test names a map. Past a fifth,
and in a census, the interval names a map when it excludes 0. On nine product pairs at 100 labels the test named the
better map 0.10 to 0.15 more often than the interval on five, and less often past a quarter to two fifths of the
differing windows, since it ignores the finite population (exp107). The result's `verdict_rule` says which decided.

On the record's own maps (exp90: every pair of encoders run on the same units of each of the 24 tasks of Ai2's suite,
2,514 pairs, with the full truth, 400 draws per pair; not preregistered; the maps are linear probes, not map products),
100 labels on the differing windows named the right map on 60% of draws. The same 100 labels drawn from the whole map
named it on 13%, analysed on the differing windows they happened to hold. A third of the pairs (805) differed on 100
windows or fewer and were labelled in full; on the other 1,709 the rates were 43% against 11%, with median widths of
8.5 against 18.9 points. The coverage was at least 95% on every pair up to the draws' noise, and a wrong map was named
on at most 4% of a pair's draws. The maps differed on a median 21% of the windows.

### sample and estimate

`sample` selects the windows to label; `estimate` reads the labels back and reports the map's error rate with a 95%
interval.

```bash
oe-inferencex sample water_prob.tif --budget 300 --out to_label.csv
# the reviewer fills the `wrong` column with 1 or 0 for each window, or ? where it cannot be judged
oe-inferencex estimate to_label.csv
oe-inferencex estimate to_label.csv --per-class    # once a `reference_class` column is filled in as well
```

`sample` writes the CSV (`index`, window, pixel and map coordinates, `stratum`, `confidence`, `map_class`, an empty
`wrong`) and a sidecar `to_label.json` with the design, the scores' path and the grid. With `--condition`, a
`condition` column holding the condition's name follows `stratum`. `map_class` is the majority class of the window's
pixels. **The reviewer sets `wrong` to 1 when `map_class` is not what is on the ground, and to 0 otherwise**;
`estimate` grades that class, not the window's centre pixel. Where a window cannot be judged (cloud, a mixed window,
too little detail), the reviewer writes `?` and keeps the row. The recorded experiments used 300 windows
([exp78](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#how-wrong-is-this-map-what-a-reviewers-labels-buy-exp78)).

**What "exact" means.** An exact interval or test is decided in integer arithmetic wherever floating point could
err, up to 5 million windows. Above that floating point decides, with a relative error under 1e-6 at 1e8 windows and
1e-5 at 1e9, so an interval's end can move by one window.

**Windows marked `?`.** `estimate` bounds them both ways: the interval's lower end counts every `?` as right and its
upper end every `?` as wrong, and the estimate is the range between. The exact intervals move one way with the error
count, so the interval still covers at least 95% whatever made those windows hard to judge, even when the hard
windows are mostly the wrong ones (tests/test_unjudged.py checks this by exact enumeration against such an
adversary). Under the confidence and proportional designs the interval is then the sum of each stratum's exact
interval at 1 - 0.05/L, weighted by its share of the map, in place of the Wilson interval, which does not move one
way, and is much wider: under those designs most of the width comes from that switch, not from the `?` windows
themselves. With `--valid` ([below](#valid-interval)) those designs also get an interval that bounds `?` with no
such switch. The tiles design and `--per-class` refuse `?`. `certify` counts every `?` as wrong, which certifies less
and keeps the guarantee. Each `?` widens the result, so judging them is worth it where possible.

`estimate` and `certify` treat the labels as right. Their interval and zone describe agreement with the reviewer's
labels; if the reviewer marks correct windows wrong or misses errors, the true rate can fall outside them. Choose a
reviewer independent of the map: labels taken from the map's own training labels, or from the source they came
from, grade agreement with that source, not accuracy. A map can follow its training source closely where it is
sure and share that source's errors, so its interval, its certified zone and the ranking of its errors by
confidence can all look good against the source and not against an independent reference. No
experiment here measured how often reviewers err. If you can bound it, for example from windows a second reviewer
labelled again, pass the bounds:

```bash
oe-inferencex estimate to_label.csv --reviewer-false-alarm 0.05 --reviewer-miss 0.10
```

`--reviewer-false-alarm E0` is the most the reviewer marks wrong of the windows that are truly right, and
`--reviewer-miss E1` the most the reviewer marks right of the windows that are truly wrong. The labels then show the
rate p = θ(1 - e1) + (1 - θ)e0, so the true rate θ lies between (p - E0)/(1 - E0) and p/(1 - E1), and `estimate`
applies those two maps to its interval's ends. The bounds are sharp, proved in Lean in `lean/` of the
[v1.9.0 tree](https://github.com/2imi9/olmoearth_inferenceX/tree/v1.9.0/lean); tests/test_unjudged.py checks the
interval's coverage by exact enumeration against reviewers who err as much as the bounds allow. The bounds are yours:
they are not measured here, and if the reviewer errs more often the result does not hold. Per input condition they
must hold within each condition.

`certify` takes no reviewer error rate. Allowing for misses would mean testing at α(1 - E1), which holds only if the
reviewer misses at most E1 of the wrong windows inside every zone the test can certify. Those are the most confident
windows, where a model's confident errors sit and a reviewer may be fooled too, and a miss rate measured on the whole
map, such as one from a second review of a random sample, does not establish it: misses placed in the confident half
of a map made such a test certify a zone wrong 10% of the time at α = 5% on every draw (review of 2 October 2026). Labelling blind keeps the reviewer from anchoring on the map's
class, though how much that changes the labels was not measured either: hide the `map_class`, `confidence`,
`stratum` and `condition` columns from the reviewer, show the windows in a shuffled copy and copy each label back by
`index` (a sequential sample is labelled from the top row down in its own random order, not from a shuffled copy),
record the class seen in a `reference_class` column, and set `wrong` to 1 where it differs from `map_class`.

| `--design` | Draw | Interval in `estimate` |
|---|---|---|
| `confidence` (default without `--condition`) | Strata by confidence margin, budget allocated from the model's confidence | Wilson at the design's effective sample size, nominal; with `--valid`, also one valid at every sample size |
| `proportional` | The same strata, budget allocated by stratum size | The same |
| `random` | Simple random sample; required by `certify` without a condition | Exact hypergeometric; with `--condition`, also exact per condition, graded in exp88 |
| `tiles` | `--per-tile` windows (default 16) in each of a random set of tiles of `--tile` windows per side (default 16) | Ratio estimator over tiles, with the naive interval beside it |
| `condition` (default with `--condition`) | Strata by input condition, labels split equally | Exact per condition; whole map: the conditions' exact intervals at 1 − 0.05/L, weighted by share, at least 95% by construction; per class: not graded |
| `class` | Strata by the map's own class: each class at least `--min-per-class` (default 50, or all its windows), the rest in proportion to its size (Olofsson et al. 2014) | Exact per class; whole map as `condition`; with `--per-class`, each class's user's accuracy exact, and the class areas and producer's accuracies exact together at 95% ([below](#sampling-by-map-class)) |
| `audit` | `--per-class N` windows at random from each predicted class's confident zone (the top third of the map by default), in place of `--budget` | Exact hypergeometric per class, on that class's confident zone; no whole-map rate ([audit](#audit)) |
| `profile` | Strata are profiles fixed from the map before any label (`--profile-by`, `--min-windows`), labels split equally | Exact per profile; whole map as `condition`; `certify` calls each profile good, bad or undecided ([below](#sampling-by-profile)) |

**When the confidence design saves labels.** It puts labels where the model is unsure, which pays only when the
model's confidence ranks its errors as the reviewer judges them. Against a reference the map was not trained on, it
may not: the split then comes out near proportional, and the stratified interval, which pays for its strata, can be
wider than a random sample's of the same size. Against an independent reference, use `--design random` unless a
pilot sample there shows that the confidence separates the errors.

With `--valid`, every design but `tiles` and `audit` also gets an interval valid at every sample size, for the whole
map and, with `--per-class`, for each class ([below](#valid-interval)).

<a id="valid-interval"></a>**An interval valid at every sample size (`--valid`, 1.20.0).** The intervals above are
unchanged; `--valid` adds one beside them.

```bash
oe-inferencex estimate to_label.csv --valid
oe-inferencex estimate to_label.csv --valid --per-class
```

- **What it guarantees.** The whole-map error rate's interval covers the true rate at least 95% of the time, for every
  map and every number of labels, under the confidence, proportional, condition, class and profile designs and a
  random or sequential sample, the sequential one read as a random sample of the number labelled, fixed before the
  labels are read; no normal approximation enters it. A stratum labelled in full enters exactly. With one
  stratum labelled in part, the interval is that stratum's exact hypergeometric interval: under a random sample it is
  the exact interval `estimate` prints anyway, to the last bit. With two or more, it is the betting interval for a
  stratified sample drawn without replacement (the technical report's Theorem 1), the method `grade` uses
  (agency/stratified.py); its mixture of bets is fixed by the strata's sizes and label counts, never by the labels.
- **`?` and reviewer bounds.** A `?` counts right at the lower end and wrong at the upper end; each end is a one-sided
  bound on a fixed population, so the interval holds whichever windows are `?`, with no switch to another interval.
  `--reviewer-false-alarm` and `--reviewer-miss` map its ends as they map the others.
- **Per class** (`--valid --per-class`). Each class's user's accuracy is bounded over the windows the map calls the
  class in each stratum: given how many labels fall in each such part, they are a random sample of it, so the
  interval holds given those numbers and so always (exact where the class lies in one stratum labelled in part, as
  under the class design, where it is 1.19.0's interval to the last bit). The producer's accuracy takes two such
  intervals at 97.5% each (the box `grade` uses), the share an interval over the strata. Each holds at 95% on its own;
  they do not hold jointly, and a class whose share the map draws outside its own interval is flagged on that
  interval alone. Under a random sample and the class design, the joint intervals of the table printed without
  `--valid` stay beside them.
- **Its point.** Each valid interval carries its own point, the stratified estimate (post-stratified by the map's
  class for a user's accuracy), and holds it; where a part of a stratum the map calls a class holds no label, that
  part is bounded (0 at the lower end, all of it at the upper), and the point is a range.
- **What is printed.** The first line is the valid interval (`valid 95% interval`), the second the line printed
  without `--valid`, after `without --valid:`, then everything else as before and a note. With `--per-class`, each
  class has a line marked `valid` and below it the line printed without `--valid`.
- **The JSON.** It is the result without `--valid`, key for key, plus `valid_interval` (`estimate` or
  `estimate_range`, `low`, `high`, `half_width`, `guarantee: "valid"`, `form`: `census`, `exact`, `betting` or
  `union bound`, and `method`); with `--per-class`, `valid` in each class's row (`user_accuracy`,
  `producer_accuracy`, `reference_share`, each with its point, ends and form, and the share's `drawn`),
  `overall_accuracy_valid` and `per_class_valid_note`; with `--also-accept`, the second reading's `valid_interval`.
  `decide`, `certify` and the MCP server read the fields they read without `--valid`.
- **What it costs.** On the demo tile (16,380 windows; aicr job 1554014) it was 1.72 and 1.64 times as wide as the
  confidence design's Wilson interval at 300 and 1,000 labels. That interval is nominal: in the research record it
  covered 91.3% at 100 labels on a 200-window map (exp105), 92.7% near a census (300 of 306 labelled) and at least 93%
  on the other graded cells (exp78). Under the class design at 1,000 labels it was 0.60 times as wide as the union
  bound the design prints without `--valid`: narrower, and still valid. Coverage and widths across the record's maps
  are not yet measured. It averages exactly over the orders of each stratum's labels; on one core the whole map took
  under 0.3 s and `--per-class` about a second at 1,000 labels (0.4 s at 300). A stratum of about 90,000 labels or
  more is too large for that average; this is decided from the
  label counts before any label is read, and the whole map then takes the union bound over the strata (`form: "union bound"`), a per-class interval
  none (`not_computed`).
- **Refused.** `--design tiles` (labels taken tile by tile are not a random sample of windows), and samples drawn with
  `--other` or `--design audit`, which have intervals of their own.
- tests/test_estimate_valid.py checks the coverage by exact enumeration over every population of small maps, `?`
  against any choice of the windows marked, per class over windows of four kinds, with negative controls, and that
  the output without `--valid` is the golden one.

The tile design matches how reviewers often label, and its intervals can under-cover. On six of exp78's seven tasks
the naive interval covered the true rate 51 to 78% of the time at a nominal 95%. The corrected interval, as `--design tiles`
ships it, covered 94.5% to 95.4% on five tasks and fell short on Sen1Floods11 (84.3%) and MADOS (68.5%), where a tenth
of the tiles hold most of the errors
([exp78](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#how-wrong-is-this-map-what-a-reviewers-labels-buy-exp78)). The warning `estimate`
prints for a tiles sample quotes these numbers since 1.4.0; 1.3.1's quoted exp78's own design (an exact 18 tiles and a
normal quantile). If labelling has not started, draw single windows rather than tiles. If only the whole-map rate is needed, `--design random` gives the
exact interval and is the design `certify` needs.

<a id="sampling-by-map-class"></a>**Sampling by map class.** The agencies' standard design (Olofsson et al. 2014,
section 5.1.3) stratifies by the map's own class, so that a rare class gets enough labels for its user's accuracy:

```bash
oe-inferencex sample scores.tif --design class --budget 600 --out to_label.csv          # --min-per-class 50 by default
oe-inferencex estimate to_label.csv --per-class     # with `reference_class` filled in
oe-inferencex certify to_label.csv --alpha 0.10      # a zone per map class
```

Every class gets `--min-per-class` labels, or all its windows if it has fewer; the rest of the budget goes to the
classes in proportion to their size. Each class's labels are a simple random sample of it, so its error rate and user's
accuracy have exact hypergeometric intervals, and the whole-map error rate takes the union bound over the classes, as
the condition design's does. `--per-class` adds each class's area (its share of the map by the reference) and
producer's accuracy with exact intervals that hold together at 95%: the count of each reference class in each stratum
has an exact interval at 1 − 0.05/(L·S), L classes and S strata not labelled in full, and the areas and producer's
accuracies are bounded by those counts (a union bound; tests/test_class_design.py checks the coverage by exact
computation over the stratified draw, with a negative control). They are wide where many classes are thin, and the
points beside them are Olofsson's stratified estimates. `certify` gives a zone in each class, with delta split over the
classes tested, as for input conditions. `--condition-names` names the classes; the class design takes no condition
layer. Its rows run class by class, and the `map_class`, `condition` and `stratum` columns all name the map's class: to
label blind, hide those three and show the windows in a shuffled order, then write each label on its own row, keeping
the CSV's row order (the order is part of the draw that `verify` checks). On 269 of the record's fully labelled maps (exp116), every class's user's accuracy covered at its level
for 2,401 of 2,402 classes and the areas with the producer's accuracies held together on every map; for all 1,148
classes under 5% of their map, the interval was narrower than a random sample's of the same size, a median 0.61 of
its width.

**Sampling by input condition.** A map with a condition layer is sampled, estimated and certified
per condition:

```bash
oe-inferencex sample scores.tif --logits --budget 300 --out to_label.csv --condition cloud_flag.tif --condition-names 0=clear 1=cloudy
oe-inferencex estimate to_label.csv                  # the whole map and each condition
oe-inferencex certify to_label.csv --alpha 0.05      # a zone per condition
```

`sample --condition` fixes each window's condition when the sample is drawn and records it in the sidecar
(`condition`, with the names, sizes and labels per condition, and `condition_grid`); `estimate` and `certify` read it
from there and never read the raster again, and a row whose `condition` was edited is refused. The `condition` design
gives every condition the same number of labels: a condition too small for an equal share is labelled in full, and the
others share the rest. The split never reads the model's confidence, which can overstate the accuracy of a condition
read from inputs the model was not trained on: it did on PASTIS for a probe trained on radar plus optical and run on
radar alone, though not on CropHarvest China 6 (exp88). An allocation from it could then starve that condition. `--design random --condition` draws the same windows as without a
layer and only records each window's condition; each condition's count is then left to chance. The `confidence`,
`proportional` and `tiles` designs refuse a layer, and `--design condition` refuses to run without one. The printed
line gives the labels per condition and, for two or more, the labels each needs before `certify` can say anything
about it.

<a id="sampling-by-profile"></a>**Sampling by profile.** The profile design (1.20.0) splits the map into at most 12
profiles fixed from the map alone, before any label, and labels each at random, so that `certify` can say which parts
of the map are good, which bad and which it cannot tell (localized certification, [below](#certify)):

```bash
oe-inferencex sample scores.tif --logits --design profile --profile-by confidence:3,condition,class \
    --condition cloud_flag.tif --condition-names 0=clear 1=cloudy --budget 900 --out to_label.csv
oe-inferencex certify to_label.csv --alpha 0.05      # good, bad or undecided per profile
oe-inferencex estimate to_label.csv                  # each profile's error rate, and the whole map's
```

`--profile-by` names the fields, comma-separated, in any order: `confidence:Q` (Q bands of the window confidence, 2 to
5; the band edges are quantiles of the valid windows' confidence, and a window tied at an edge goes to the band above),
`condition` (the input condition, as `--condition` gives it; it needs the layer, and the layer is read only with this
field), `class` (the class the map gives the window) and `grid:G` (the window's block of a G by G grid, 2 to 4). Each
combination that occurs is a cell; every cell with fewer than `--min-windows` windows (100 by default) is folded into
one profile named `other`, placed last. More than 12 profiles after folding is refused: use fewer fields or bands, or
raise `--min-windows`. A profile is named by its fields, such as `confidence 1/3, condition cloudy, class 4` (band 1
is the least confident). Labels are split equally, as under the condition design: a profile too small for an equal
share is labelled in full. Banding by confidence is safe here, since each band is judged on its own labels. "Profile"
here is not `scale`'s profile. The sidecar records the design as `condition` with `condition.by: "profile"`, its
strata the profiles, and adds `profile`: the fields (with the band edges, and the layer's path, digest and names),
`min_windows`, the rule, every cell with its windows and its profile, and the profiles. `estimate` and `certify` read
the profiles from there and never rebuild them. The rows run profile by profile, and the `stratum`, `condition`,
`confidence` and `map_class` columns show each window's profile: to label blind, hide them and show the windows in a
shuffled order, keeping the CSV's row order. `estimate` reads a profile sample as a condition sample and words its
strata as profiles. `--seed-from-map`, `--target` and the sequential options are refused with this design.

`estimate` writes `to_label_estimate.json` (`estimate`, `low`, `high`, `half_width`, `method`, and `effective_n`
under the confidence and proportional designs; with `--valid`, `valid_interval` beside them). It refuses a blank
`wrong`, a `wrong` other than 0 or 1, and rows other than those the design drew. Without a condition the JSON gains `scope`: a whole-map rate can hide a part read
from other inputs. On a PASTIS map with half its tiles read without the optical input by a probe trained on radar plus
optical, that part's error rate was 74.1% and the rest's 19.7%, while random samples of 300 estimated 46.9% on
average. Read by a probe trained on radar alone, that part was still 28.3% wrong (exp88).

For a sample that records a condition, `estimate` also prints one line per condition and adds `by_condition`,
`per_condition` (per condition: `value`, `n_population`, `share_of_map`, `n_labelled`, `n_wrong`, `estimate`, `low`,
`high`, `half_width`, `method`), `condition_note` and `outside_condition_intervals`, the conditions whose interval
excludes the whole-map rate. A printed note says which of them are worse than the map as a whole and which better.
Each condition's interval is exact hypergeometric, under the condition design and under a random sample alike, and is
its own 95% statement; the intervals do not hold jointly. Under a random sample this was graded: on exp88's
half-cloudy PASTIS map (OlmoEarth Base), each part's interval covered its own rate on 95.6% and 95.7% of 2,000 random
samples of 300. Under the condition design the interval is exact by construction, and the tests enumerate its
coverage. A condition no label fell in reads `estimate: null`, from 0 to 1. Under a random sample the whole-map rate
is the one given without a condition. Under the condition design the whole-map rate weights each condition's rate by
its share of the map. Its interval is built from each condition's exact interval taken at 1 − 0.05/L, where L is the
number of conditions not labelled in full (`conditions_in_interval`); a condition labelled in full enters at its exact
rate. The interval runs from the weighted sum of the lower ends to the weighted sum of the upper ends. At that level
the L intervals hold together at least 95% of the time, and when they do the whole-map rate lies between the two
sums. So the interval covers at least 95% by construction, for every map and every split of the labels; the tests
enumerate it on small maps. It is wider than the usual stratified interval, which adds up the conditions' variances,
would be. When the conditions' error rates are
close, it is also wider than a random sample's exact interval of the same size, which is guaranteed too; a printed
note says so, and that `--design random` can be narrower when only the whole-map rate is needed. The condition design
pays off for the error rates of small conditions, each of which gets an equal share of the labels. A stratified
interval is no way out: with the conditions as strata, it covered 53% of the time on a map of 4,000 windows at 0.5%
wrong beside 200 at 50%, with 150 labels each (exact, by enumeration in the tests).
`design_variance` is the stratified estimate's unbiased variance, for information; the interval does not use it. With
one condition the interval is the random design's exact one.

`--per-class` needs a `reference_class` column (the class the reviewer saw, in the map's class ids) and the map's
scores, from the sidecar's path or `--scores`; `--scores` and `--nodata` are accepted only with `--per-class` or
`--also-accept` (below). It adds
`confusion_counts`, `overall_accuracy` and, per class, the user's accuracy (the share of windows mapped as the class
that belong to it), the producer's accuracy (the share of windows of the class mapped as it) and `reference_share`,
the error-adjusted share of the map, each with an interval. A class is flagged for fewer than 30 labels
(`few labels`), one to four sampled errors (`few errors`), nearly all windows labelled (`near census`), thin sampling
(`thin strata`), or no window predicted (`never predicted`, producer's accuracy 0).

Under a random sample (`--design random`, or a sequential sample read as random when its number of labels was fixed
before labelling) the printed table's intervals are exact (since 1.14.0; the research record's
[exp115](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#per-class-exactly-the-class-a-map-draws-wrong-from-a-few-hundred-random-labels-exp115)
graded them on 39 fully labelled maps).
- **Each class's share.** The labelled windows of that class give the share's point (their count over the labels) and
  its hypergeometric interval at 1 - 0.05/L, so the shares of all L classes hold together with probability at least
  95% (`reference_share_exact`). L is the number of classes the legend holds: by default the largest class id plus
  one, or `--classes L`, stated before the labels are read, for a product whose ids are sparse (10 to 100).
- **The flag.** A class whose share the map draws outside that interval is named `drawn too little` or `drawn too
  much` (`drawn`). Read the flag with its interval: its power follows the gap measured in sampling errors, so a large
  class can be flagged for a gap of a few points, and a rare class drawn at half its share may not be.
- **Producer's accuracy.** Its point is the share of the labelled windows of the class that the map draws as it. Its
  interval comes from exact intervals for its two counts at 1 - 0.05/(2L), and the map's own count of the class bounds
  it from above (`producer_accuracy_exact`). So a class the map hardly draws, and the labels show is common, gets a low
  upper end, even where no labelled window is drawn in it.
- **The JSON** keeps Olofsson et al.'s error-adjusted points and their normal-theory intervals (`reference_share`,
  `producer_accuracy`) as before; the warnings `few errors` and `near census` concern those, and are not printed on the
  table's line.
- **How many labels.** In exp115, 400 random labels flagged, with probability at least 0.8, 16 of 17 classes of 5% or
  more that the map drew at half their share or less; most were drawn far below half. With eight classes, a class of
  exactly 5% drawn at exactly half its share is flagged about half the time at 400 labels and needs about 900 for 0.9
  (fewer with fewer classes, more with more); one of 1% needs several thousand.
  `plan --class-share S --classes L` says how many.

Under the condition design the
same estimators run with the conditions as strata. These per-class intervals have not been graded there, and `method`
and a printed note say so; each condition's error-rate interval is still exact. With one condition the table is the
random design's, numbers and method alike.

**A second reading.** `--also-accept FILE` reads the labels a second time, as the [audit](#audit) does (the acceptable
classes of fuzzy accuracy assessment, Gopal and Woodcock 1994), on every
other design: random, confidence, proportional, condition, tiles, and a sequential sample read as random. FILE is JSON
`{"<map class>": [<reference classes also accepted>]}`, such as a lenient crosswalk between the map's legend and a
reference whose legend draws a class boundary elsewhere (grass against shrub): `{"2": [3]}` also accepts reference
class 3 in a window mapped as 2. Write it before any label is read. The reading needs the class seen in each window:
add a `reference_class` column beside `wrong` (a whole number of at least 0, in the map's class codes, or `?` where
`wrong` is `?`), with `wrong` 1 exactly where it differs from `map_class`. The map's class is recomputed from the map,
as `--per-class` recomputes it, so the scores the sidecar names are read again (or `--scores`).

```bash
oe-inferencex estimate to_label.csv --also-accept pairs.json   # pairs.json written before any label
```

The strict result is the one written without the option, byte for byte, and its printed lines come first, unchanged.
The JSON gains three keys: `also_accept` (`source`, `pairs`, `errors_accepted`, the strict errors it accepts by map
class and reference class, `n_accepted`, `n_wrong`, and the second reading's `estimate`, `low`, `high`, `half_width`,
`method`, any `warning` and, with conditions, `per_condition` and `outside_condition_intervals`);
`also_accept_unused`, the listed classes no labelled window is mapped as; and `reading_note`. A `?` window is bounded
both ways in both readings. The second reading is a second test on the same labels. If the file was fixed before any
label was read, each reading's interval holds at its own level for its own definition of an error (exact or nominal,
as its method says), and where both are exact the two hold together at least 90% of the time, by the union bound: the
whole map's two, and each condition's two. Where either is nominal (tiles, and the confidence and proportional designs
when every window is judged) the chances that either misses add up, and the two hold together only a nominal 90% of
the time; `decide` says which. A file written after the labels were seen can be fitted to them, and then neither
holds: listing the reference classes the errors fell on clears them. The second reading's errors are a subset of the
strict ones, window by window, so its error rate is never above the strict one. Under the random and condition designs
its interval's ends are at or below the strict ends; under the confidence and proportional designs the Wilson interval
does not move one way with the count, and an end can sit above. `--per-class` keeps its table strict. With the option,
`estimate` also refuses a `?` in only one of `wrong` and `reference_class`, a row where `wrong` disagrees with whether
`reference_class` differs from the map's class (which `--per-class` alone only notes, but which would make the two
readings read different labels), an edited `map_class`, a malformed file, and the reviewer rates: a stated rate bounds
the reviewer's errors for one definition of an error, the file changes that definition, and a reviewer's confusions
are likeliest on the very pairs it accepts. tests/test_also_accept.py enumerates both readings' coverage, and the two
together, on small maps.

**The review set is not a sample.** It is picked by the model's own scores, not at random, so its error rate is not
the map's: on exp78's tasks, graded on their own labels, it was 1.8 to 5.8 times the map's. `sample` draws windows
with weights the estimator undoes; the review set has none.

### audit

`sample --design audit` and `estimate` audit a map's confident calls class by class: how often is each predicted
class wrong where the map is most sure of it? It was built for a fine-tuned model moved to a new region, whose
confident errors sat mostly in one predicted class, at a boundary the reference legend draws elsewhere
([exp109](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#where-the-awf-fine-tunes-confident-errors-under-transfer-lie-mostly-one-contested-legend-pair-exp109-report-only)).
It names the class, not the windows. In a preregistered blind test at fresh plots, the graded v1.2 fine-tune's confident
zone for that class was wrong an estimated 13.8% of the time under the strict reading, and 20 labels per class would
have flagged it with the second reading's note (below) with probability 0.29 (0.14 at 15 labels, 0.39 at 30): less often
than not
([exp111](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-blind-transfer-test-of-the-awf-fine-tunes-at-fresh-timesync-plots-exp111));
what N buys, below, gives the arithmetic.

```bash
oe-inferencex sample scores.tif --design audit --per-class 20 --out audit.csv   # or --zone-share S, --zone-cut C
# the reviewer writes in `reference_class` the class seen in each window, or ? where it cannot be judged (keep the
# row); hide map_class and confidence to label blind
oe-inferencex estimate audit.csv --alpha 0.05 --also-accept pairs.json   # alpha and pairs.json fixed before any label
oe-inferencex decide audit_estimate.json --ask error_rate_below=0.05
```

**The confident zone.** By default, the top third of the valid windows by confidence (assess's per-window
confidence, the CSV's `confidence` column): the cut is the confidence of the ceil(N/3)-th most confident of the N
valid windows, and every window at the cut or above is in the zone, ties included. `--zone-share S` takes the top S
instead, counted in exact fractions with S as written; `--zone-cut C` takes every window at confidence C or above, in
the units of the `confidence` column. The cut is one for the whole map, fixed from the map alone before any label,
and recorded in the sidecar (`zone`: `rule`, `share`, `n_top`, `cut`, `n_zone`, `share_of_map`), from which
`estimate` reads it. On a banded or saturated confidence the ties can make the zone far larger than the share asked
for; `sample` and `estimate` then print how many windows the share took by rank and how many more the ties added. A
class whose windows rarely reach the cut is audited on few windows; one with no window in the zone is listed as not
audited, with its window count, and nothing is said of it.

**The draw.** `--per-class N` windows at random, without replacement, from each predicted class's windows in the
zone. The class is the window's majority class, the `map_class` that `estimate` and `certify` grade. A class whose
zone holds N windows or fewer is labelled in full, and the printed line names it. The rows come in one random order,
so a reviewer labelling blind sees no runs of one class. The CSV holds `index`, window, pixel and map coordinates,
`confidence`, `map_class` and an empty `reference_class`; there is no `wrong` column. The sidecar records
`labels_per_class`, `audited` (per class: `n_zone`, `n_labelled`, `census`) and `not_audited`. `--per-class` has no
default: see what N buys, below.

**What `estimate` gives.** For each audited class c, in `per_class`: its zone's size and share of the zone, its
labels, its errors (`reference_class` is not c), `errors_by_reference`, and the exact hypergeometric interval on its
zone's error rate, the interval `estimate` gives an input condition. Given the map, the class's windows in the zone
are a fixed population and its labels a simple random sample of it, so each interval covers that rate at least 95%
of the time on its own; tests/test_class_audit.py enumerates it. A class labelled in full gets its exact rate. A
window marked `?` counts as right at the interval's lower end and as wrong at its upper end, so the interval holds
whatever made it hard to judge, and the estimate is a range. The intervals do not hold jointly: when no class is truly
at or above alpha, the chance that some class is called `above` can reach 2.5% times the number of classes, and a
class picked out because its interval looks worst is not covered at 95% as the one picked. No rate is given for the
whole zone.

**The verdict.** With `--alpha A`, each class reads `below` when its interval lies below A, `above` (printed "at
least A") when it lies at or above A, and `undetermined` when it lies across A. This is the rule of `decide`'s
`error_rate_below`, which on an audit result answers per class: below is yes, above is no. Each end of the interval is
a 97.5% one-sided bound, so for one class each verdict is wrong at most 2.5% of the time. Choose A before any label is
read.

**What N buys.** On a zone of 6,000 windows, by the package's exact interval (arithmetic, not results;
tests/test_class_audit.py recomputes the table):

| alpha | labels per class | errors `above` needs, at least | P(`above`) at a zone error rate of 0.05 / 0.10 / 0.20 / 0.30 |
|---|---|---|---|
| 0.05 | 15 | 4 | 0.005 / 0.055 / 0.352 / 0.703 |
| 0.05 | 20 | 4 | 0.016 / 0.133 / 0.589 / 0.893 |
| 0.05 | 30 | 5 | 0.015 / 0.175 / 0.745 / 0.970 |
| 0.10 | 15 | 5 | - / 0.013 / 0.164 / 0.485 |
| 0.10 | 20 | 6 | - / 0.011 / 0.195 / 0.584 |
| 0.10 | 30 | 8 | - / 0.008 / 0.239 / 0.719 |

A dash is a rate below alpha, where `above` would be wrong; it is at most 0.001 in those rows. `below` needs at
least 72 labels with no error at alpha 0.05, and 35 or 36 at alpha 0.10 (35 on this zone, 36 on a zone of a million
windows). On a zone this large, an audit of 15 to 30 labels per class can therefore find a bad class but cannot clear
a good one: it reads `above` or `undetermined`. A small zone, as a rare class's often is, can be cleared, since the
interval is over the zone's own windows. With no error among the labels:

| labels per class | alpha | `below` on every zone of up to | on no zone larger than |
|---|---|---|---|
| 15 | 0.05 | 15 (in full) | 15 |
| 15 | 0.10 | 18 | 22 |
| 20 | 0.05 | 24 | 24 |
| 20 | 0.10 | 29 | 34 |
| 30 | 0.05 | 36 | 43 |
| 30 | 0.10 | 118 | 161 |

Between the two columns some zones are cleared and some are not: the interval's upper end moves in steps of one window
of the zone.

**A second reading.** In the spirit of fuzzy accuracy assessment's acceptable classes (Gopal and Woodcock 1994),
`--also-accept FILE` takes JSON `{"<predicted class>": [<reference classes also accepted>]}`, such
as a lenient crosswalk between the map's legend and the reference's: `{"3": [4]}` also accepts reference class 4 in a
window mapped as 3. Write the file before any label is read, as you choose alpha. Every class then gets a second
interval and verdict from the same labels (`also_accept` in its row), under which a window is wrong only when its
reference class is neither c nor one listed for c. A class that is `above` under the strict reading and not under the
alternative gets a `note` counting its errors on the accepted pairs: those windows are errors only if the reference
legend's boundary is the one that holds, which the labels cannot say; a legend difference, not necessarily a model
error. The note describes; it does not test the legend against the model, and it needs `--alpha`. The second reading is
a second test on the same labels. If the file was fixed before any label was read, each reading's interval is exact for
its own definition of an error, and a class's two intervals hold together at least 90% of the time, by the union bound.
A file written after the labels were seen can be fitted to them, and then neither statement holds: listing the reference
classes a class's errors fell on clears it, and the note can then stand on model errors. A class listed for itself
changes nothing; a listed class the sample does not audit is named (`also_accept_unused`) and not read.

**What it does not say.** It names classes, not windows. The rate is that of the class's confident zone, not the
class's user's accuracy over the map, which `estimate --per-class` on a random sample gives. The confident zone is not
a certified zone, and `certify` refuses an audit sample. The labels are taken as right, and reviewer error rates are
refused for the reason `certify` takes none: the confident zone is where a reviewer can be fooled too.

**Refusals.** `sample` refuses `--per-class`, `--zone-share` and `--zone-cut` without `--design audit`, and `--budget`
with it; the audit design also refuses both zone options together, a share outside (0, 1], a cut that is not finite or
that no window reaches, `--condition`, `--other`, `--threshold` and the sequential design's options. `estimate` on an
audit sample refuses `--per-class`, `--scores`, `--confidence`, `--nodata` and the reviewer rates, rows other than those
the design drew, an edited `map_class`, a blank, negative or non-whole `reference_class` and a malformed `--also-accept`
file; on any other sample it refuses `--alpha`, and reads `--also-accept` as a second reading of the whole map
([sample and estimate](#sample-and-estimate)). The MCP server does not read an audit sample or its result in this
version; it refuses both and names the command to run.

**In Python.** `estimate.sample_class_audit(margin, map_class, per_class, valid=None, share=None, cut=None, seed=0)`
draws the sample from assess's per-window `confidence` and `pooled_argmax`;
`estimate.class_audit_from_sample(sample, reference, unjudged=None, also_accept=None, alpha=None)` reads it; and
`estimate.interval_verdict(low, high, alpha)` is the verdict rule.

### certify

`certify` returns the largest share of the map, from the most confident window down, whose error rate is at most
`--alpha`, certified by exact hypergeometric tests so that the statement fails on at most `--delta` (default 0.1) of
samples. Outside that zone nothing is certified.

```bash
oe-inferencex sample water_prob.tif --budget 400 --design random --out random.csv
oe-inferencex certify random.csv --alpha 0.05    # after the reviewer has filled `wrong`
```

It writes `random_zone.json` (`coverage`, the certified share; `threshold`, the confidence margin at its edge;
`upper_bound` on its error rate; `note`) and the zone as a window mask, `random_zone.npy`.

**What δ counts.** δ bounds the share of all samples, those that certify nothing included, on which the statement is
wrong. A reader sees only the samples that certify a zone, and among them more than δ can be wrong, most of all when a
zone's true error rate sits just above α: there a zone is rarely certified, and when it is, it is often wrong. On
the record's fully labelled maps (exp116, descriptive), on 46 of the 413 cells where the target rule certified a
zone, more than δ of the zones certified were wrong, though the share of all draws stayed under δ on every cell. A certified zone is not a 1 − δ chance of
being right; every certify output that certifies a zone says so.

**Options fixed before labelling.** α, δ, the rule and the level cut must be chosen before the labels are read: running
certify again at another α, or with the other rule, after seeing the result is a second test, and the guarantee does
not hold for the one kept. A sample drawn with `sample --seed-from-map --alpha A [--delta D] [--rule R] [--level-cut
C]` fixes them in its sidecar and in its seed; `certify` then reads them and refuses any other (and needs no
`--alpha`).

- A stratified or tile sample is refused, because the guarantee rests on the labels inside each candidate zone being
  a random sample of that zone.
- `--rule prefix` (default) tests the zones from the most confident share up and stops at the first it cannot
  certify. It is fixed-sequence testing, so it is valid on any map, whatever the shape of its error rate. It
  certifies little when the most confident windows hold many errors; there `--rule bonferroni`, which tests every
  level at δ divided by the number of levels, can certify more. Neither is the more powerful in general (exp80).
- `--target C` (from 1.16.0), given to `sample` with `--design random`, fixes before any label the zone the user
  wants to trust, the C most confident share of the map (a grid level). `certify` reads it from the sample's sidecar
  and uses the target rule, and only it: the target holds 0.8 of δ, the smaller zones share the rest, and a zone that
  passes hands its share up to the next larger one (a fallback procedure, Wiens 2003). It is valid on any map, like
  the other two rules (tests/test_target_zone.py enumerates every error pattern of small maps and every draw). With
  the target right it needs about half the labels of the Bonferroni rule, whatever the spread of the errors: to
  certify the top half of a 20,000-window map wrong 1.25% of the time, with probability 0.9 at α = 5%, 329 random
  labels against Bonferroni's 644 and the prefix rule's 2,645 when the errors spread evenly (`plan --coverage 0.5
  --alpha 0.05 --zone-error 0.0125` gives all three). A zone larger than the target is certified only through the
  hand-up; a target that was too optimistic leaves the smaller zones 0.2 of δ, and certifying one of them can then
  take more labels than Bonferroni would: about 15% more for a target one grid level too high, up to about a third
  more with the whole map as the target (about two and a half times what the right target needs).
  When no smaller zone is tested at the budget, the target holds all of δ and there is no fallback; `plan` counts
  that. Without a target the rule saves nothing, so choose one from what is known before
  labelling: the share of the map the user needs, a plan, or the error rate of the model's own held-out validation
  labels, which may guide the choice but certify nothing on the map. The same labels serve `estimate`. On the record's
  fully labelled maps (exp116, 420 cells per target), the target rule's zone was wrong more than α on at most 0.0925
  of draws at target 0.5 (bar 0.145), and with the target right it certified at least the target at least as often
  as Bonferroni on 744 of 771 cells. The target is tested at any budget, also where it expects fewer labels than the
  level cut asks of the other levels.
- Like `estimate`, `certify` treats the labels as right: the zone's guarantee is about agreement with the reviewer's
  labels. With a reviewer drawn from the map's own training labels, or from their source, that agreement says little
  about accuracy ([sample and estimate](#sample-and-estimate)).
- A labelled set that looks like the tool's review set (enriched for errors) is refused, and from 1.16.0 so is one
  drawn from the confident end of the map, whose mean suspicion percentile sits as far below 0.5: every zone would look
  cleaner than it is.
- When the budget cannot certify the level asked for, `certify` says so. With no error among its labels a zone needs
  about `ln(δ) / ln(1 − α)` labels (`min_labels_to_certify`, b_min): 45 at α = 5% and 255 at α = 0.9%, for δ = 0.1.
- Which levels a budget n tests (`--level-cut`). By default, `standard`: a level once its zone expects b_min labels.
  At the budget where a level enters it holds fewer than b_min labels about half the time, and the prefix rule must
  pass it first, so the chance of certifying can fall when labels are added (exp95: by more than 0.05 of the map on
  14 of 34 maps). `plan --coverage C --alpha A` lists those budgets; the one below each is the last before the fall.
  At α = 5%, from 300 labels up, those budgets are 300, 450 and 900 (below 300 there are more, such as 225 and 180):
  at each, even a perfect map certifies a zone only about half the time (0.525, 0.523 and 0.521 on a large map,
  `plan.zone_level_probability`), so draw about 400, 600 to 850, or 1,200 labels instead. exp112 met this at 300 labels ([exp112](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-map-made-from-olmoearth-v13-embeddings-at-lcmaps-probability-sample-exp112)).
  `ramp` is an option: the same levels up to 3 b_min labels, then none new until 9 b_min, then a level only once it
  expects 3 b_min labels. On 332 maps it was not designed on it halved the fall on 77% of the maps where it exceeded
  0.05 (exp96), but an audit found that share at the bar it had to pass (0.744 to 0.776 over 9 seeds), some falls
  moved past the 3,000 labels graded rather than gone, and small maps with a high error rate certify less. The zone
  JSON records the cut as `level_cut`.
- The guarantee is for one sample whose budget was fixed before its labels were read, certified once with the rule,
  α and δ chosen before the labels are read. A second sample drawn after reading the first, or a second run on the
  same labels with another rule, is a second test: with both, the chance that a certificate is wrong can reach 2δ;
  with another δ′, δ + δ′. Certifying again at every budget of a doubling ladder, on nested samples, gave a wrong zone
  on 21% to 30% of draws on six of exp96's maps where one budget's certificate is wrong at most 12.25% of the time
  (exp96's audit). To keep δ, choose the budget first (`plan` helps) and certify once, or draw a sequential sample
  (below), whose certificate holds at every look. The same holds for `estimate`'s interval and the comparison of two
  maps: with a second sample read after the first, the chance that one of two 95% intervals misses can reach 10%.
- The confidence is recomputed from the scores the sidecar names (`--scores` if the raster has moved) and checked
  against the CSV; another raster, or another `--nodata`, is refused.
- Without a condition, the zone JSON gains `scope`: the zone's rate is certified over all its windows together, and
  the part of it read with an input missing can be wrong more often than the rest (exp88).

**Adding labels: a sequential sample.** `sample --design sequential` writes the first `--budget` windows of a fixed
random order. The reviewer labels from the top row down and may stop anywhere; `certify` reads the rows labelled so
far and may be run after every one of them. To go further, `sample --extend` appends the next windows of the same
order and keeps the labels already given:

```bash
oe-inferencex sample water_prob.tif --budget 300 --design sequential --alpha 0.05 --seed 1 --out seq.csv
oe-inferencex certify seq.csv --alpha 0.05            # after any number of rows, from the top
oe-inferencex sample water_prob.tif --budget 600 --design sequential --seed 1 --extend seq.csv --out seq.csv
oe-inferencex certify seq.csv --alpha 0.05            # again: the same guarantee covers every look
```

Each zone from the anchor outward is tested by an e-process: a number computed from the zone's labels, in the order
they were drawn, whose expected value never rises while the zone is wrong more than α. By Ville's inequality it ever
reaches 1/δ with probability at most δ. Here it is the likelihood ratio of the labels under a zone with fewer than
⌊αn⌋ + 1 wrong windows against one with exactly that many, averaged with equal weights over the smaller counts
(Robbins's method of mixtures), in closed form through one hypergeometric tail. A zone passes once its e-process
reaches 1/δ, and stays passed. The zones are tested in a fixed sequence from the anchor outward, so the statement fails
on at most δ of samples however often `certify` is run and whenever labelling stops, and more labels never certify
less. The anchor is the smallest zone tested. `sample` fixes it before any label and writes it to the sidecar:
`--anchor` (a share of the map), or `--alpha` (with `--delta`), which takes the zone the first budget can certify if
none of its labels is wrong, at most a quarter of the map. No zone smaller than the anchor is ever certified from that
sample. The equal weights cost labels on a clean zone: with no wrong label a zone needs `min_labels_sequential`
labels, 71 at α = 5% and δ = 0.1, where the one-look test needs 45; in exchange a zone stays certifiable after wrong
labels. On exp95's and exp96's 366 maps (exp97, preregistered) it kept the guarantee at every look (largest violation
0.1175 at δ = 0.1), where `certify` rerun after every 5% more labels exceeded 0.175 on 132 maps; with the default
anchor it needed a median 1.71 times the labels to reach half the largest mean certified share the one-look rule
reaches, and on small maps at a low α it can certify nothing where the one-look rule certifies half the map.
`estimate` reads the labelled rows as a random sample of their number; its interval assumes that number was fixed
before labelling. `--rule` and `--level-cut` belong to the one-look rule and are refused
here. The zone JSON has `rule: "sequential"`, the `anchor` and how it was fixed (`anchor_rule`), `n_drawn`, and per
level the e-value now (`log_e_value`), the largest it has reached (`log_e_value_max`), `passed` and `passed_at_label`.

**Per input condition.** A sample drawn with `--condition`, under the `condition` design or
`random`, is certified per condition, and no whole-map zone is issued for it. `L`, the number of conditions holding at
least `min_labels_to_certify(α, δ)` labels (45 at α = 5% and δ = 0.1), is fixed by the label counts before any label
is read. Each of those conditions is certified inside itself at δ/L, with its own zone order, levels and review-set
check, so all the statements hold together except on at most δ of samples. On that event the certified windows taken
together are wrong at most α of the time. A condition with fewer labels is reported as not tested. So is a condition
whose labels fail its review-set check, with the reason: they sit at its suspect end, as the tool's own review set
would. On `sample`'s own draw that happens rarely, by chance. The other conditions are still certified at δ/L; the
check reads where the labels sit, not what they say, so the split stays valid. The split is needed: conditions each
tested at the full δ can fail together more often than δ. The labels a condition needs before it can certify any zone,
at α = 5% and δ = 0.1:

| Conditions tested (`L`) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| δ per condition | 0.1 | 0.05 | 0.033 | 0.025 | 0.02 |
| Labels needed per condition | 45 | 59 | 67 | 72 | 77 |

A condition counted in `L` with fewer labels than its column asks is tested and certifies nothing. The zone JSON
keeps `coverage`, `n_zone`, `threshold` and `upper_bound` null, because the union of the zones is not the most
confident share of the map. It adds `by_condition`, `delta_per_condition`, `n_conditions_tested`,
`certified_share_of_map`, `n_certified` and `per_condition`: each condition's certify result with `tested`, and a
`reason` when it was not tested. The window mask, `<sample>_zone.npy`, is then the union of the certified zones; it is
not written, and a stale one is removed, when nothing is certified. `--delta` keeps its meaning: the probability that
any of the statements is wrong.

<a id="per-profile"></a>**Per profile (localized certification).** On a sample drawn with `--design profile`
([sampling by profile](#sampling-by-profile)), `certify --alpha A [--delta D]` calls each profile good (wrong at most
A of the time), bad (wrong more than A of the time) or undecided. `L`, the profiles labelled in part, is fixed by the
sizes and the budget before any label. Each of them gets the exact two-sided hypergeometric interval for its error rate
at 1 − D/L; a `?` window counts right at the interval's lower end and wrong at its upper end. A profile is good when
the upper end is at most A, bad when the lower end is above A, and undecided otherwise; the comparison is made in exact
arithmetic, with A as written. The L intervals hold together, and every verdict is right, except on at most D of
samples; a wrong good needs the interval to miss above and a wrong bad to miss below, so the verdicts alone are wrong
on at most D/2. A profile labelled in full has its exact rate (or the range its `?` windows leave), needs none of D and
is never wrong; one with no label is undecided. `other` is one profile: its verdict is about its windows together and
says nothing about any one cell folded into it. Each verdict is about a profile's windows taken together, not each
window. The verdicts read the CSV and its sidecar alone, so `--rule`, `--level-cut`, `--also-accept`, `--scores`,
`--confidence` and `--nodata` are refused. The labels a profile needs to be found good with no error among them, at
A = 5% and D = 0.1, in a large profile (`min_labels_to_certify(A, D/(2L))`; fewer in a small one):

| Profiles labelled in part (`L`) | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| Labels needed per profile | 59 | 72 | 86 | 99 | 107 |

`certify` prints one line per profile, the ends rounded outward to a tenth of a point (the verdict compares the exact
ends), and writes `<sample>_profiles.json`: `by_profile`, `alpha`, `delta`, `n_profiles`, `n_tested` (L),
`delta_per_profile`, `level`, `method`, `profiles` (per profile: `definition`, `n_population`, `share_of_map`,
`n_labelled`, `n_wrong`, `n_unjudged`, `census`, `tested`, `estimate` or `estimate_range`, `low`, `high`, `verdict`),
`verdict_counts`, `verdict_codes`, `notes` and `verdict_raster`, the path of `<sample>_profiles.npy`: one code per
window of the window grid, 1 good, 2 bad, 3 undecided, 0 outside the population. The guarantee assumes the labels are
right and that A and D were chosen before any label was read; running certify again at another A or D, or after adding
labels, is a new test. It also assumes the sidecar is the one `sample` wrote: the CSV is checked against the sidecar,
not the sidecar against the map. `certificate`, `verify`, `decide` and the MCP server's `certify` tool do not take a
profile sample's verdicts in this version. `certify --rule bonferroni` on a condition sample already tested a "good"
of sorts per condition (each condition's whole extent among its levels); what is new here is the partition fixed from
the map, the bad verdict, undecided, the raster and `?` bounded both ways.

**A second reading.** `certify --also-accept FILE` certifies from the same labels a second time, with the windows
the file accepts counted right, on each route: one look, per input condition and sequential. It reads the file, the
`reference_class` column and the map's class as `estimate` does ([sample and estimate](#sample-and-estimate)), with
the same refusals, and refuses an audit sample and a sample of two maps' differing windows whole, as before.

```bash
oe-inferencex certify random.csv --alpha 0.05 --also-accept pairs.json   # pairs.json written before any label
```

The strict result, its printed lines and its mask are those written without the option. The JSON gains
`also_accept` (`source`, `pairs`, `errors_accepted`, `n_accepted`, and the second reading's `coverage`, `n_zone`,
`threshold`, `upper_bound`, tie counts, `levels` and `note`, or per condition `certified_share_of_map`, `n_certified`
and `per_condition`, with its `zone_mask`), `also_accept_unused` and `reading_note`; what does not depend on the labels
(the rule, α, δ, the population, the levels tested, the anchor, δ per condition) is the strict result's and is not
repeated. The second mask is written beside the strict one as `<sample>_zone_also_accept.npy` when the second reading
certifies something; otherwise a stale one is removed, with or without the option. A `?` window counts as wrong in
both readings. Both run at the same α and δ: if the file was fixed before any label was read, each certificate fails
on at most δ of samples for its own definition of an error, and the chance that either is wrong is at most 2δ, twice
δ, by the union bound; on a sequential sample at every look, with the same file at every look. A window the second
reading accepts is not an error under it, so it counts no more errors at any level, and on every draw its zone holds
the strict one: it can be larger, and it can certify where the strict reading certifies nothing. Its certificate says
nothing about how often the windows it accepts are wrong under the strict reading. A file written after the labels
were seen can be fitted to them, and then neither certificate holds. tests/test_also_accept.py checks both readings,
and either, on every error pattern of a small map, and that the union bound is needed: on one, either is wrong more
often than δ. `sample --extend` keeps a `reference_class` column the reviewer added to a sequential sample, after
`wrong`, blank on the new rows.

### certificate and verify

A certified zone can travel with the map (from 1.17.0). `certificate` packs the result `certify` wrote into a bundle
anyone holding the map can check, and `verify` checks it.

```bash
oe-inferencex sample scores.tif --design random --budget 400 --target 0.5 --seed-from-map --alpha 0.05 --out s.csv
oe-inferencex certify s.csv                                    # after the reviewer has filled `wrong`; alpha is the sample's
oe-inferencex certificate s_zone.json --date 2024-06-01 --out cert
oe-inferencex verify cert/certificate.json --scores my_copy.tif --at 500200 4999800   # is this point certified?
```

A certificate needs a sample of the random, sequential, condition or class design drawn with `--seed-from-map --alpha
A`. Its seed is 128 bits of sha256 over the map's digest and the settings that change what certify gives: the design,
the budget (not for a sequential sample, which `--extend` lengthens), the window size, the logits reading, a product's
confidence range, the target, the anchor, the digests of a product's confidence band and of a condition layer, and
certify's own options, α, δ, the rule and the level cut, which the sample fixes and certify keeps to. The no-data
value is in the map's digest, since it decides the valid pixels. None of those settings can be changed after labelling
without changing the windows, which verify would show. The windows are the first of a fixed random order read straight
from PCG64, the same on every numpy release. What the seed cannot show is that the issuer drew once: any change to the
map or the settings before labelling, however small, gives another draw, and one can be kept, so the guarantee assumes
a single draw.

The bundle holds `certificate.json`, a STAC Item (`stac_version` 1.0.0) whose `zc:` properties state the guarantee
(alpha, delta, the rule, the design, the seed, the target or anchor, the zone's coverage, threshold and upper bound,
ties at the threshold, per input condition where the sample has one, and `zc:statement`, the guarantee in words, with
what the population leaves out) for the map of `--date` (a date or a start/end period); the zone as a GeoTIFF on the
map's window grid (`zone_mask.tif`, 1 inside), which a GIS opens (`zone_mask.npy` for a map with no grid); copies of
the labelled CSV, its sidecar, the zone JSON and any input-condition layer (a GeoTIFF or .npy); and digests that bind it
to the map: sha256 of the map's decoded pixel values with its valid mask and transform (a file rewritten with other
compression keeps it, an edited pixel does not), and of every file in the bundle. The zone is the mask, not a
threshold rule: windows that tie at the threshold can lie on either side. `zc:iso19157` gives the statement as an ISO
19157-1 conformance result (the zone's error rate at most alpha, passed, failing on at most delta of samples) and the
mask as its coverage result. `certificate` verifies the bundle before it hands it over.

`verify` builds the certificate again from the map, the bundled labels and the recorded settings, and compares it.
Its checks: `map` (the map's digest, CRS, shape and transform; the CRS is compared as a CRS, spelled as this package
spells it), `bundle` (the bundle holds its own files as regular files, each with the digest recorded, and nothing else
but the files an operating system writes into a folder, such as .DS_Store; a GIS's .aux.xml beside the mask fails it),
`condition` (the bundled layer: one band on the map's grid, with the digest recorded), `seed` (taken from the map and
the settings), `draw` (the sample drawn again: its sidecar, and every column of the CSV but `wrong` and the columns a
reviewer added, to the rounding a spreadsheet makes but no coarser than half a pixel, or 5e-4 for the confidence; a
column named twice fails it), `certify` (certify run again on the labels must write the zone JSON recorded; alpha in
[0.0001, 0.5] and delta in [0.000001, 0.5], the levels verify runs), `statement` (the STAC Item built again from that
run, every field, the statement, the footprint and the assets, must be the one written; integers, text and types
exactly, other numbers to ten significant digits; the issuer's fields in the form build writes them) and `mask` (a
plain single-page, single-band 0/1 GeoTIFF with only the tags the writer writes, holding the zone certify gives on the
map's window grid). It reads bundle rasters only as GeoTIFF or .npy files, checking what their headers declare before
reading, with no sidecar files and no network, and fails closed: anything it cannot read is a failed check. It prints
each check, one line each, and, only when all pass, `verified` with the statement as certify gives it, exiting 1
otherwise. `--at X Y` (the map's CRS) or `--at-pixel ROW COL` says whether that point's window is inside the zone
certify gives again, and is not looked up when that zone could not be built. Pass `--scores` with your own copy of the
map, and for a product `--confidence` with your copy of its band (verify asks for it): without them, verify reads the
files at the paths the certificate names, which shows only that the certificate agrees with those files. The MCP
server's `verify` tool does the same. `certificate` writes the bundle into a new folder beside `--out`, verifies it
there and only then moves it in place, so a bundle that would not verify is never written; it replaces only an earlier
bundle, never other files.

Taken on the issuer's word, and said so by verify: the labels (the point of trust, as for every statement the package
makes, with any column the reviewer added), so a reviewer's errors pass through; the map's date and when the
certificate was made and which release wrote it; the paths it names; the condition names (at most 64 printable
characters without quotes, quoted in the statement as the issuer gave them); and that the sample was drawn once. α, δ,
the rule and the level cut are not on that list: the sample fixed them with the draw, and the seed shows it. The
statement also says what δ counts (see [certify](#certify)): among certificates issued, more than δ can be wrong. A
certificate states one reading of the labels: one certified with `--also-accept` is refused. It is for the map it was
written from: another date or a new version of the map is another map. It certifies the zone's windows taken
together, not each pixel, and outside the zone nothing is certified, which does not mean wrong. The statistics are
certify's own; what 1.17.0 adds is the statement as a portable, re-checkable record.

### plan

`plan` says, before any label is drawn, how many labels a question needs. For each budget on a ladder (10, 12, 15,
20, 25, ... up to 10,000 or the census) it gives the probability, over the reviewer's random draw, that the
package's own procedure gives what is asked, and it recommends the smallest budget from which every larger budget
checked reaches that probability (0.9 by default, `--power`). It reads only counts from the maps: the valid windows,
and for two maps the windows where they differ. What the labels will measure, it asks for: an error rate you expect
(`--error-rate`, 50% if not given, where an interval is widest on a large map), the rate you expect a zone to be
wrong (`--zone-error`), or a class's true share and the share the map draws of it (`--class-share`, `--drawn-at`).

```console
$ oe-inferencex plan --windows 25000 --width 0.1 --error-rate 0.15
Error rate: on a map of 25000 valid windows wrong 15% of the time, drawn at random, from 244 labels every budget checked gives a 95% interval no wider than 10 points with probability 0.9 or more (0.920 at 244; budgets checked: each one from 244 to 257, then the ladder up to 10000).
  by budget: 10: 0.00, 12: 0.00, 15: 0.00, 20: 0.00, 25: 0.00, 30: 0.00, 40: 0.00, 50: 0.00, 60: 0.00, 75: 0.00, 100: 0.00, 120: 0.00, 150: 0.03, 200: 0.32, 244: 0.92, 250: 0.96, 300: 1.00, 400: 1.00
run: oe-inferencex sample MAP --design random --budget 244 --out to_label.csv
```

| Plan for | Options | What is computed |
|---|---|---|
| An error rate, to within a width | `MAP --width W` (or `--windows N`) | the probability that `estimate`'s exact 95% interval is no wider than W (high minus low) |
| Which of two maps is more accurate | `MAP_A --other MAP_B --difference D` (or `--windows N --differing D`) | the probability that labels drawn where the maps differ name the more accurate map when their accuracies differ by D or more, at the worst split checked of the differing windows into right in one map, in the other or in neither; with `--two-class`, the one split of two-class maps |
| A class drawn wrong | `MAP --class-share S --classes C [--drawn-at R]` (or `--windows N`) | the probability that `estimate --per-class`'s exact interval for a class of share S flags it, when the map draws it at R of its share (0.5 by default; above 1, an over-draw), with the intervals of all C classes holding together at 95% |
| One profile's verdict | `--windows N --alpha A --profiles L --profile-error E [--delta D]` | the probability that `certify` on a profile sample calls a profile of N windows good (E below A) or bad (E above A), with D split over the L profiles labelled in part (exact); a profile has no map of its own, so give its windows, which `sample --design profile` prints, and no `run:` line is printed |
| A certified zone | `MAP --coverage C --alpha A [--zone-error R]` | the budget from which the prefix and Bonferroni rules test that zone at all; with R, the Bonferroni rule's probability of certifying it (exact, however the errors spread), the target rule's for that zone fixed with `sample --target C` (exact lower bound, at any budget, from 1.16.0), the most the prefix rule can reach (exact) and the prefix rule's probability when its more confident zones are wrong no more often (simulated, the worst such map) |

Between the budgets of the ladder the probability does not rise smoothly: the counts are discrete, so it steps, and
for `certify` it falls at each budget where a smaller zone becomes testable, because the prefix rule then tests that
zone first, with few labels, the Bonferroni rule splits delta over one more zone, and under the target rule the
target's share falls from all of delta to 0.8 of it where the first zone smaller than the target enters; the simulated
prefix figure counts only where its estimate less two standard errors reaches the probability. `plan` therefore checks
nine budgets below the recommendation and, where a budget is cheap to compute exactly, every budget from it up to 5%
above it, lists the budgets where a smaller zone enters, and, when the largest budget checked falls in such a fall,
gives the runs of budgets that reach the probability instead of a recommendation. For the error rate, two maps and a
class the interval ends are `estimate`'s tail inversion decided in floating point, which can move an end by one window
where a tail lies within about 1e-6 of its level. The plan holds for the rate, difference or shares stated; the labels
then measure the map's own. `--out plan.json` writes every budget checked. `oe_inferencex.plan` holds the functions.

### decide

`decide` reads a result that `estimate`, `certify` or `compare` wrote and answers set questions, each with one answer
from a fixed set, so a script or an agent gets a yes, a no or an undetermined instead of a paragraph to read. Nothing
is learned or recomputed: each answer is a rule applied to the interval or the certificate in the file. On the worked
example's results:

```console
$ oe-inferencex decide to_label_estimate.json --ask error_rate_below=0.12 --ask error_rate_below=0.05
error_rate_below=0.12: yes. At 95% confidence, the error rate of the map is below 12.0%: its interval is 4.5% to 10.4%. The rate is agreement with the reviewer's labels, which are assumed right.
error_rate_below=0.05: undetermined. The labels cannot tell whether the error rate of the map is below 5.0%: its 95% interval, 4.5% to 10.4%, lies across it. A larger sample narrows it, but read after this one it is a second test: the chance that one of the two intervals misses can reach 10%, so the one read last is no longer guaranteed at 95%. To keep 95%, choose the sample size before any labelling. The rate is agreement with the reviewer's labels, which are assumed right.
wrote to_label_estimate_decisions.json
```

| Question | Answers | Read from | Rule |
|---|---|---|---|
| `error_rate_below=T` | yes, no, undetermined | `estimate` | the 95% interval lies below T, at or above T, or across it; with `--also-accept`, the second reading's answer beside it, whole map and per condition |
| `error_rate_below=T` | the same, per class | `estimate` on a sample drawn with `--design audit` | each class's exact interval on its confident zone's error rate; with `--also-accept`, the second reading's answer beside it |
| `user_accuracy_above=T`, `producer_accuracy_above=T` | the same, per class | `estimate --per-class` | each class's interval: exact under a random sample and the class design (each user's accuracy at 95%, the producer's accuracies together at 95%), nominal under the other designs |
| `more_accurate` | a, b, undetermined | `estimate` on a sample drawn with `--other` | the exact sign test names a map, while the labels are at most a fifth of the differing windows; above, the interval on the difference excludes 0 |
| `more_accurate` | a, b, tie, undetermined | `compare --labels` | a count against the labels raster, taken as truth; undetermined unless every differing window carries a label |
| `trusted_share` | a share of the map | `certify` | the certified share; 0 when nothing is certified; with `--also-accept`, the second reading's beside it |
| `trusted_share_at_least=S` | yes, undetermined | `certify` | never no: a larger sample can certify more where the map's error rate is at most alpha (a second test when this run could certify something: up to twice delta for the two together); with `--also-accept`, the second reading's answer beside it |
| `share_differs` | a share of the windows | `compare`, or `estimate` on a sample drawn with `--other` | no labels needed; says nothing about which map is right |

T and S are shares between 0 and 1. "undetermined" means the result does not settle the question; it is not a no. A
question a kind of result holds no evidence for is refused: `more_accurate` on a comparison made without labels, since
two maps that agree can both be wrong. A result with input conditions or classes gives each its own answer, each from
its own interval; the intervals do not hold jointly, except the producer's accuracies under a random sample or the
class design, whose exact intervals hold together at 95%. A result of the class design is answered in its own words,
per map class. Each answer's `because` sentence carries the limit that matters most and the
result's own warnings, and `<result>_decisions.json` holds the answer, the level, the evidence and the sentence. The
`level` is the coverage of the interval behind the answer (0.95; nominal where `exact` is false, as for the default
confidence design, tiles and per-class intervals under designs other than random and class), 1 - delta for a certified zone, and none for a count
against a labels raster, which has no sampling error but is only as right as those labels. `trusted_share` is the
zone's own size over the map, not the grid's rounded coverage.

### grade

`grade` reads the points of an agency's accuracy assessment, a stratified random sample with known stratum sizes, and
returns what the agency reports. Each accuracy, share and difference comes with an interval valid at any sample size
and the agency's own normal-theory interval beside it. The agency's design is taken as published: nothing here draws
a sample.

- **Overall accuracy** of each map, and with two or more maps (`--map` once per map) the difference of each pair's
  accuracies on the same points. It compares these maps, not the models or recipes that made them.
- **Per class:** user's and producer's accuracy, and the class's share of the reference (its area, as a share).
- **The error matrix** as estimated shares of the population, without intervals.

The same reading serves a sample of your own map that mixes strata labelled in full (every unit of a small stratum,
or units labelled earlier) with strata sampled at random: one row per labelled unit, each stratum with its size.
No interval is given for a cell of the error matrix, such as the share of a map's class that the reference puts in
another class.

The input is a CSV with one row per point: its stratum, its reference label and the class each map gives it. The
stratum sizes come either from a weight column (`--weight`, the stratum's size over its labels, as NLCD publishes it)
or from a second CSV (`--strata`: the stratum in the first column, its size in the second). Sizes count units (pixels)
drawn without replacement, or with `--sizes area` they are areas: the points then lie at random within them, and
`--unit-area` gives the unit drawn when it is a pixel. With `--unit-area` each stratum is read as points and the
interval widened for the draw without replacement: by little where a stratum holds far more units than labels (GFC2020's
strata hold millions of hectares), by much as the labels approach the units, where sizes in units read the draw
exactly. Weights give a stratum's size only as far as their printing allows: a sum no whole number fits within the
weights' last printed digits is refused (areas given as units), and where several fit, the stratum is read as points
drawn from at least the fewest, and said so. `--alternate` names further reference labels, one column or several: a
map class equal to the reference label or any of them is right, as NLCD grades. NLCD 2016's text grades with one
alternate (86.4% overall); its per-class table also accepts the 2011 primary label, which `--alternate alt pri2011`
reproduces for every user's accuracy; its producer's accuracies match no rule tried (exp117). On NLCD 2016's
assessment (Wickham et al. 2021, set B, 4,629 points in 21 strata):

```console
$ oe-inferencex grade nlcdB2016.csv --stratum stratum --weight weight --reference ref --alternate alt --map nlcd --pure 1=11 2=21 3=22 4=23 5=24 6=31 7=41 8=42 9=43 10=52 11=71 12=81 13=82 14=90 15=95
4629 points in 21 strata (units drawn without replacement); a point is right when the map's class equals its reference label or its alternate label; the reference class is the map's class where it equals the alternate, else the reference label
overall accuracy: estimate [95% interval, valid at any sample size] (normal theory, nominal)
  nlcd: 86.39% [84.11, 88.40] (normal 85.07, 87.71)
nlcd per class: user's accuracy | producer's accuracy | share of the reference
  11: 98.9% [89.8, 99.9] (normal 97.5, 100.3)* | 96.2% [68.5, 100.0] (normal 92.9, 99.6) | 1.78% [1.40, 2.25] (normal 1.70, 1.85)
  21: 87.4% [79.4, 91.8] (normal 83.4, 91.5)* | 60.2% [43.6, 77.0] (normal 53.2, 67.1) | 4.33% [3.57, 5.33] (normal 3.82, 4.84)
  22: 74.3% [63.3, 81.4] (normal 69.0, 79.7)* | 69.4% [37.0, 100.0] (normal 58.2, 80.7) | 1.64% [1.15, 2.30] (normal 1.36, 1.91)
  23: 76.7% [58.8, 86.3] (normal 70.4, 83.0)* | 82.0% [18.8, 100.0] (normal 74.4, 89.7) | 0.67% [0.30, 1.15] (normal 0.60, 0.75)
  24: 74.9% [46.4, 87.1] (normal 69.7, 80.2)* | 76.1% [0.0, 100.0] (normal 63.7, 88.6) | 0.26% [0.00, 0.73] (normal 0.21, 0.31)
  31: 76.8% [59.8, 86.7] (normal 68.3, 85.3)* | 73.5% [27.1, 100.0] (normal 56.7, 90.2) | 1.08% [0.61, 1.75] (normal 0.82, 1.34)
  41: 89.3% [83.4, 93.3] (normal 85.6, 93.1)* | 79.3% [69.7, 87.0] (normal 75.3, 83.3) | 10.97% [9.92, 12.14] (normal 10.32, 11.62)
  42: 91.8% [86.5, 95.2] (normal 88.5, 95.0)* | 83.4% [75.0, 90.0] (normal 79.9, 87.0) | 12.98% [11.89, 14.17] (normal 12.31, 13.65)
  43: 74.0% [63.1, 82.4] (normal 67.0, 80.9)* | 77.9% [58.4, 94.1] (normal 70.8, 85.0) | 3.59% [2.90, 4.37] (normal 3.18, 4.00)
  52: 86.7% [82.1, 90.5] (normal 83.6, 89.8)* | 94.1% [89.4, 97.3] (normal 92.2, 95.9) | 21.00% [19.58, 22.29] (normal 20.18, 21.81)
  71: 90.1% [83.8, 94.4] (normal 86.4, 93.8)* | 91.3% [84.0, 96.3] (normal 88.4, 94.2) | 14.24% [12.99, 15.40] (normal 13.54, 14.94)
  81: 76.5% [66.4, 84.2] (normal 69.0, 83.9)* | 75.4% [58.6, 88.1] (normal 69.0, 81.9) | 6.59% [5.42, 7.88] (normal 5.86, 7.32)
  82: 93.0% [88.7, 95.9] (normal 90.2, 95.9)* | 93.5% [87.4, 97.8] (normal 91.0, 96.0) | 16.67% [15.54, 17.79] (normal 16.02, 17.32)
  90: 61.4% [51.2, 70.5] (normal 53.8, 68.9)* | 96.3% [75.8, 100.0] (normal 93.3, 99.3) | 2.85% [2.20, 3.50] (normal 2.50, 3.20)
  95: 68.0% [52.7, 79.7] (normal 60.8, 75.2)* | 75.2% [37.7, 100.0] (normal 63.7, 86.8) | 1.35% [0.89, 1.94] (normal 1.12, 1.59)
  * user's accuracy by the pure-stratum rule
note: Each interval holds at 95% on its own, at every sample size; the intervals do not hold jointly. The normal-theory interval beside each one is the agency's (Stehman 2014, Olofsson et al. 2014): nominal, and in a small class or a stratum of few labels it can cover far less than it says. Its ends are the estimate plus or minus 1.96 standard errors, unclipped, as agencies publish them, so they can pass 0 or 100%.
note: User's accuracy of class(es) 11, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82, 90, 95 of nlcd uses the pure-stratum rule: each class fills one declared stratum (every unit there mapped as it), and the interval is a union bound of exact hypergeometric intervals, at 0.1 of alpha for the strata declared pure for no class.
```

How each interval is made (`oe_inferencex.stratified`):

| Number | Interval | Cost against normal theory |
|---|---|---|
| Overall accuracy, a class's share, the difference of two maps | a betting confidence interval for a stratified sample without replacement: each stratum's e-value, averaged exactly over the orders of its labels, depends on the stratum means only through the weighted total, so the strata need no union bound | 1.60 to 1.64 times as wide on every overall accuracy and difference of NLCD 2016 and GFC2020; more for a small class's share (NLCD 24's, 0.26%: 0 to 0.73%, normal theory 0.21 to 0.31%) |
| User's and producer's accuracy | the box of two betting intervals at alpha/2, one for the units that count for the class and one for those in its denominator that do not | about 2 times (1.9 to 2.4) for a large class: GFC2020's two classes, NLCD's producer's accuracies of 21, 41, 42, 52, 71 and 82. For a class with few labels it can say little or nothing: NLCD 24's producer's accuracy, 0.3% of the reference, is 0 to 100% |
| User's accuracy of a class with one declared pure stratum (`--pure STRATUM=CLASS`) | the pure-stratum rule: exact hypergeometric intervals for that stratum and for each stratum declared pure for no class, joined by a union bound | 1.2 to 1.7 times for 11 of NLCD's 15 classes, 1.9 to 3.9 for the other four (the smallest, or nearly always right); NLCD 21: 12 points, where the box gives 30 and normal theory 8 |
| User's and producer's accuracy with `--ratio direct` (new in 1.20.0, not the default) | one betting test of θ_y − r(θ_y + θ_w) ≤ 0 inverted over r, each end at alpha/2, in 32 fixed bins of r inside which the test is monotone; the box beside it in the JSON | a median 1.73 times on NLCD 2016's eight-class grade (1.62 to 3.56), a median 0.82 of the box's width; on GFC2020 above its work bound, so the box |

`--ratio direct` gives each user's and producer's accuracy that the pure-stratum rule does not give one test instead
of the box's two: a unit counts 1 when it counts for the class, 0 when it is in the denominator and does not, and r
otherwise, and if the ratio is at most r the weighted mean of those values is at most r, also with strata that hold no
label. Each r gets the test of its bin, fixed in advance, so the ends are found by a scan of the bins and a search
inside one, never tuned to the labels. The default stays `--ratio box`, whose output is 1.19.0's, number for number.
The direct interval's work is bounded before it starts; above the bound it is not computed (null in the JSON) and the
box is printed in its place, labelled `box`. The box holds at the same level on its own, but taking it only where the
direct interval is missing is a choice made on the data; `--ratio box` fixes the choice in advance. Measured on one
core (aicr job 1553048): NLCD 2016's eight-class two-map grade took 627 s with its 26 direct intervals, each a median
0.82 of the box's width (0.64 to 0.92); GFC2020's direct intervals are above the bound (14 and 48 minutes for two of
them), so there the box is given. The default stays the box for that reason.

`--pure` declares strata every unit of which the first `--map` labels the class: an agency's no-change strata, built
from the map itself. A declared stratum with a point mapped otherwise is refused. The declaration must come from the
design, not from the points, and it holds for the first map only.

Unknown values are bounded, never dropped: a map's no-data (`--nodata`, empty and NA cells), a point without a
reference label, and a stratum the sizes name but no point falls in. Each lower end counts them against the map and
each upper end for it, so the estimate becomes a range. `--sampled-strata-only` instead leaves the empty strata out of
the population, as some agencies report, and says so. Each interval holds at 95% (`--alpha`) on its own; the intervals
do not hold jointly. The normal-theory intervals are those of Stehman (2014) and Olofsson et al. (2014), nominal: in a
small class or a stratum of few labels they can cover far less than they say. `--out grade.json` writes every number.

#### Which of several maps is most accurate, from one random sample

`grade` prints the difference of every pair of maps it is given, so one simple random sample of windows, labelled once,
can rank any number K of maps of the same area and date (documented in 1.20.4; no computation changed):

1. Draw the sample from one of the maps (its scores, or a product's class map with its confidence band):
   `oe-inferencex sample A.tif --design random --patch 1 --budget 400 --seed 7 --out pts.csv`. With `--patch 1` a
   window is one pixel. Every other map must be on A's grid and use the legend the reviewer labels in.
2. The reviewer writes each point's class on the ground in a new column, `reference_class`. Keep every drawn row: a
   window the reviewer cannot label stays, its reference left empty. Add one column per map: A's class is
   `map_class`; read each other map's class at the point's `pixel_row` and `pixel_col`. A map's no-data is left empty
   or declared with `--nodata`, and is then bounded both ways, as `grade` bounds every unknown value; a no-data code
   not declared is read as a class, and so counted wrong.
3. Add a column `frame` holding `all` on every row (the random design leaves `stratum` empty, which `grade` refuses),
   and a sizes file `strata.csv` of two lines, `frame,windows` and `all,N`, where N is the `n_population` in the
   sample's `.json` sidecar: the windows the sample was drawn from, no other count. Keep the default `--sizes units`.
4. Grade at `--alpha` 2α/(K−1), for example K = 3 maps at α = 0.05 (K = 5 would take 0.025):

```console
$ oe-inferencex grade pts.csv --stratum frame --reference reference_class --map map_class --map B --map C --strata strata.csv --alpha 0.05
```

The set of the best, S, is the maps that no printed difference places below another: a map leaves S when the
interval on "it minus another" has its upper end below 0, or the interval on "another minus it" its lower end above
0, strictly; an interval printed as not computed separates nothing. Each most accurate map (each of them on its own,
if several tie) is in S with probability at least 1 − α. It leaves S only if one of the K − 1 intervals pairing it
with another map misses on its side, and each end of a `grade` interval at `--alpha` a misses with probability at most
a/2, so all of them together at most (K − 1)·a/2 = α. The probability is over the random draw only: the maps and each
window's reference class are fixed, so it holds whatever the maps' errors and their spatial pattern, and it takes the
reviewer's labels as right. When S holds one map, that map is named. When it holds several, these labels do not
separate them, and a map in S is not shown to be close to the best; an empty S settles nothing. `grade` prints each
interval at 100(1 − a)%, two-sided and on its own (90% for K = 2 at α = 0.05); the 1 − α belongs to S, which uses
one side of K − 1 of them.

- Fix the maps, α, the seed and the budget before any label is read, and grade all n labels at once: the intervals
  are for a sample size fixed in advance, not valid at every look. Dropping a map after seeing the results, drawing
  again with another seed, stopping early or adding labels to settle a close call is a second test the bound does
  not cover, and a map fitted or tuned to these labels voids it.
- The labels fall on the whole map, not only where the maps differ, and the valid intervals are wider than normal
  theory's (1.6 times on NLCD 2016 and GFC2020, exp117), so at a few hundred labels S can keep several maps. For
  two maps, `sample --other` labels only the windows where they differ (exp90: at 100 labels it named the right map on
  60% of draws, against 13% from the whole map).
- It names the most accurate of these maps on the windows where A has a value (A's no-data is outside the frame, so
  the comparison is A's area), on this area and date, against these labels. It does not rank the models or recipes
  that made them, and it says nothing of run-to-run variation: another training seed can change the answer.
- A benchmark that grades maps made after its sample is drawn keeps the sample secret until every map is frozen: not
  `--seed-from-map` or a published seed, from which a submitter could work out the windows. Publish the SHA-256 of the
  seed and a salt before submissions, reveal both once every map is frozen, and draw a fresh sample for each round:
  maps resubmitted against the same labels can be tuned to them.

#### One map in several rasters

A run across UTM zones comes from `from-olmoearth` as one `scores_<EPSG>.tif` per CRS, and a large run read in parts as
one raster per part. `assess`, `sample`, `estimate` and `certify` take one raster at a time. For one error rate of the
whole map, sample each raster with `--design random` at the same `--patch` and with its own `--seed` (the default, 0,
would give rasters of equal size the same windows, and the strata must be drawn independently), every seed and budget
fixed before any label is read. The reviewer writes each window's class in `reference_class`, empty where it cannot be judged. Join the rows
into one CSV with a column `part` naming the raster, write `parts.csv` with the header `part,windows` and one line per
raster giving the `n_population` from its sidecar, and run:

```console
$ oe-inferencex grade all.csv --stratum part --reference reference_class --map map_class --strata parts.csv
```

The overall accuracy is one minus the error rate over all the windows of all the rasters, with `grade`'s interval,
valid at any sample size when the rasters were drawn independently. It is not each raster's `estimate` pooled. A certified zone stays per raster.

## Use from an agent (MCP)

New in 1.4.0. `oe-inferencex mcp` starts a local MCP server on stdio, so that an agent can run
`assess`, `compare`, `sample`, `estimate` and `certify` on your own files. The agent starts the server and talks to
it; nothing is hosted. The tools read the files you pass, the sidecar beside a sample and the scores raster it
records, and write where you say, all on your machine.

**Connect it in one line.** With [uv](https://docs.astral.sh/uv/) installed, this line connects Claude Code to the
server, with nothing else to install:

```bash
claude mcp add --scope user oe-inferencex -- uvx --from "olmoearth-inferencex[geo,mcp]" oe-inferencex mcp
```

`--scope user` makes the server available in every folder. Without it, Claude Code adds the server only to the folder
the line is run in. `uvx` installs the package and its extras into an environment of its own, kept in uv's cache,
and runs the server from there; the first start downloads them, which can take half a minute. To run the server from the repository's `main`
instead, put `"olmoearth-inferencex[geo,mcp] @ git+https://github.com/2imi9/olmoearth_inferenceX"` after `--from`.
Other agents, such as
Claude Desktop, Cursor or the OlmoEarth Agent, take the same command in their MCP configuration:

```json
{
  "mcpServers": {
    "oe-inferencex": {
      "command": "uvx",
      "args": ["--from", "olmoearth-inferencex[geo,mcp]", "oe-inferencex", "mcp"]
    }
  }
}
```

If the agent does not find `uvx`, give its full path as `command`; `which uvx` prints it.

**Or install the package**, and the agent starts the installed command:

```bash
pip install "olmoearth-inferencex[geo,mcp]"
claude mcp add --scope user oe-inferencex -- oe-inferencex mcp     # Claude Code
```

In a JSON configuration the server is then `{"command": "oe-inferencex", "args": ["mcp"]}`. Where the package sits
in a virtual environment, give the full path of its `oe-inferencex`.

**Which model.** Use a strong model. In a pilot on 2 October 2026 (not preregistered), agents answered five questions
through the server on the outputs of two of Ai2's fine-tuned models, FT-AWF and Forest Loss Driver, and a grader
checked every reply against the tools' outputs and the truth. Claude Sonnet's replies kept the tools' numbers and
their limits on all five. Claude Haiku's dropped the limits on most, named the better of two maps without labels and
advised labelling a review set to get the error rate. After the server's texts were changed to carry each tool's main
limit inside its conclusion, two of Haiku's five replies passed and one still gave that advice. estimate and certify
refuse a review set, so a weak model's advice cannot turn into a wrong number, but its reply can still mislead.

**A first question.** The [demo](#demo) tile needs no data of your own. Write it into an empty folder:

```bash
uvx --from olmoearth-inferencex oe-inferencex demo
```

Start the agent in that folder and ask:

> Where should I look first in oe_inferencex_demo/sample_probabilities.npy? Use windows of 1 pixel, and grade the
> order against oe_inferencex_demo/sample_truth.npy.

The agent calls `assess` with `reference`. Its answer is the review set of the demo's picture, graded against the
tile's expert labels, with the same share of the errors as the demo prints. For a test map that the other tools can
run on, `examples/quickstart_map.py` writes `scores.tif`, `other.tif` and `truth.tif`, and fills in a sample's labels
from `truth.tif` (`--label to_label.csv`). It needs numpy and rasterio. With nothing installed but uv:

```bash
curl -O https://raw.githubusercontent.com/2imi9/olmoearth_inferenceX/main/examples/quickstart_map.py
uv run --with "olmoearth-inferencex[geo]" python quickstart_map.py
```

The tools answer four questions, in the standard order. Each tool runs the command of the same name, with the same
numbers and the same refusals. The tool names are unchanged; each tool's title starts with its question.

| The question | The tools | What they cannot do |
|---|---|---|
| Where should I look first? | `assess` | Say how wrong the map is without labels; find the errors the model is sure of, which come last |
| How wrong is the map? | `sample`, then labels from you or a reviewer, then `estimate` | Label a window; check the labels, which are assumed right |
| Which part can I trust? | `certify`, on the labels of a random sample | Promise a zone: with too few labels, or errors among the most confident windows, it certifies nothing and says why |
| Which of two maps is better, and where do they differ? | `compare` | Say which map is better without labels. With labels on some of the windows where they differ (`sample` with `other`, then `estimate`), it says which map is more accurate and by how much, not either map's accuracy |

- **The tools.** They take file paths and an output directory; pass absolute paths. `guide` returns the instructions
  below and every tool's description, under the question the tool answers. `decide` reads a result another tool
  wrote and gives typed answers, as the command does (above). `plan` says before labelling how many labels a step
  needs, from the map or from counts alone (`windows`, `differing`), as the command does (above).
- **What a tool returns.** JSON with the files written and the summary numbers, and three texts to quote:
  `conclusion` (what it found), `limits` (what it does not show, with the package's own warnings and notes) and
  `next` (what can be done next, with its preconditions).
- **What a tool's description says.** The question it answers, what the tool does, what it needs and what it cannot
  do.
- **The server's instructions.** The four questions in the standard order, each with its tools, as in the table
  above, and a condition layer for each input condition on its own. Then the hard rules: a review set is not a
  sample (`estimate` and `certify` refuse one); `certify` needs a random sample (it refuses the default design);
  without labels `compare` cannot say which map is right; labels are assumed right; ranking needs the scores, not
  only the class map. `assess` refuses a class map of more than two classes, but not a 0/1 map or a class map
  passed with `logits=true`; for those, whose review sets tie, its conclusion says the order is not evidence.
- **A refusal.** A tool error carrying the package's own message, with each command-line option it names written as
  the tool parameter (`--labels-date` becomes `labels_date`).
- **What it does not read in this version.** A per-class audit (`sample --design audit`) and a second reading of the
  same labels (`estimate` or `certify` with `--also-accept`): their replies would state a second test, and no agent
  has been tested on such replies. The `estimate` and `certify` tools take no such parameter, and `decide` refuses
  such a result and names the command to run.

**Example questions**, on the test map that `examples/quickstart_map.py` writes (`scores.tif`, `other.tif`
and `truth.tif`), each with the tools it uses and what the answer can and cannot be:

- "Where should I look first in scores.tif?" Uses `assess`. The answer is a list of windows to check first, least
  confident first. It is not an error rate, and the errors the model is sure of come last. It needs the model's
  per-class scores: a class map alone is refused, or gives an order that is not evidence.
- "How wrong is scores.tif? Pick 400 windows at random for me to label." Uses `sample`, then `estimate`. In between,
  you set `wrong` to 1 or 0 on every row of the sample, or `?` where a window cannot be judged. The answer is an
  error rate with a 95% interval. No tool
  labels a window, and the interval assumes your labels are right.
- "Which part of scores.tif can I trust at 5% error?" Uses `certify`, on the labels of that random sample. The answer
  is the most confident share of the map that is wrong at most 5% of the time, a statement that fails on at most 10%
  of samples. It can be nothing: with too few labels, or errors among the most confident windows, it certifies no
  zone and says why.
- "Which is better, scores.tif or other.tif, and where do they differ?" Uses `compare`. The answer says where the two
  maps differ, window by window. Without labels it cannot say which map is better; with truth.tif as labels it says
  which is right where they differ. With labels on a few of the differing windows instead, sample with other.tif as the
  second map and then estimate say which map is more accurate.

The extra pins the MCP Python SDK (MIT licence) below version 2, which renamed the server class this module uses.
For an agent that runs the commands itself instead,
[`skills/oe-inferencex/SKILL.md`](https://github.com/2imi9/olmoearth_inferenceX/blob/main/skills/oe-inferencex/SKILL.md)
holds the same teaching as a skill; for Claude Code, copy its folder into `~/.claude/skills/`.

## Python API

The commands wrap functions that take and return arrays. Each result is a dict whose arrays stay in `out["arrays"]`;
`summary(out)` is the JSON-safe view that crosses a tool boundary under the
[agent contract](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/method/agent_integration.md).

### Assess a prediction and explain the review set

```python
import numpy as np
from oe_inferencex.assess import assess_prediction, summary
from oe_inferencex.explain import explain_review_set
from oe_inferencex.signals import ndwi_level

logits = np.load("water_logits.npy")        # (H, W) binary logits, or (C, H, W) per class
s2 = np.load("s2_window.npy")               # (12, H, W) Sentinel-2 bands, for the spectral cue

out = assess_prediction(logits, is_logit=True, patch=4, budgets=(0.05, 0.10), order="boundary_first")
why = explain_review_set(out, cues={"ndwi_ambiguous": ndwi_level(s2, patch=4) > -0.1})

summary(out)["review_sets"]["0.05"]         # the windows to review first
why["budgets"][0.05]["windows"][0]          # {'row': 28, 'col': 26, 'confidence': 0.48, 'cues': ['boundary', 'low_confidence', 'ndwi_ambiguous']}
why["quotes"]["ndwi_ambiguous"]             # "is spectrally ambiguous ... (48% of error windows vs 7% of correct ones, 7.2x; ...)"
```

- `form="top1"` ranks a multi-class logit map by one minus the top probability; the default remains the logit margin,
  with a warning on such maps ([exp76](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#which-confidence-which-statistic-which-aggregator-exp76)).
  The command line has no such option: class probabilities passed without `--logits` are ranked by the window mean of
  the top probability, where `form="top1"` takes the window mean of its log. That form's `arrays["confidence"]` is on
  the probability scale, where windows whose mean log probability lies above about -5.6e-17 round to exactly 1.0 and
  tie (the rounding Barron et al., arXiv 2610.31642, call softmax collapse); rank from `arrays["log_confidence"]`, the
  same windows on the log scale, which ties only where the logit gap exceeds about 745. assess's own review sets are
  ranked on that scale.
- `explain_review_set` derives the boundary and low-confidence cues itself. Other cues are boolean arrays of window
  shape, such as spectral ambiguity (above) or tiling instability (`signals.aligned_tile_phase`); cues in
  `explain.CUES` are quoted with their measured enrichment, other names as unmeasured.
- `assess_classmap(hard_map, confidence_band, n_classes, ...)` takes a class map with an exported confidence band.
  The served change rasters export no class confidence; there the boundary is the only cue, and `lcc` reads them by
  HTTP range request.
- `reference=` (class labels, negative for none) adds `against_reference`. Grade on expert labels; never train a rule
  on them.
- `condition=` (an `(H, W)` integer layer, negative or NaN where none is recorded) and
  `condition_names=` (`{value: name}`) add `arrays["condition"]`, the window grid, and `conditions`, as on the command
  line. `pool_condition(layer, patch, predicted)` gives the window grid alone.

### Compare two inferences of the same scene

The two examples below and the one under [Fuse the readings with labels](#fuse-the-readings-with-labels) read arrays
that the [research record](https://github.com/2imi9/olmoearth_inferenceX-record) commits under `exp/out/`; they run
from a checkout of it.

![The two-period, two-sensor square on one GEOID-Flood chip: four dated inputs, four inferences on identical windows, the same-date and same-sensor differences on the scene, and the label bridge boxed apart](figures/compare.png)

*Four dated inputs of one GEOID-Flood chip read on identical windows, with the same-date and same-sensor differences;
the labels are set apart
([exp57](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#the-difference-atlas-every-pair-of-inferences-under-one-measurement-exp57),
[exp62](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#the-fourth-cell-post-event-optical-from-worldfloods-completes-the-square-exp62)).*

```python
import numpy as np
from oe_inferencex.compare import compare_inferences

z = np.load("exp/out/exp57_masks.npz")                               # two heads' decisions on 55 GEOID-Flood events
ev = z["geoid_event"] == "EMSR275-1"
a, b, ok = z["geoid_s2"][ev], z["geoid_s1"][ev], z["geoid_ok"][ev]    # pre-event S2 head, post-event S1 head, windows both predicted
out = compare_inferences(a, b, ok, labels=z["geoid_y_after"][ev])   # graded on water after the event
out["disagreement_rate"]                                            # 0.094: 3,310 of 35,084 windows
out["graded"]["which_side"]["share_b_right"]                        # 0.79: the S1 head matches the post-event label on 79% of them
flooded = z["geoid_y_after"][ev] & ~z["geoid_y_permanent"][ev]
flooded[out["arrays"]["disagree"]].mean()                          # 0.77: the flood's share of the difference
out["dates"]["status"]                                              # "unstated": no dates were given
```

The heads read different dates, so 0.79 is agreement with the post-event label, and the pre-event map is counted wrong
wherever the flood changed the ground. With `dates=(pre, post)`, `compare_inferences` raises until `labels_date=post`
is given, and `graded["graded_against"]` then records which map the labels match in time.

```python
import numpy as np
from oe_inferencex.assess import summary
from oe_inferencex.compare import compare_inferences
from oe_inferencex.signals import boundary_indicator

z = np.load("exp/out/exp02_cache.npz")      # Nano and Base water probabilities on 1024 windows of Kazungula
a, b = z["p_nano"] > 0.5, z["p_base"] > 0.5  # hard decisions first; the module takes no threshold
lab = z["ev_labels"].astype(bool)           # hand labels on every window
ok = np.ones_like(a)                        # the windows both predicted

out = compare_inferences(a, b, ok, labels=lab, cues={"boundary": boundary_indicator(a) > 0})
out["disagreement_rate"]                    # 0.027: 28 of 1024 windows
out["where"]["boundary"]["enrichment"]      # 5.5x: 86% of differing windows on a boundary of a, 15% of agreeing ones
out["graded"]["which_side"]                 # {'n_disagree': 28, 'a_right': 11, 'b_right': 17, 'neither': 0, ...}
out["graded"]["crosstab"]["phi"]            # 0.43: the two error maps overlap
summary(out)                                # the JSON-safe view, no arrays
```

- Decisions are hard maps; a float map is refused. Everything outside `graded` is label-free.
- `groups=` (an id per window) adds per-group rates and, with labels, `over_groups` of the net correction with a
  one-sided exact sign test; `stability` gives the pairwise phi of several disagreement masks.
- Which side is right where two maps differ is not readable without labels; the module reports both
  ([exp58](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#is-the-comparison-tool-better-than-the-raw-diff-exp58)).
- `determinism_check(a, b, ok, floor=0.03, margin_a=ma, margin_b=mb)` gates one input inferred under two engines or
  precisions against a floor, and `signals.crop_dependence` measures how much a decision depends on the crop, for the
  [adaptive-encoder readiness](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/plan/vit3_readiness.md) gates.
  The floor 0.03 is inside the 2 to 4% of windows that another crop offset or backbone version moved in exp57; reseeding
  a probe moved 0.2 to 0.6% (exp63, exp83), so a run under that floor can still move more than a reseed does.

### Estimate the error rate

```python
import numpy as np
from oe_inferencex.assess import assess_prediction
from oe_inferencex.estimate import (also_accept_reading, certify_zone, estimate_error_rate, estimate_per_class,
                                    sample_for_estimation)

out = assess_prediction(scores, is_logit=True)
margin, valid = out["arrays"]["confidence"], out["arrays"]["valid"]
map_class = np.where(valid, out["arrays"]["pooled_argmax"], -1).ravel()

s = sample_for_estimation(margin, 400, design="random", valid=valid)   # design="confidence" also needs p1, the top-1 probability
# wrong (1 or 0) and reference (the reviewer's class) for each window of s["indices"]
estimate_error_rate(s, wrong)                                         # estimate, low, high, method
estimate_per_class(s, reference, map_class)                           # per_class, confusion_counts, overall_accuracy
certify_zone(margin.ravel(), s["indices"], wrong, alpha=0.05, valid=valid.ravel())   # random samples only
alt = also_accept_reading(wrong, map_class[s["indices"]], reference, {"2": [3]})["wrong"]   # a second reading
estimate_error_rate(s, alt)                                           # the same estimator, or certify_zone, on it
estimate_error_rate(s, wrong, valid=True)["valid_interval"]           # estimate --valid: valid at every sample size
estimate_per_class(s, reference, map_class, valid=True)               # adds `valid` per row, overall_accuracy_valid
```

With an input-condition layer:

```python
from oe_inferencex.estimate import certify_by_condition

names = {0: "clear", 1: "cloudy"}
out = assess_prediction(scores, is_logit=True, condition=cloud_flag, condition_names=names)
cond = out["arrays"]["condition"].ravel()                             # each window's condition value, -1 unrecorded
s = sample_for_estimation(margin, 300, design="condition", valid=valid, condition=cond, condition_names=names)
estimate_error_rate(s, wrong)["per_condition"]                        # each condition's rate, exact interval
certify_by_condition(s, wrong, margin.ravel(), alpha=0.05, valid=valid.ravel())   # a zone per condition, delta split
```

`equal_allocation(sizes, budget)` is the condition design's split. Under `design="random"`, `condition=` is only
recorded, and the draw is the one made without it. `certify_by_condition` takes `rule="prefix"` or `"bonferroni"`; it
refuses `"plugin"`, which has no guarantee to split over the conditions.

`estimate_from_indices(indices, wrong, margin, valid)` treats windows labelled without a design as a random sample
once it has checked that they do not look like a review list. A random sample sits at a mean suspicion percentile near
0.50 and a review set near 0.97; a review set is refused with that number, and a census of every valid window is
accepted. The check does not make the labels a random sample: labels drawn from the confident end of a map, or
clustered by tile, pass it, and the interval is then not valid. Use it only for labels known to be a simple random
sample.

### Fuse the readings with labels

Where labels exist, `oe_inferencex.calibrate` fits a ranker, P(error | readings), or a side rule, P(side b is right |
readings), cross-fitted by group (tile, event) and reported held-out. Each fusion is bound to its model family and
refuses another unless forced, because such rules do not transfer
([exp59](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#a-label-fitted-rule-for-which-side-to-believe-exp59)).

```python
import numpy as np
from oe_inferencex.calibrate import fit_side, side_features

z = np.load("exp/out/exp60_masks.npz")                          # exp60: the radar head before and after 55 flood events
fa, fb = {"margin": z["margin_A_s1pre"]}, {"margin": z["margin_B_s1post"]}
fusion, report = fit_side(fa, fb, z["A_s1pre"], z["B_s1post"], z["ok"], z["y_after"],
                          groups=z["event"], family="OlmoEarth v1 frozen S1 head")
report["held_out"]["share_right"]                                # 0.830: the fitted rule, cross-fitted by event
report["baseline"]["share_right"]                                # 0.690: believe the side with the larger margin
report["always_a"], report["always_b"]                           # 0.196, 0.804
fusion.prob(side_features(fa, fb), family="OlmoEarth v1 frozen S1 head")   # P(b right) per window
fusion.score(side_features(fa, fb), family="FT-S2 v1")            # ValueError: another family, refit or force=True
```

On this pair most of the accuracy comes from the post-event side being usually right (`always_b`, 0.804).
`fit_ranker(signals, errors, ok, groups=..., family=...)` fits the review ranking the same way
([exp65](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/results/comparisons.md#calibrate-on-the-record-the-fused-readings-held-out-exp65)). Fusions serialise with
`to_dict` and `from_dict`.

## Modules

The package has one folder per feature. Each folder holds the feature's logic and its commands. Helpers that several
features share are in `common`. Features also use one another's logic: `scale`, `estimate`, `plan` and `compare` read
maps through `review`, and `estimate` builds on `certify`'s zone and, for `--valid`, on `agency`'s betting interval.

The module paths of 1.18.1 still import. For example, `oe_inferencex.assess` gives the module `oe_inferencex.review.assess`.

| Folder | Contents |
|---|---|
| `review` | `assess`: review sets; with a reference, error rate, capture and tie-aware AURC; with a condition layer, each condition on its own; the class-edge band (`boundary`). `explain`: the cues behind each flagged window, with their measured enrichment. `calibrate`: a fitted ranker or side rule, bound to its model family. The window readers the labelled commands share |
| `compare` | Where two inferences differ; with labels, the cross-tab and which side is right; `determinism_check` (`compare`) |
| `scale` | The same map at several window sizes: each class's survival, windows bordering another class, confidence and, with a reference, the error rate (`scale`) |
| `estimate` | Sampling designs, the error rate, per-class accuracy, the review-set check, each per input condition; `profiles`: the profiles of the profile design, fixed from the map before any label; `valid`: the intervals of `--valid`, valid at every sample size, built on `agency`'s betting interval; the per-class audit of a map's confident calls; which of two maps is more accurate, from labels (`sample`, `estimate`) |
| `certify` | `zone`, `sequential`: the certified zone, per input condition too. `localized`: a verdict per profile, good, bad or undecided. `certificate`: a certified zone packed to travel with the map (a STAC Item, the zone as a GeoTIFF, digests), and its verifier (`certify`, `certificate`, `verify`) |
| `plan` | How many labels each labelled route needs, budget by budget, before any label is drawn (`plan`) |
| `decide` | Typed answers to set questions, read from a result that `estimate`, `certify` or `compare` wrote (`decide`) |
| `agency` | An agency's stratified reference sample graded, with intervals valid at any sample size; `stratified` holds the intervals (`grade`) |
| `readers` | `taskcard`, `lcc`: the [task cards](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/method/taskcards.md) of OlmoEarth's fine-tuned models; a reader for the served change rasters. `olmoearth`: an OlmoEarth run's rslearn dataset read into scores and an input-condition layer (`from-olmoearth`; rasterio). `embeddings`: an area of a geo-embeddings Zarr store and labelled points to class probabilities (`from-embeddings`; the `embeddings` extra) |
| `common` | `signals`: confidence, the boundary indicator, tiling instability, NDWI cues, no-model controls, `crop_dependence`. `metrics`, `stats`: AURC, capture, calibration error, AUROC and their design-weighted forms, as point values with no interval; sign tests, and cluster bootstraps of a difference. The exact hypergeometric arithmetic, and the commands' shared helpers |
| `research` | `reliability`, `evidence`: SHRUG-FM's reliability signals, torch-free; the heads a candidate rule is scored with. `awf`, `data`, `figstyle`: the research record's encoder runs and figures |
| `cli`, `demo` | The `oe-inferencex` commands put together; the first run (`demo`) |
| `mcp_server` | The commands as tools of a local MCP server, `oe-inferencex mcp` (the `mcp` extra) |

## Reproducing the experiments

The experiments, their committed outputs, the claim ledger and the technical report are in a separate repository,
the [research record](https://github.com/2imi9/olmoearth_inferenceX-record), split from this one at release 1.12.1. Its tests check each recorded result
against the released package from PyPI. The experiments are the numbered scripts in its
[`exp/`](https://github.com/2imi9/olmoearth_inferenceX-record/tree/main/exp), with outputs under `exp/out/` and the chronology in the
[lab log](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/exp/NOTES.md); the experiments archived on 10 October 2026 are in this repository's
[v1.9.0 tree](https://github.com/2imi9/olmoearth_inferenceX/tree/v1.9.0/exp). Its
[`scripts/`](https://github.com/2imi9/olmoearth_inferenceX-record/tree/main/scripts) holds named entry points, and cluster jobs follow
[Infrastructure](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/method/infrastructure.md). A new rule is scored with `metrics` and `stats` under the
[protocol](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/method/protocol.md). `suite_regression.py` screens a per-unit reading,
`f(probs, emb_test, emb_train, decisions)` with higher meaning more suspect, on Ai2's published suite against exp74's
bar; `--model <its directory>` grades a new encoder the same way. In a checkout of the research record:

```bash
uv sync                                    # the released package and pytest, no torch
uv run pytest                              # the recorded results against the released package
uv sync --extra encoder                    # the experiment environment (Linux resolves the cu128 torch build)
uv run python scripts/audit_one_scene.py   # one scene end to end
HF_HOME=<cache> uv run python scripts/suite_regression.py --model olmoearth_base --signal mypkg.readings:my_reading
uv run python scripts/upstream_revision.py check
```

A reading that screens well enters the record only through a preregistered experiment. `upstream_revision.py check`
exits non-zero if an upstream repository has moved from the commit the record was measured against
([upstream_revisions.json](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/exp/out/upstream_revisions.json)); until the difference is attributed, a run against
moved files is not comparable with the record.

### Scores from a public fine-tuned model

OlmoEarth Studio returns map tiles and a point lookup, not per-class scores. The research record's [`scripts/score_area.py`](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/scripts/score_area.py)
produces the input this package takes by running Ai2's fine-tuned AWF model (`allenai/OlmoEarth-v1-FT-AWF-Base`,
land use and land cover in southern Kenya) over a small area, with the imagery, windowing and merge of Ai2's
published configuration. It needs the experiment environment and, in practice, a GPU.

```bash
uv run --extra encoder python scripts/score_area.py --out scores --lat -2.55 --lon 36.81 --size 512
oe-inferencex assess scores/scores.tif --logits --out scores/assess
```

The script writes `scores.tif`, a `(10, H, W)` float32 map of logits (probabilities with `--probabilities`) whose
no-data value is NaN, and `manifest.json`, which records the model revision, the area and grid, the Sentinel-2 scenes
of each 30-day period, the class names from the [task card](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/docs/method/taskcards.md) and the software versions. Channel 9
is the label fill value, never a training target. The scores carry no labels: how wrong the map is still requires
`sample`, then `estimate` or `certify`. The Slurm job [`scripts/score_area.sh`](https://github.com/2imi9/olmoearth_inferenceX-record/blob/main/scripts/score_area.sh) ran the
script on the cluster the experiments used and read the result back with `assess` and `sample`. It was written
before the split, for a checkout of this repository, and reruns only from one at v1.12.1 (the record's README says
how).
