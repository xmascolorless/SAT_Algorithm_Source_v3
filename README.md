# Scale-aligned tiled and whole-image fruit detection

This repository contains the source code, analysis scripts and fixed image splits used in our comparison of tiled and whole-image object detection. Goji is the primary dataset; CitDet and MinneApple are external benchmarks. The reported counting analyses compare model detections with visible-fruit annotations on individual images or specified image sets.

## Data

The Goji images and annotations are available from Mendeley Data, version 2: [10.17632/v769gwmvdw.2](https://doi.org/10.17632/v769gwmvdw.2), released under CC BY 4.0. Download and extract the archive before running the Goji scripts. Fixed split files are included in `data/splits/`.

CitDet and MinneApple are public benchmark datasets. Their source papers are:

- James et al. (2024), “CitDet: A Benchmark Dataset for Citrus Fruit Detection,” DOI: [10.1109/LRA.2024.3474473](https://doi.org/10.1109/LRA.2024.3474473). Dataset project: <https://robotic-vision-lab.github.io/citdet>.
- Häni, Roy and Isler (2020), “MinneApple: A Benchmark Dataset for Apple Detection and Segmentation,” DOI: [10.1109/LRA.2020.2965061](https://doi.org/10.1109/LRA.2020.2965061).

Benchmark image files are not included. Obtain each dataset from its provider and follow its terms of use. The initial YOLO weights are downloaded by Ultralytics when needed; they are not included.

## Repository contents

| Path | Contents |
|---|---|
| `src/Goji/close/scalealign_v3/` | Goji scale-aligned training and evaluation |
| `src/Goji/close/scalealign_v4/` | Goji training, evaluation and multi-seed comparison |
| `src/Goji/close/round11/` | Goji inference-scale sensitivity evaluation |
| `src/Goji/close/sat_revision/` | Goji five-fold out-of-fold analysis and summary scripts |
| `src/CitDet/tree_grouped/` | CitDet tree-grouped training and evaluation |
| `src/MinneApple/v3/` | MinneApple tiling, training, validation-threshold selection and test evaluation |
| `data/splits/` | Fixed Goji and CitDet partitions, Goji fold assignments, and MinneApple image rosters |
| `validation/table_a2_reanalysis/` | Inputs and code for the 115-image Goji Table A2 reanalysis |
| `paper_reconstruction/` | Archived result summaries, figure reconstruction scripts and table-input mapping |

## Software

The project scripts use Python, Ultralytics, PyTorch, torchvision, NumPy, OpenCV, pandas and PyYAML. Install PyTorch and torchvision using the official instructions for the CUDA version available on your computer, then install the listed project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements/vision.txt
```

The Table A2 reanalysis uses NumPy and has a separate requirements file:

```bash
python -m pip install -r validation/table_a2_reanalysis/requirements.txt
```

Recalculate the Methods §2.1 image-space box-size and annotation-quality
summary from the Mendeley v2 archive with:

```bash
python validation/goji_annotation_audit.py \
  --dataset-root <extracted-mendeley-v2-dataset>
```

## Goji

The Mendeley archive should contain `images/` and `labels/` directories. Prepare the fixed class-wise train/validation/test layout:

```bash
python src/Goji/prepare_dataset.py \
  --source <extracted-mendeley-v2-dataset> \
  --split data/splits/dataset_split_by_class.json \
  --output <goji-data>
```

The output contains separate `close/` and `wide/` folders, each with `images/{train,val,test}/` and `labels/{train,val,test}/`. Run the input check before training:

```bash
python src/Goji/close/scalealign_v4/preflight.py \
  --data <goji-data> \
  --split data/splits/dataset_split_by_class.json \
  --out <work-dir>/goji_preflight.json
```

An example close-range tiled run is:

```bash
python src/Goji/close/scalealign_v4/train.py \
  --data <goji-data> --split data/splits/dataset_split_by_class.json \
  --cls close --arm A1 --seed 42 --tile-size 1024 --batch 4 \
  --workdir <work-dir>
```

Before starting any run, validate the frozen five-fold plan against the extracted
Mendeley dataset. This check verifies the released close-image roster, the five
test folds, partition sizes, and near-duplicate grouping; it does not train or
run inference:

```bash
python src/Goji/close/sat_revision/scripts/run_goji_cv.py \
  --goji-data <extracted-mendeley-v2-dataset> \
  --validate-only
```

The five-fold out-of-fold analysis reads the prepared dataset produced by
`src/Goji/prepare_dataset.py` and the included frozen fold assignments:

```bash
python src/Goji/close/sat_revision/scripts/run_goji_cv.py \
  --goji-data <prepared-goji-data> \
  --output-dir <work-dir>/goji_cv
```

The close-image universe is taken from the fixed class-wise split file; the
five frozen outer test folds must partition that 115-image roster exactly once.
The `--validate-only` command can be run against either the extracted Mendeley
archive or the prepared dataset; it checks all 160 image/label pairs as well as
the split roster and fold grouping.

For the inference-scale sensitivity analysis, use checkpoints from the relevant Goji runs and the prepared dataset:

```bash
python src/Goji/close/round11/run_round11.py \
  --base <checkpoint-and-results-root> \
  --data <goji-data> \
  --split data/splits/dataset_split_by_class.json \
  --outdir <work-dir>/scale_sensitivity \
  --phase all
```

`run_round7.py` runs the specified seed comparison for 1024-pixel tiled and 2048-pixel whole-image inputs. Use `--help` to select its run phase and paths.

The additional CitDet seeds use the existing tree-grouped work directory:

```bash
python src/Goji/close/sat_revision/scripts/run_citdet_seeds.py \
  --citdet-work <tree-grouped-citdet-work-dir> \
  --output-dir <analysis-dir>/citdet_seed_extension
```

After the Goji five-fold run and the CitDet seed extension finish, create the combined analysis tables with:

```bash
python src/Goji/close/sat_revision/scripts/summarize_outputs.py \
  --output-dir <analysis-dir>
```

For the GPU NMS timing comparison, use the two corresponding Goji checkpoints and an NVIDIA GeForce RTX 5070 Ti. The six fixed Goji timing frames are bundled with the package to keep this timing sample unchanged; they are not used for accuracy evaluation:

```bash
python src/Goji/close/sat_revision/scripts/run_nms_benchmark.py \
  --whole2048-weights <whole2048-checkpoint> \
  --tile1024-weights <tile1024-checkpoint> \
  --output-dir <work-dir>
```

The timing-frame SHA-256 values are listed in `src/Goji/close/sat_revision/expected/nms_images_manifest.json` and checked before use.

## CitDet

The CitDet command-line program provides `audit`, `prepare`, `leakcheck`, `train`, `eval`, `verify` and `all` commands. For example:

```bash
python src/CitDet/tree_grouped/citdet.py --help
python src/CitDet/tree_grouped/citdet.py all \
  --raw <citdet-download> --work <citdet-work> --group tree --seed 42
```

The `prepare` command creates the tree-grouped split, and `leakcheck` checks that tree groups do not cross partitions. The three-seed comparison uses seeds 42, 123 and 2024.

## MinneApple

The MinneApple scripts expect a prepared YOLO dataset with this layout:

```text
<minneapple-data>/
  data.yaml
  train.txt
  val.txt
  test.txt
  images/
    ...
  labels/
    ...
```

Each split text file lists image paths relative to `<minneapple-data>`, for example `images/train/image001.jpg`. A label file must have the same path under `labels/` and a `.txt` extension, for example `labels/train/image001.txt`. `data.yaml` must define `<minneapple-data>` as the root, the three split files, and class `0` as `fruit`. The train/validation/test image names must match the released rosters in `data/splits/minneapple/`; the entry point checks the rosters, images, labels and annotation format before running.

Run the configured analyses with:

```bash
python src/MinneApple/v3/run_minneapple.py \
  --dataset <minneapple-data> \
  --work <work-dir>
```

The confidence threshold is selected on the validation split and then applied unchanged to the test split. Before running, the entry point checks the data layout, annotations and released split lists, then checks for near-duplicate images across partitions.

## Table A2

The analysis method and inputs are described in `validation/table_a2_reanalysis/analysis_methods.json`. Recompute the 115-image summary from the included out-of-fold count files:

```bash
python validation/table_a2_reanalysis/recompute_table_a2.py \
  --input-dir validation/table_a2_reanalysis/input \
  --output-dir <work-dir>/table_a2
```

## Manuscript figures

The repository includes the archived machine-readable result files used for the
manuscript figures in `paper_reconstruction/results/`. The figure-to-input
mapping and the table-to-input mapping are recorded in
`paper_reconstruction/source_map.csv`. Rebuild the six figure assets and their
plotted-value CSVs with:

```bash
python -m pip install -r paper_reconstruction/requirements.txt
python paper_reconstruction/rebuild_all_figures.py
```

The command writes `Figure_1.png`–`Figure_6.png` and the figure-input CSVs to
`paper_reconstruction/output/`. Figures 2–6 are regenerated from the released
evaluation summaries and per-image count records; no training or inference is
run by this reconstruction command. Figure 1 is the fixed manuscript asset in
`paper_reconstruction/assets/Figure_1.png`.

The Table A2 analysis is recalculated from the released 115-image out-of-fold
counts, fold assignments and near-duplicate groups:

```bash
python validation/table_a2_reanalysis/recompute_table_a2.py
```

The Table 6 image-set calibration summary is reaggregated from the released
out-of-fold counts, validation-fitted factors and paired subset roster:

```bash
python paper_reconstruction/results/calibration/rebuild_calibration_inputs.py
python paper_reconstruction/results/calibration/recompute_image_set_calibration.py
```

The five-fold close-range Goji results and per-image counts correspond to
training and inference performed with code commit
`773e7262b12de8fe52e31482f08405107be14a83`. The source map identifies the
archived inputs and analysis code for every manuscript table. These result
files support inspection and recalculation of the reported analyses; the
repository does not recreate the manuscript DOCX layout.

## License

The project source code is released under the GNU Affero General Public License v3.0; see `LICENSE`. Dataset-derived files, manuscript figures and software dependencies retain their respective terms; see `THIRD_PARTY_NOTICES.md`.
