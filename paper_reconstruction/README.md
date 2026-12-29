# Manuscript results and figure reconstruction

This directory contains the archived numerical outputs and scripts used by the
manuscript figures, together with a source map for Figures 1–6 and Tables 1–7
and A1–A3. The source map lists the result/configuration files and analysis
code associated with each reported item.

## Rebuild the figures

From the repository root:

```bash
python -m pip install -r paper_reconstruction/requirements.txt
python paper_reconstruction/rebuild_all_figures.py
```

The command writes Figures 1–6 and the plotted-value CSVs to
`paper_reconstruction/output/`. Figure 1 is copied from the fixed manuscript
asset in `assets/`; Figures 2–6 are regenerated from the released evaluation
summaries and per-image count records.

## Recalculate selected analyses

Recalculate the Methods §2.1 Goji box-size and annotation-quality summary from
the Mendeley Data v2 archive:

```bash
python validation/goji_annotation_audit.py \
  --dataset-root <mendeley-v2-root>
```

The five-fold close-range Goji evaluation results are recorded in
`results/records/goji_grouped_cv_summary.json`. Per-image held-out counts,
fold assignments and near-duplicate groups are released in the Table A2 input
directory. Appendix Table A2 is recalculated from those files; the script
writes `table_a2_recomputed.csv`, `bootstrap_replicates.csv` and
`table_a2_summary.json`:

```bash
python validation/table_a2_reanalysis/recompute_table_a2.py \
  --output-dir <work-dir>/table_a2
```

To reproduce Table 6, first rebuild fold-calibrated OOF counts from the raw
predictions and validation-fitted factors, then reaggregate the frozen paired
subset roster:

```bash
python paper_reconstruction/results/calibration/rebuild_calibration_inputs.py
python paper_reconstruction/results/calibration/recompute_image_set_calibration.py
```

The second command writes `independent_reaggregation.csv` and `summary.json`.
These analyses recalculate summaries from retained inputs. The figure-rebuild
command reads archived evaluation results; it does not train models or run
inference.

## Check the source map

Confirm that all inputs and code paths listed in the source map exist in the
checkout:

```bash
python paper_reconstruction/verify_source_map.py
```

The map provides traceability for the manuscript tables; it does not reproduce
the manuscript's Word layout.
