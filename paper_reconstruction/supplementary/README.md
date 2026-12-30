# Supplementary analysis files

These files provide the machine-readable per-image and per-detection results reported with the manuscript.

- `Supplementary_Data_S1_MinneApple_tiled1024_per_image.csv`: held-out per-image count results for the MinneApple tiled-1024 setting.
- `Supplementary_Data_S2_CitDet_three_seed_metrics.csv`: validation and test metric summaries for the six CitDet route-by-seed runs.
- `Supplementary_Data_S3_CitDet_per_image_counts.csv`: per-image validation and test counts for the six CitDet runs.
- `Supplementary_Data_S4_CitDet_test_detection_records.csv`: retained test detections, confidence scores, and IoU-0.5 true-positive flags for the six CitDet runs.
- `Supplementary_Data_S4_Readme.txt`: S4 column definitions, record ordering, and pooled-AP50 calculation notes.
- `Supplementary_Data_S5_MinneApple_validation_per_image.csv`: reconstructed per-image validation counts for 21 MinneApple arm–seed runs (86 images per run).

For S5, `ape_pct` is `100 × |pred_count − gt_count| / gt_count`. Average `ape_pct` within each run to recalculate its validation MAPE. The predictions were reconstructed from saved checkpoints using the archived validation split and run-specific confidence thresholds. They are validation diagnostics, not historical per-image predictions or held-out test results. For Table 5, the validation summary for each route is the mean ± sample standard deviation across its three seed-level MAPE values.

## Recalculate CitDet pooled AP50

From the repository root, install the reconstruction requirements and run:

```bash
python -m pip install -r paper_reconstruction/requirements.txt
python paper_reconstruction/recalculate_citdet_s4.py
```

The script checks the six route-by-seed groups, their common 63-image test roster and 4,982 ground-truth boxes, then recalculates pooled AP50 from the retained S4 detections using the repository's `ap_all_points` implementation. The result is checked against Supplementary Data S2 at four decimal places.

This calculation re-aggregates retained detections. It does not perform detector inference or model training.
