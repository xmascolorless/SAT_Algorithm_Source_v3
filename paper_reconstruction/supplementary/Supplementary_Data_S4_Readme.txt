Supplementary Data S4. CitDet test-set detection records

This file contains the retained detections for the 63-image tree-grouped CitDet test split in each of the six route-by-seed runs summarized in Supplementary Data S2. Each detection row provides its confidence score and its one-to-one true-positive status at IoU 0.5, together with the image-level ground-truth and detection counts.

The records are ordered by route, seed, original test-image order, and within-image confidence rank. For pooled AP50, select one route and seed, concatenate the scores and IoU-0.5 flags in the supplied row order, sort detections by descending confidence, and apply the all-points precision-envelope integration implemented by ap_all_points in src/CitDet/tree_grouped/citdet.py at the cited repository commit. image_order and detection_rank preserve the input sequence used by the evaluation output.

For images with no retained detections, detection_rank is 0 and confidence and tp_at_iou_0_5 are blank. The image-level fields n_ground_truth and n_detections repeat on detection rows; count each image once when summarizing them.
