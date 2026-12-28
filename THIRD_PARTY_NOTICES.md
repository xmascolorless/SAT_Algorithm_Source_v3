# Third-party materials

This repository contains project scripts and configuration files. It does not include third-party package source code or model-weight files.

The scripts use the Ultralytics YOLO API, PyTorch, torchvision, NumPy, OpenCV, pandas, and PyYAML as external dependencies. Install these packages separately in accordance with their upstream documentation and licences. The initial `yolov8n.pt` weights are obtained through Ultralytics when required; they are not included in this repository.

The Goji dataset is provided by Heng Lin through Mendeley Data, version 2 (DOI: `10.17632/v769gwmvdw.2`) and is released under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). The six fixed timing frames and the selected Figure 1 image asset are Goji-derived materials included under that licence. CitDet and MinneApple image and annotation data are distributed by their respective providers; users should follow each provider's terms when obtaining or using those data.

Six fixed Goji image files are included under `src/Goji/close/sat_revision/assets/nms_images/` as inputs to the NMS timing comparison. They are timing inputs only and are not used for training or accuracy evaluation. Their SHA-256 values are listed in `src/Goji/close/sat_revision/expected/nms_images_manifest.json`.

`paper_reconstruction/assets/Figure_1.png` is the fixed manuscript selection from images in the Goji collection. It is included as a figure asset and is not a separate dataset release.

The project source code in this repository is licensed under the GNU Affero General Public License v3.0. This licence does not change the terms governing external datasets, manuscript figure assets, packages, or model weights.
