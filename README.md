## ZeroShotFusion
## Abstract
Industrial anomaly detection faces the fundamental challenges of scarce anomaly samples and unpredictable defect types, which limits the applicability of supervised and unsupervised paradigms. To overcome this, we propose ZeroShotFusion, a novel zero-shot framework based on cross-model alignment and progressive fusion. Existing methods still exhibit limitations in heterogeneous feature alignment, cross-model feature fusion, and pixel-level localization accuracy. To this end, we design a semantic-structural feature attention interaction mechanism to achieve complementary alignment between ViT's global semantics and DINOv2's local structures. Subsequently, we construct a multi-level cross-model feature fusion module to generate a unified and hierarchy-aware visual representation. This module enhances the model's ability to consistently identify anomaly regions across different scales. Furthermore, the framework incorporates a progressive, multi-scale anomaly segmentation strategy that enables precise delineation of anomalous areas via cross-scale guidance from semantic priors. We conduct extensive experiments on six industrial anomaly detection benchmark datasets, including MVTec AD, VisA, and MPDD. Our results demonstrate that ZeroShotFusion consistently outperforms current state-of-the-art approaches in both anomaly classification and segmentation, achieving an average image-level F1-max of 90.2% and a pixel-level F1-max of 52.9%. Extensive ablation studies validate the effectiveness of each module. And the visual results further illustrate that the proposed framework delivers more accurate anomaly classification and clearer boundary segmentation. This research offers a scalable and modular solution for zero-shot anomaly detection in 
## Requirements

Code has been tested to work on:

- Python 3.8
- PyTorch 1.6, 1.8
- CUDA 10.0, 10.1
- using additional packages as listed in `requirements.txt`

## Datasets

- DAGM available [here](https://link-to-dagm-dataset)
- KolektorSDD available [here](https://link-to-kolektorsdd)
- KolektorSDD2 available [here](https://link-to-kolektorsdd2)
- Severstal Steel Defect Dataset available [here](https://link-to-severstal-steel)

Cross-validation splits, train/test splits and weakly/fully labeled splits for all datasets are located in `splits` directory of this repository, alongside the instructions on how to use them.

Results will be written to `./results-comind` folders.
