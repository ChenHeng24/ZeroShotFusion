## ZeroShotFusion
## Abstract
Industrial anomaly detection faces the fundamental challenges of scarce anomaly samples and unpredictable defect types, which limits the applicability of supervised and unsupervised paradigms. 
To overcome this, we propose ZeroShotFusion, a novel zero-shot framework based on cross-model alignment and progressive fusion. Existing methods still exhibit limitations in heterogeneous feature alignment, 
cross-model feature fusion, and pixel-level localization accuracy. To this end, we design a semantic-structural feature attention interaction mechanism to achieve complementary alignment between ViT's global s
emantics and DINOv2's local structures. Subsequently, we construct a multi-level cross-model feature fusion module to generate a unified and hierarchy-aware visual representation. This module enhances the model's 
ability to consistently identify anomaly regions across different scales. Furthermore, the framework incorporates a progressive, multi-scale anomaly segmentation strategy that enables precise delineation of 
anomalous areas via cross-scale guidance from semantic priors. We conduct extensive experiments on six industrial anomaly detection benchmark datasets, including MVTec AD, VisA, and MPDD. Our results demonstrate 
that ZeroShotFusion consistently outperforms current state-of-the-art approaches in both anomaly classification and segmentation, achieving an average image-level F1-max of 90.2% and a pixel-level F1-max of 52.9%. 
Extensive ablation studies validate the effectiveness of each module. And the visual results further illustrate that the proposed framework delivers more accurate anomaly classification and clearer boundary 
segmentation. This research offers a scalable and modular solution for zero-shot anomaly detection in industrial applications. 
### Overall Architecture
The overall framework of ZeroShotFusion is shown below:

![ZeroShotFusion Architecture](image.png)

## Requirements

Code has been tested to work on:

- Python 3.8
- PyTorch 1.6, 1.8
- CUDA 10.0, 10.1
- using additional packages as listed in `requirements.txt`

## Datasets

You can download the datasets from their official sources, and use utilities in datasets/generate_dataset_json/ to generate a compatible meta.json. 
Alternatively from the AdaCLIP repository which has provided a compatible format of the datasets.
Place all datasets under DATASETS_ROOT, which is defined in ./__init__.py.    
## Training
To train new checkpoints and test on the medical and industrial datasets using the default setting, simply run:

bash reproduce.sh new_model 0
where new_model and 0 specify the name for the checkpoint and the available cuda device ID.
## Organize Your Data
Your dataset must either include a meta.json file at the root directory, or be organized so that one can be automatically generated.

The meta.json should follow this format:

A dictionary with "train" and "test" at the highest level
Each section contains class names mapped to a list of samples
Each sample includes:
img_path: path to the image relative to the root dir
mask_path: path to the mask relative to the root dir (empty for normal samples)
cls_name: class name
specie_name: subclass or condition (e.g., "good", "fault1")
anomaly: anomaly label; 0 (normal) or 1 (anomalous)
If your dataset does not include the required meta.json, you can generate it automatically by organizing your data as shown below and running datasets/generate_dataset_json/custom_dataset.py:
## Run Testing
Then you should place your dataset in the DATASETS_ROOT, specified in datasets/generate_dataset_json/__init__.py and run the inference:

python test.py --dataset YOUR_DATASET --model_name default --epoch 5
