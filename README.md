# Brain Diffusion for Visual Exploration: Cortical Discovery using Large Scale Generative Models
### Andrew F. Luo, Margaret M. Henderson, Leila Wehbe*, Michael J. Tarr* (*Co-corresponding Authors)
#### NeurIPS 2023 (Oral)
This is the official code release for ***Brain Diffusion for Visual Exploration: Cortical Discovery using Large Scale Generative Models*** (NeurIPS 2023 Oral).

[Paper link](https://arxiv.org/abs/2306.03089), [Project site](https://www.cs.cmu.edu/~afluo/BrainDiVE/)
![teaser](https://github.com/aluo-x/BrainDiVE/assets/15619682/05772692-e052-4c96-84d9-1ca704385e3c)

***TLDR:*** The purpose of our framework is to explore the cortical selectivity of different brain regions. Our framework allows you to synthesize naturalistic images predicted to activate parts of higher order visual regions. All you need is a differentiable brain encoder (image -> brain activity predictor). You can then visually examine these images, or run new fMRI experiments with them.

## Pipeline overview

The project consists of five major steps:

1. Pre-process the dataset (we use NSD), derive the cortical voxel and the good (low-noise) voxel subset. For us this mainly includes voxels that respond consistently to visual stimulus.
2. Train a voxel-wise encoder for each subject independently. We further evaluate the R^2 of the encoder on the test set (the ~1000 shared images across 8 subjects in NSD), but this is not necessary.
3. Use the encoder (energy function) gradients to drive the diffusion model.
4. Optionally re-rank using the encoder itself (DALL-E style), but using the encoder itself as the objective.
5. Evaluate the generated images using encoder activations, CLIP classification, or human studies.

## Notes

1. The encoder predicts both early-visual and higher-visual responses. The paper's guidance results use the higher-visual component.
2. The original encoder and dataloader retain some multi-subject code. The current default workflow uses one subject.
3. In fMRI terminology, an encoder maps an input image to predicted brain activations.
4. The original NeurIPS implementation had a small guidance-scale bug that effectively reduced guidance by 10% to 20%, depending on the ROI definition and overlap with early-visual voxels.
5. The bug does not change the results qualitatively. Around 100 guidance is recommended for OpenCLIP ViT-B and around 150 for EVA02-CLIP.

## Hardware

The reference ARM64 environment is an NVIDIA Jetson AGX Xavier:

- NVIDIA Carmel 8-core 64-bit ARM CPU
- 512 CUDA cores, Volta architecture
- 64 Tensor Cores
- 16--64 GB shared memory
- Ubuntu 20.04.6 LTS
- NVIDIA L4T R35.6.5
- CUDA 11.4 and the Jetson L4T driver stack
- ARM64 / AArch64

The package versions in `requirements.txt` target Python 3.8.10 on ARM64. A different platform may require a platform-specific PyTorch wheel and compatible package versions.

## Retrieve NSD data

Install the AWS CLI, then download the required NSD subset without AWS credentials:

```bash
python -m pip install awscli

aws s3 sync --no-sign-request \
  s3://natural-scenes-dataset/ \
  ./NSD/ \
  --exclude "*" \
  --include "nsddata_betas/ppdata/subj*/func1pt8mm/betas_fithrf_GLMdenoise_RR/*" \
  --include "nsddata_betas/ppdata/subj*/func1pt8mm/betas_fithrf_GLMdenoise_RR/ncsnr.nii.gz" \
  --include "nsddata/ppdata/subj*/func1pt8mm/roi/*prf-visualrois.nii.gz" \
  --include "nsddata/ppdata/subj*/func1pt8mm/roi/*floc-bodies.nii.gz" \
  --include "nsddata/ppdata/subj*/func1pt8mm/roi/*floc-faces.nii.gz" \
  --include "nsddata/ppdata/subj*/func1pt8mm/roi/*floc-places.nii.gz" \
  --include "nsddata/ppdata/subj*/func1pt8mm/roi/*floc-words.nii.gz" \
  --include "nsddata/ppdata/subj*/func1pt8mm/roi/*HCP_MMP1.nii.gz" \
  --include "nsddata/ppdata/subj*/func1pt8mm/roi/*Kastner2015.nii.gz" \
  --include "nsddata/ppdata/subj*/func1pt8mm/roi/*nsdgeneral.nii.gz" \
  --include "nsddata/experiments/nsd/nsd_expdesign.mat" \
  --include "nsddata/experiments/nsd/nsd_stim_info_merged.*" \
  --include "nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5" \
  --include "nsddata/stimuli/nsd/shared1000/*" \
  --include "nsddata/ppdata/subj01/func1pt8mm/floc_facetval.nii.gz" \
  --include "nsddata/ppdata/subj01/func1pt8mm/floc_placetval.nii.gz" \
  --include "nsddata/ppdata/subj01/func1pt8mm/floc_bodytval.nii.gz" \
  --include "nsddata/ppdata/subj01/func1pt8mm/floc_charactertval.nii.gz"
```

## Install PyTorch for Jetson

Install the Jetson-compatible PyTorch wheel before the other Python packages:

```bash
sudo apt update

python -m pip install --no-cache-dir \
  https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl

sudo apt install libcudnn8 libopenblas0
sudo ldconfig

python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

## Install project requirements

From the repository root:

```bash
python -m pip install -r requirements.txt
```

## Download COCO

The COCO images are used to build the preprocessed `image_data.h5py` cache.

```bash
mkdir -p /mnt/lexar/COCO
cd /mnt/lexar/COCO

wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/zips/test2017.zip

unzip train2017.zip
unzip val2017.zip
unzip test2017.zip

rm train2017.zip val2017.zip test2017.zip
```

## Run the pipeline

### 1. Preprocess NSD

Run these commands from `data_maker/`:

```bash
python Z_score.py
python retrieve_NSD_images.py
python data_reorder.py
python rank_by_HCP.py
python generate_masks.py
```

The scripts create the normalized neural responses, `image_data.h5py`, cortical responses, HCP ordering, and subject masks described in `data_maker/README.md`.

### 2. Train an encoder

```bash
python encoder_trainer.py \
  --subject_id 1 \
  --output-dir /mnt/lexar/BrainDiVE/results \
  --nsd-root /mnt/lexar/NSD \
  --coco-root /mnt/lexar/COCO \
  --projector downproject_CLIP_split_linear \
  --use-decay 1
```

By default, checkpoints are written to:

```text
<output-dir>/subject_1_neurips_split_VIT_last_fully_linear__<projector>_decay/
```

Pass `--checkpoint-path` to use an external checkpoint directory.

### 3. Evaluate the encoder

```bash
python encoder_eval.py \
  --subject_id 1 \
  --output-dir /mnt/lexar/BrainDiVE/results \
  --nsd-root /mnt/lexar/NSD \
  --coco-root /mnt/lexar/COCO \
  --projector downproject_CLIP_split_linear \
  --use-decay 1

python r2_subject1.py \
  --h5 results/eval/subject_1_neurips_split_VIT_last_fully_linear__downproject_CLIP_split_linear_decay.h5py \
  --nsd-root /mnt/lexar/NSD
```

### 4. Generate brain-guided images

```bash
python run_brain_guidance_category.py \
  --subject_id 1 \
  --output-dir /mnt/lexar/BrainDiVE/results \
  --nsd-root /mnt/lexar/NSD \
  --projector downproject_CLIP_split_linear \
  --regions RSC PPA OPA FFA OFA
```

Images are saved under:

```text
<output-dir>/<projector>/diffusion/S<subject>/<ROI>_all_t2/
```

### 5. Rank NSD or generated images

Rank the preprocessed NSD image cache:

```bash
python rank_encoder_activations.py \
  --output-dir /mnt/lexar/BrainDiVE/results \
  --nsd-root /mnt/lexar/NSD
```

Evaluate and rank generated diffusion images:

```bash
python rank_encoder_activations.py \
  --output-dir /mnt/lexar/BrainDiVE/results \
  --nsd-root /mnt/lexar/NSD \
  --diffusion-evaluation
```

The scripts save predicted beta vectors, ROI score tables, rankings, and top-10 images. Evaluation fails if its dedicated output already exists, so existing results are never overwritten. Add `--resume` to the training command to continue from the latest checkpoint.

## Codebase

The organization of the code is as such:
```
|- data_maker/
  |- README.md
  |- Z_score.py
  |- data_reorder.py
  |- retrieve_NSD_images.py
  |- rank_by_HCP.py
  |- generate_masks.py
|- encoder_dataloader.py
|- encoder_model_vit.py
|- encoder_trainer.py
|- encoder_eval.py
|- brain_guide_pipeline.py
|- run_brain_guidance_category.py
|- rank_encoder_activations.py
|- r2_subject1.py
```

See `data_maker/README.md` for the preprocessing scripts and generated outputs.

