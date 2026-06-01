# AI HW4 Image Restoration

This repository trains a single PromptIR-style image restoration model for both rain and snow degraded images. The model is trained from scratch using only the provided HW4 data, then exports a `pred.npz` file for CodaBench.

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code was tested with Python 3.13, PyTorch 2.9, and an RTX 3090.

## Dataset

Prepare the dataset under `data/hw4_realse_dataset`:

```bash
unzip hw4_realse_dataset.zip -d data
```

Expected structure:

```text
data/hw4_realse_dataset/
  train/
    degraded/
    clean/
  test/
    degraded/
```

## Training

Main scratch training:

```bash
python train.py --epochs 220 --batch-size 8 --crop-size 128 --dim 64 \
  --num-blocks 3,4,6,8 --heads 1,2,4,8 \
  --multi-prompt --freq-gate --naf-refine-blocks 2 \
  --val-ratio 0.05 --num-workers 4 --lr 2e-4 --weight-decay 1e-4 \
  --loss mix --edge-weight 0.005 --ema-decay 0.999 --rain-repeat 2 \
  --quiet --val-every 5 --save-every 25 \
  --out-dir checkpoints/promptir_hw4_dim64_big_scratch_e220
```

Short MSE fine-tuning for model selection:

```bash
python train.py --epochs 15 --batch-size 8 --crop-size 128 --dim 64 \
  --num-blocks 3,4,6,8 --heads 1,2,4,8 \
  --multi-prompt --freq-gate --naf-refine-blocks 2 \
  --val-ratio 0.05 --num-workers 4 --lr 8e-6 --weight-decay 1e-4 \
  --loss mse --edge-weight 0 --ema-decay 0 --rain-repeat 2 \
  --quiet --val-every 1 --save-every 5 \
  --init-checkpoint checkpoints/promptir_hw4_dim64_big_scratch_e220/best.pt \
  --out-dir checkpoints/promptir_hw4_dim64_mse_ft15
```

Final full-data fine-tuning:

```bash
python train.py --epochs 2 --batch-size 8 --crop-size 128 --dim 64 \
  --num-blocks 3,4,6,8 --heads 1,2,4,8 \
  --multi-prompt --freq-gate --naf-refine-blocks 2 \
  --val-ratio 0 --num-workers 4 --lr 8e-6 --weight-decay 1e-4 \
  --loss mse --edge-weight 0 --ema-decay 0 --rain-repeat 2 \
  --quiet --val-every 1 --save-every 0 \
  --init-checkpoint checkpoints/promptir_hw4_dim64_big_scratch_e220/best.pt \
  --out-dir checkpoints/promptir_hw4_dim64_full_mse2
```

## Validation

```bash
python eval_val.py \
  --checkpoint checkpoints/promptir_hw4_dim64_mse_ft15/best.pt \
  --dim 64 --num-blocks 3,4,6,8 --heads 1,2,4,8 \
  --multi-prompt --freq-gate --naf-refine-blocks 2 \
  --tta --tta-mode d4
```

The selected validation checkpoint reached:

```text
val_psnr=31.7063 rain=30.2031 snow=33.2095
```

## Inference and Submission

```bash
python infer.py \
  --checkpoint checkpoints/promptir_hw4_dim64_full_mse2/best.pt \
  --dim 64 --num-blocks 3,4,6,8 --heads 1,2,4,8 \
  --multi-prompt --freq-gate --naf-refine-blocks 2 \
  --tta --tta-mode d4 \
  --output submissions/pred.npz

python make_submission.py --pred submissions/pred.npz --zip submissions/pred.zip
```

The CodaBench archive contains `pred.npz` at the archive root.
