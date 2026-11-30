# ZSBR: Zero-Shot Burst Restoration

Code for **Zero-Shot Burst Restoration via Diffusion MAP Inference with Poisson-Gaussian Noise Likelihood** (NeurIPS 2026), by Ziyao Yi, Luca Savant Aira, Diego Valsesia, Tiziano Bianchi, and Enrico Magli. ZSBR combines a pretrained diffusion prior with a physical burst formation model, jointly refining image alignment and optionally sensor noise parameters without paired restoration training data.

[Paper](https://neurips.cc/virtual/2026/loc/paris/poster/155255) · [Project page source](docs/)

## Setup

Create the environment from [environment.yml](environment.yml) on Linux with an NVIDIA GPU. It pins Python 3.11.14, CUDA Toolkit 12.8.1, PyTorch 2.10.0, Diffusers 0.36.0, Transformers 5.0.0, Accelerate 1.12.0, and CuPy 13.6.0. The environment includes packages beyond inference requirements; recreating it has not been tested here.

```bash
git submodule update --init --recursive
conda env create --name zsbr --file environment.yml
conda activate zsbr
```

GPU smoke tests also passed with Python 3.12.13 and PyTorch 2.5.1/CUDA 12.1 on an RTX A6000, using the same Diffusers, Transformers, Accelerate, and CuPy versions. For that smaller setup:

```bash
conda create --name zsbr-smoke python=3.12 -y
conda activate zsbr-smoke
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.36.0 transformers==5.0.0 accelerate==1.12.0 \
    cupy-cuda12x==13.6.0 hydra-core==1.3.2 omegaconf==2.3.0 \
    numpy==2.4.3 opencv-python==4.13.0.92 pillow exifread==2.3.2
```

PWC-Net is included at `pwcnet/` as a submodule of [sniklaus/pytorch-pwc](https://github.com/sniklaus/pytorch-pwc), pinned to commit `4a92963e4059d7e57b08244ada7cc2e34234fde0`. [pwcnet_wrapper.py](pwcnet_wrapper.py) provides the batched adapter and uses the submodule's CUDA correlation layer. The environment includes `cupy-cuda12x==13.6.0`; the adapter's GPL-3.0 license is in [PWCNET-LICENSE](PWCNET-LICENSE).

Go to the project's [GitHub Releases page](https://github.com/IPLLab-PoliTO/ZSBR/releases), open the PWC-Net weights release, and download the attached `pwcnet-weights.zip`. Extract it into `pwcnet/` so the checkpoint is at `pwcnet/network-default.pytorch`:

```bash
unzip /path/to/downloads/pwcnet-weights.zip -d pwcnet
```

The pretrained weights originate from PWC-Net by Deqing Sun, Xiaodong Yang, Ming-Yu Liu, and Jan Kautz, converted to PyTorch by Simon Niklaus. They retain the original [CC BY-NC-SA 4.0 terms](https://github.com/NVlabs/PWC-Net/blob/master/LICENSE.md), including noncommercial use and attribution; see the notice included in the ZIP. The adapter preserves the original restoration implementation's input order, resizing, and flow scaling conventions.

Allow access to `stabilityai/stable-diffusion-2-1-base`, or override `model_id` with a local copy. Run commands from the repository root so local imports and checkpoint paths resolve.

## Data

Go to the project's [GitHub Releases page](https://github.com/IPLLab-PoliTO/ZSBR/releases) and download the dataset ZIP attachments listed below. Extract them into `datasets/` from the repository root, preserving the directory names inside each archive. The denoising release has four independent ZIPs; download and extract all four.

| Dataset release | Attachments | Dataset root / config |
| --- | --- | --- |
| SyntheticBurst validation | `SynBurstVal.zip` | `datasets/SynBurstVal` / `ntire21` |
| BurstSR validation | `RealBurstVal.zip` | `datasets/RealBurstVal/val` / `real_sr` |
| Color burst denoising | `color_testset-1.zip`, `color_testset-2.zip`, `color_testset-4.zip`, `color_testset-8.zip` | `datasets/color_testset` / `denoising` |

```bash
mkdir -p datasets
unzip /path/to/downloads/SynBurstVal.zip -d datasets
unzip /path/to/downloads/RealBurstVal.zip -d datasets
for gain in 1 2 4 8; do
    unzip "/path/to/downloads/color_testset-${gain}.zip" -d datasets
done
```

Expected layout:

```text
datasets/
├── SynBurstVal/
│   ├── bursts/0000/…
│   └── gt/0000/{im_rgb.png,meta_info.pkl}
├── RealBurstVal/
│   └── val/<scene>/{samsung_00,…,samsung_13,canon}/{im_raw.png,meta_info.pkl}
└── color_testset/
    ├── 1.npz
    ├── 2.npz
    ├── 4.npz
    └── 8.npz
```

SyntheticBurst contains 300 scenes with 14 packed RAW frames each (`4×48×48`) and `3×384×384` ground truth for 4× super-resolution. Real BurstSR contains 882 cropped burst/reference pairs. The denoising files contain 100 scenes per noise setting with eight color frames and `256×256` ground truth; the loader selects the highest-noise setting. The default configs use the paths above; override `dataset.root` if you store the data elsewhere.

Credit the original [SyntheticBurst/BurstSR authors](https://github.com/goutamgmb/deep-burst-sr) and [BPN denoising authors](https://github.com/likesum/bpn); the datasets retain their original terms.

## Quick check

After extracting the weights and data, run one scene with three diffusion steps and one inner update per step:

```bash
python main.py dataset=ntire21 optimizer=adam loss=nll \
    dataloader.batch_size=1 max_batches=1 \
    ZSBR.num_inference_steps=3 ZSBR.num_inner_steps=1 \
    +seed=0 +output_dir=outputs/smoke/synthetic
```

Set `CUDA_VISIBLE_DEVICES` to an idle GPU if needed. Change `dataset=ntire21` to `denoising` or `real_sr`, and choose a separate output directory, to check the other tasks. All three checks passed on one scene each, including PWC-Net CUDA correlation, diffusion/NLL updates, and saving finite output tensors to `rank0/batch0.pt`. These short runs verify execution, not restoration quality or the paper's reported metrics. `max_batches` limits output batches per process; leave it `null` for full evaluation. Restoration errors terminate the command with a nonzero exit status.

## Main results

The following commands use the paper settings; only the short checks above have been run here. Defaults are Stable Diffusion 2.1, 50 diffusion steps, 10 inner steps, Adam, Poisson–Gaussian NLL, and online affine refinement. Batch size 1 is used here to reduce memory needs; the repository default is 5 per process.

```bash
# SyntheticBurst, 4× super-resolution (Table 1)
python main.py dataset=ntire21 optimizer=adam loss=nll \
    dataset.root=datasets/SynBurstVal dataloader.batch_size=1 \
    +seed=0 +output_dir=results/synthetic

# Color burst denoising (Table 2)
python main.py dataset=denoising optimizer=adam loss=nll \
    dataset.root=datasets/color_testset dataloader.batch_size=1 \
    +seed=0 +output_dir=results/denoising

# Real BurstSR / domain shift (Table 3)
# The real_sr config uses 100 steps, versus the paper's general 50.
python main.py dataset=real_sr optimizer=adam loss=nll \
    dataset.root=datasets/RealBurstVal/val dataloader.batch_size=1 \
    ZSBR.num_inference_steps=100 +seed=0 +output_dir=results/real
```

Append `ZSBR.force_learn_noise_levels=true` for blind noise estimation († rows). To use four GPUs, replace `python main.py` with `accelerate launch --multi_gpu --num_processes=4 main.py`. The paper reports about 154 seconds and 12.66 GiB peak GPU memory per 14-frame burst on an NVIDIA A6000; memory depends on batch size.

For the `N=8` averaging results, run independent seeds and average corresponding reconstructed images **before** computing metrics:

```bash
for seed in {1..8}; do
    python main.py dataset=ntire21 optimizer=adam loss=nll \
        dataset.root=datasets/SynBurstVal dataloader.batch_size=1 \
        +seed="$seed" +output_dir="results/synthetic_seed${seed}"
done
```

Use `dataset=denoising` and its root for denoising averaging; add blind estimation for the blind averaged real-data result. For component ablations, change `loss=nll` to `loss=l2`, `optimizer=adam` to `optimizer=sgd`, or append `ZSBR.disable_affine_flow=true` to freeze the initial alignment. Burst-length experiments use `dataset.burst_size=2` (or 4, 6, 8, 10, 12).

Outputs are saved as `results/…/rank*/batch*.pt`, with configuration snapshots in `.hydra/`. Each file contains `batch` (GT, metadata, observations, scene names) and `stuff` (processed images, decoded image tensor, auxiliary output). Match scenes by their saved names when averaging across runs or ranks; distributed sampling can repeat final scenes. No metric/averaging script is included. Follow the paper's evaluation protocol, especially the per-scene, per-method GT-fitted 3×3 color alignment for BurstSR. Reference PSNR values are 39.34 / 41.04 dB on SyntheticBurst and 30.75 / 32.20 dB on denoising for single / eight-run outputs. The SIDD-Full experiment needs additional data preparation and a loader not included here.

## Citation

```bibtex
@inproceedings{yi2026zsbr,
  title={Zero-Shot Burst Restoration via Diffusion MAP Inference with Poisson-Gaussian Noise Likelihood},
  author={Yi, Ziyao and Savant Aira, Luca and Valsesia, Diego and Bianchi, Tiziano and Magli, Enrico},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```
