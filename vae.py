import os
import torch
from accelerate import PartialState  # NEW
from tqdm import tqdm

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from operations import Middleman, ZSBRLoss

def setup_output_dir(cfg, distributed_state):
    """
    Create ONE shared output directory for all accelerate processes and write .hydra once.

    Works with accelerate.PartialState (no Accelerator needed).

    Returns:
      shared_out (str): shared output directory
      rank_out   (str): per-rank output directory
    """
    import os
    import hydra
    import torch.distributed as dist
    from omegaconf import OmegaConf

    # Prefer explicit cfg.output_dir; otherwise fall back to Hydra's runtime output_dir
    output_dir_cfg = getattr(cfg, "output_dir", None)
    output_dir = output_dir_cfg or hydra.core.hydra_config.HydraConfig.get().runtime.output_dir

    shared_out = ""
    if distributed_state.is_main_process:
        shared_out = os.path.abspath(output_dir)
        os.makedirs(shared_out, exist_ok=True)

        hydra_dir = os.path.join(shared_out, ".hydra")
        os.makedirs(hydra_dir, exist_ok=True)

        # Write Hydra artifacts once (avoids races)
        OmegaConf.save(cfg, os.path.join(hydra_dir, "config.yaml"))

        hcfg = hydra.core.hydra_config.HydraConfig.get()
        OmegaConf.save(hcfg, os.path.join(hydra_dir, "hydra.yaml"))
        OmegaConf.save(hcfg.overrides.task, os.path.join(hydra_dir, "overrides.yaml"))

    # Share the chosen output dir with all ranks
    obj_list = [shared_out]

    if distributed_state.num_processes > 1 and dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(obj_list, src=0)

    shared_out = obj_list[0]

    distributed_state.wait_for_everyone()

    # Per-rank subdir (avoids filename collisions)
    rank_out = os.path.join(shared_out, f"rank{distributed_state.process_index}")
    os.makedirs(rank_out, exist_ok=True)

    distributed_state.wait_for_everyone()
    return shared_out, rank_out


@hydra.main(config_path="configs", config_name="base", version_base="1.2")
def main(cfg: DictConfig):
    # -----------------------
    # Distributed setup
    # -----------------------
    distributed_state = PartialState()
    device = distributed_state.device
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device.index)
        else:
            print("Warning: No specific CUDA device index provided. Using the default device.")
            

    shared_out, rank_output_dir = setup_output_dir(cfg, distributed_state)

    # Build the diffusion model
    from PIL import Image
    from diffusers import StableDiffusionXLPipeline, StableDiffusionPipeline, StableDiffusion3Pipeline
    # pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5").to(device)
    pipe = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3.5-medium", torch_dtype=torch.bfloat16).to(device)
    def latent_to_image(pipeline, z: torch.Tensor) -> Image:
        if type(pipeline) == StableDiffusionXLPipeline:
            print('UPCASTING VAE')
            pipeline.upcast_vae()
        vae = pipeline.vae
        z = z.to(vae.device, vae.dtype)
        z = z / vae.config.scaling_factor
        image = vae.decode(z).sample
        image = (image + 1).div(2).clamp(0, 1).float()
        return image
        image = image.detach().cpu().permute(0, 2, 3, 1).numpy()
        image = (image * 255).round().astype("uint8")
        return [Image.fromarray(img) for img in image]

    # Instantiate the dataset
    dataset = instantiate(cfg.dataset)

    # -----------------------
    # Shard the dataloader
    # -----------------------
    sampler = None
    if distributed_state.num_processes > 1:
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=distributed_state.num_processes,
            rank=distributed_state.process_index,
            shuffle=cfg.dataloader.shuffle,
            drop_last=False,
        )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.dataloader.batch_size,
        shuffle=(cfg.dataloader.shuffle if sampler is None else False),
        sampler=sampler,
    )
    
    # Build the forward operator
    operator = instantiate(cfg.operator)#NTIRE21Operator().to(device)
    # # Instantiate the operator
    # middleman = Middleman(
    #     instantiate(cfg.operator),
    #     out_size=dataset.out_size
    # ).to(device)

    # If you ever loop epochs with shuffle=True, call sampler.set_epoch(epoch).
    # For a single pass, it's optional, but harmless:
    if sampler is not None and cfg.dataloader.shuffle:
        sampler.set_epoch(0)

    for i, batch in enumerate(dataloader):
        if getattr(cfg, "target", None) is not None:
            target_image = cfg.target
            if target_image not in batch[-1]:
                continue
        batch_gt_linear, batch_meta_info, batch_burst, batch_burst_name = batch
        batch_meta_info = {k:v.to(device) for k,v in batch_meta_info.items()}
        batch_burst = batch_burst.to(device)

        ldim = dataset.out_size[0] // 8
        if isinstance(pipe, StableDiffusion3Pipeline):
            latent = torch.randn([len(batch_burst), 16, ldim, ldim], device=device, dtype=torch.bfloat16)
        else:
            latent = torch.randn([len(batch_burst), 4, ldim, ldim], device=device)
        latent =  torch.nn.Parameter(latent)
        parametrize = lambda x: latent_to_image(pipe, x)

        loss_fn = ZSBRLoss(
            forward_operator=operator,
            observed_burst=batch_burst,
            meta_info=batch_meta_info,
            use_nll_loss=cfg.ZSBR.use_nll_loss,
            upscale_after_pwcnet=cfg.ZSBR.upscale_after_pwcnet,
            compensate_NTIRE21_flow_bug=cfg.ZSBR.compensate_NTIRE21_flow_bug,
            force_learn_noise_levels=cfg.ZSBR.force_learn_noise_levels,
            disable_affine_flow=cfg.ZSBR.disable_affine_flow,
            out_size=dataset.out_size,
        )

        optim = torch.optim.Adam([latent], lr=0.1)
        T = cfg.ZSBR.num_inference_steps
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optim, T_0=T//10, T_mult=1)

        for _ in tqdm(range(T), ncols=80):
            optim.zero_grad()

            # The latent of a VAE should come from a standard normal distribution
            nll = torch.nn.functional.gaussian_nll_loss(
                latent,
                torch.zeros_like(latent),
                torch.ones_like(latent),
                reduction='sum',
            )

            loss = loss_fn(parametrize(latent)) + cfg.nll_weight * nll
            loss.backward()
            optim.step()
            scheduler.step()
            loss_fn.step()

        # Save everything for later visualization

        # Make a global-ish batch index (NEW, optional)
        global_i = i * distributed_state.num_processes + distributed_state.process_index

        torch.save({
            'VAEexperiment': {
                'latent': latent.detach().cpu().float(),
                'image': parametrize(latent).cpu().float(),
            },
            'stuff': None,
            'batch': batch,
            'base_lr': cfg.ZSBR.base_lr,
            'STEP': cfg.ZSBR.num_inference_steps,
            'K': None,
            'use_adam': cfg.ZSBR.use_adam,
            'prompt': None,
            'rank': distributed_state.process_index,
            'world_size': distributed_state.num_processes,
        }, os.path.join(rank_output_dir, f'ntire21_dmap_batch{global_i}.pt'))


if __name__ == "__main__":
    main()
