import os
import torch
from accelerate import PartialState  # NEW

from pipe import StableDiffusionInverse
from diffusers import EulerDiscreteScheduler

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

    # Build the diffusion model and sigma scheduler
    model_id = cfg.model_id
    scheduler = EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
    pipe = StableDiffusionInverse.from_pretrained(
        model_id,
        scheduler=scheduler,
        torch_dtype=torch.float32
    ).to(device)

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
    
    # Instantiate the operator
    middleman = Middleman(
        instantiate(cfg.operator),
        out_size=dataset.out_size
    ).to(device)


    # Build the optimization scheduler
    dummy_optimizer = torch.optim.SGD([torch.tensor(1.0)], lr=cfg.ZSBR.base_lr)
    scale_scheduler = instantiate(cfg.ZSBR.scheduler, optimizer=dummy_optimizer)
    def step_and_get_scale():
        dummy_optimizer.step()  # Step the dummy optimizer (does nothing)
        scale_scheduler.step()
        return dummy_optimizer.param_groups[0]['lr']  # Return the current learning rate

    # Per-rank RNG: avoids identical noise streams across GPUs
    base_seed = getattr(cfg, "seed", 0)
    generator = torch.Generator(device=device).manual_seed(base_seed + distributed_state.process_index)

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

        loss_fn = ZSBRLoss(
            forward_operator=middleman,
            observed_burst=batch_burst,
            meta_info=batch_meta_info,
            use_nll_loss=cfg.ZSBR.use_nll_loss,
            upscale_after_pwcnet=cfg.ZSBR.upscale_after_pwcnet,
            compensate_NTIRE21_flow_bug=cfg.ZSBR.compensate_NTIRE21_flow_bug,
            force_learn_noise_levels=cfg.ZSBR.force_learn_noise_levels,
            disable_affine_flow=cfg.ZSBR.disable_affine_flow,
            out_size=dataset.out_size,
        )

        prompt = [cfg.ZSBR.positive_prompt for _ in range(batch_burst.shape[0])]
        negative_prompt = [cfg.ZSBR.negative_prompt for _ in range(batch_burst.shape[0])]

        scale_scheduler.step_and_get_scale = step_and_get_scale
        try:
            # # Half the story is initialization
            # from dataset import demosaic_simple
            # from operations import CameraPipeline
            # cp = CameraPipeline()
            # tmp2 = []
            # for i in range(5):
            #     with torch.no_grad():
            #         tmp2.append(
            #             torch.nn.functional.interpolate(cp.inverse(
            #                 demosaic_simple(batch_burst[i]),
            #                 {k:v[[i]] for k,v in batch_meta_info.items()}
            #             ), size=(384,384), mode='bicubic', align_corners=False)
            #         )
            # tmp2 = torch.stack(tmp2)
            # assert tmp2.shape == (batch_burst.shape[0],batch_burst.shape[1],3,384,384), f"Expected shape (B, burst_size, 3, 384, 384), got {tmp2.shape}"
            # tmp2 = tmp2[:,0] # Take the first image in the burst as initialization
            # # tmp2 = tmp2.to(device)
            # tmp2 = 2*tmp2 - 1 # Scale to [-1,1]
            # with torch.no_grad():
            #     print(tmp2.shape, tmp2.min().item(), tmp2.max().item(), tmp2.device)

            #     image_proc = pipe.image_processor
            #     latents_start = image_proc.preprocess(tmp2)
            #     latents_start = pipe.vae.encode(latents_start).latent_dist.mean * pipe.vae.config.scaling_factor
            #     # test = pipe.vae.decode(latents_start/pipe.vae.config.scaling_factor, return_dict=False, generator=generator)[0]
            #     # print(tmp2.shape, tmp2.min().item(), tmp2.max().item(), tmp2.device)
            #     # print(test.shape, test.min().item(), test.max().item(), test.device)
            #     # from sklearn import linear_model
            #     # model = linear_model.LinearRegression()
            #     # X = tmp2.cpu().numpy().reshape(-1)
            #     # y = test.cpu().numpy().reshape(-1)
            #     # model.fit(X.reshape(-1, 1), y)
            #     # print(f"Linear regression fit: slope={model.coef_[0]}, intercept={model.intercept_}, R^2={model.score(X.reshape(-1, 1), y)}")
            #     # raise RuntimeError("Testing VAE encoding/decoding")
            #     # import pdb; pdb.set_trace()
            #     # tmp2 = pipe.vae.encode(tmp2 / pipe.vae.config.scaling_factor, return_dict=False)[0]
            # print(f"Initialization latents_start: {latents_start.shape},{latents_start.min().item()},{latents_start.max().item()},{latents_start.device}")

            output = pipe.run_dps(
                loss_fn=loss_fn,
                scaler=scale_scheduler,
                K=cfg.ZSBR.num_inner_steps,
                use_adam=cfg.ZSBR.use_adam,
                project_gradient=cfg.ZSBR.project_gradient,
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=512,
                width=512,
                num_inference_steps=cfg.ZSBR.num_inference_steps,
                guidance_scale=cfg.ZSBR.guidance_scale,
                # latents_start=latents_start,
                # timesteps_start=20,
                generator=generator,
            )
        except Exception as e:
            print(f"Error during optimization with scale scheduler, use_adam={cfg.ZSBR.use_adam}, project_gradient={cfg.ZSBR.project_gradient}: {e}")
            # raise e
            continue
        del scale_scheduler.step_and_get_scale  # Clean up the monkey-patched method

        # Save everything for later visualization

        # Make a global-ish batch index (NEW, optional)
        global_i = i * distributed_state.num_processes + distributed_state.process_index

        torch.save({
            'stuff': output,
            'batch': batch,
            'base_lr': cfg.ZSBR.base_lr,
            'scaler': scale_scheduler.state_dict(), # Save the state of the scale scheduler
            'STEP': cfg.ZSBR.num_inference_steps,
            'K': cfg.ZSBR.num_inner_steps,
            'use_adam': cfg.ZSBR.use_adam,
            'prompt': prompt,
            'rank': distributed_state.process_index,
            'world_size': distributed_state.num_processes,
        }, os.path.join(rank_output_dir, f'batch{global_i}.pt'))

        # middleman2 = Middleman(CameraPipeline()).to(device)
        # predict_linear = middleman2.forward(output[1], batch_meta_info)
        # predict_linear_cut = predict_linear[..., 104:-104, 104:-104].cpu()
        # gt_cut = batch_gt_linear[..., 104:-104, 104:-104].cpu()
        # # assert torch.allclose(gt.squeeze(), querydataset_luca(0).squeeze())
        # mse = (predict_linear_cut.squeeze() - gt_cut.squeeze()).pow(2).mean(dim=[-1,-2,-3]) + 1e-6
        # psnr = 10 * torch.log10(1 / mse)
        # print(psnr)


if __name__ == "__main__":
    main()
