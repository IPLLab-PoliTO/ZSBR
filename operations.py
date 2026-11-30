from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from pwcnet_wrapper import PWCNet

def demosaic_simple(bayer_image: torch.Tensor) -> torch.Tensor:
    '''
    A simple demosaicing function that converts a Bayer pattern image to RGB.
    input:
        bayer_image: (N,C,H,W) tensor, where C=4 for RGGB pattern
    '''
    
    assert bayer_image.ndim == 4
    N, C, H, W = bayer_image.shape
    if C != 4:
        if C == 3:
            print("It seems the input image is already in RGB format. Returning the input as output.")
            return bayer_image
        raise ValueError("Expected 4 channels for RGGB pattern, got {}".format(C))
    
    # Upsample to target resolution
    h_new, w_new = H * 2, W * 2
    
    # Upsample each channel
    r_up = F.interpolate(bayer_image[:, 0:1], size=(h_new, w_new), mode='bilinear', align_corners=False)
    gr_up = F.interpolate(bayer_image[:, 1:2], size=(h_new, w_new), mode='bilinear', align_corners=False)
    gb_up = F.interpolate(bayer_image[:, 2:3], size=(h_new, w_new), mode='bilinear', align_corners=False)
    b_up = F.interpolate(bayer_image[:, 3:4], size=(h_new, w_new), mode='bilinear', align_corners=False)
    
    # initialize RGB image
    rgb_image = torch.zeros(
        size=(N, 3, h_new, w_new),
        device=bayer_image.device,
        dtype=bayer_image.dtype,
    )
    
    # "rggb" mode
    rgb_image[:, 0] = r_up.squeeze(1)
    # R uses R channel, other positions use upsampled values
    rgb_image[:, 0, 0::2, 0::2] = bayer_image[:, 0]
    
    # Green channel: average of Gr and Gb
    g_combined = (gr_up + gb_up) / 2.0
    rgb_image[:, 1] = g_combined.squeeze(1)
    # Overwrite original G positions with original values
    rgb_image[:, 1, 0::2, 1::2] = bayer_image[:, 1]  # Gr
    rgb_image[:, 1, 1::2, 0::2] = bayer_image[:, 2]  # Gb
    
    # Blue channel: mainly from B, other positions use upsampled values
    rgb_image[:, 2] = b_up.squeeze(1)
    # Overwrite original B positions with original values
    rgb_image[:, 2, 1::2, 1::2] = bayer_image[:, 3]
    
    return rgb_image


class ToneMapping(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        u = (1.0 - 2.0 * image).clamp(-1.0+1e-7, 1.0-1e-7)
        return 0.5 - torch.sin(torch.asin(u) / 3.0)
    
    def inverse(self, image: torch.Tensor) -> torch.Tensor:
        """Apply global tone mapping curve."""
        return 3 * image**2 - 2 * image**3
    
class GammaCorrection(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # Clamps to prevent numerical instability of gradients near zero.
        return image.clamp(self.eps) ** 2.2
    
    def inverse(self, image: torch.Tensor) -> torch.Tensor:
        return image.clamp(self.eps) ** (1.0 / 2.2)

class ColorCorrection(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, image: torch.Tensor, rgb2cam: torch.Tensor) -> torch.Tensor:
        """
        Input:
            image: (N,C,H,W) tensor
            rgb2cam: (N,C,C) tensor
        Output:
            image_out: (N,C,H,W) tensor
        """
        return torch.einsum("nij,n...jhw->n...ihw", rgb2cam, image)
    
    def inverse(self, image: torch.Tensor, cam2rgb: torch.Tensor) -> torch.Tensor:
        """
        Input:
            image: (N,C,H,W) tensor
            cam2rgb: (N,C,C) tensor
        Output:
            image_out: (N,C,H,W) tensor
        """
        return torch.einsum("nij,n...jhw->n...ihw", cam2rgb, image)
    
class Gain(nn.Module):
    def __init__(self, inflection: float = 0.9):
        super().__init__()
        self.inflection = inflection

    def forward(self, image: torch.Tensor, gains: torch.Tensor) -> torch.Tensor:
        '''
        Input:
            image: (N,C,H,W) tensor
            gains: (N,C,1,1) tensor
        Output:
            image_out: (N,C,H,W) tensor
        '''
        # Prevents dimming of saturated pixels by smoothly masking gains near white.
        gray = image.mean(dim=1, keepdims=True)
        mask = ((gray - self.inflection).clamp(0.0) / (1.0 - self.inflection)) ** 2.0
        
        safe_gains = torch.max(mask + (1.0 - mask) * gains, gains)
        return image * safe_gains
    
    def inverse(self, image: torch.Tensor, gains: torch.Tensor) -> torch.Tensor:
        inv_gains = 1.0 / gains
        return (image * inv_gains).clamp(0.0, 1.0)

class CameraPipeline(nn.Module):
    '''
    This module implements the camera pipeline, both "linear to RGB" and "RGB to linear" directions.
    We call the "RGB to linear" direction the "forward", and the "linear to RGB" direction the "inverse".
    '''
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.smothstep = ToneMapping()
        self.gamma = GammaCorrection(eps=eps)
        self.color_correction = ColorCorrection()
        self.gain = Gain()

    def forward(
            self,
            image : torch.Tensor,
            smoothstep: torch.Tensor,
            gamma: torch.Tensor,
            rgb2cam: torch.Tensor,
            gains: torch.Tensor,
        ) -> torch.Tensor:
        """
        RGB -> linear
        Input:
            image: (N,3,H,W) tensor, range [0,1] where N is batch size
            smoothstep: (N,1,1,1) boolean tensor, whether to apply smoothstep tone mapping
            gamma: (N,1,1,1) boolean tensor, whether to apply gamma correction
            rgb2cam: (N,3,3) float tensor, color correction matrix
            gains: (N,3,1,1) float tensor, gain values
        Output:
            image_out: (N,3,H,W) tensor, range [0,1]
        """
        image = torch.where(smoothstep, self.smothstep.forward(image), image)
        image = torch.where(gamma, self.gamma.forward(image), image)
        image = self.color_correction.forward(image, rgb2cam)
        image = self.gain.forward(image, gains)
        image = image.clamp(0.0, 1.0)
        return image
    
    def inverse(
            self,
            image : torch.Tensor,
            smoothstep: torch.Tensor,
            gamma: torch.Tensor,
            cam2rgb: torch.Tensor,
            gains: torch.Tensor,
        ) -> torch.Tensor:
        """
        linear -> RGB
        Input:
            image: (N,3,H,W) tensor, range [0,1] where N is batch size
            smoothstep: (N,1,1,1) boolean tensor, whether to apply smoothstep tone mapping
            gamma: (N,1,1,1) boolean tensor, whether to apply gamma correction
            cam2rgb: (N,3,3) float tensor, color correction matrix
            gains: (N,3,1,1) float tensor, gain values
        Output:
            image_out: (N,3,H,W) tensor, range [0,1]
        """

        image = self.gain.inverse(image, gains)
        image = self.color_correction.inverse(image, cam2rgb)
        image = torch.where(gamma, self.gamma.inverse(image), image)
        image = torch.where(smoothstep, self.smothstep.inverse(image), image)

        image_out = image.clamp(0.0, 1.0)
        return image_out

class BurstWarping(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """
        Warps a burst of images to align with the reference frame using optical flow.
        Input:
            image: (N,C,H,W) tensor
            flow: (N,B,H,W,2) tensor, optical flow from reference frame to each frame in the burst
        Output:
            warped_image: (N,B,C,H,W) tensor
        """
        # return image.unsqueeze(1).expand(-1, 8, -1, -1, -1)
        N, B, H, W, _ = flow.shape
        assert image.shape == (N, 3, H, W), "Image shape does not match expected shape."
        image = image.unsqueeze(1).expand(-1, B, -1, -1, -1).reshape(N*B, 3, H, W)
        flow = flow.reshape(N*B, H, W, 2)
        warped_image = F.grid_sample(image, flow, align_corners=True, padding_mode='border') #TODO: check if border is ok
        warped_image = warped_image.reshape(N, B, 3, H, W)
        return warped_image

class Downsampling(nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = 1/scale_factor

    def forward(self, x):
        """
        x: (*,C,H,W) in [-1,1]
        sf: downsample_factor (int)
        return: (*,C,H/sf,W/sf) in [-1,1]
        """
        # N, B, C, H, W = image.shape
        orig_shape = x.shape[:-3]
        image = torch.flatten(x, start_dim=0, end_dim=-4)
        image = F.interpolate(
            input=image,
            scale_factor=self.scale_factor,
            mode='bilinear',
            align_corners=False,
            antialias=False
        )
        image = image.view(*orig_shape, image.shape[-3], image.shape[-2], image.shape[-1])
        return image

class MosaicRGGB(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Input:
            image: (*,3,H,W)
        Output:
            image: (*,4,H/2,W/2)
        """
        red = image[..., 0, 0::2, 0::2]
        green_red = image[..., 1, 0::2, 1::2]
        green_blue = image[..., 1, 1::2, 0::2]
        blue = image[..., 2, 1::2, 1::2]
        image = torch.stack((red, green_red, green_blue, blue), dim=-3)
        return image

class NTIRE21Operator(nn.Module):
    def __init__(self, eps: float = 1e-8, scale_factor: int = 4):
        super().__init__()
        self.camera_pipeline = CameraPipeline(eps=eps)
        self.burst_warping = BurstWarping()
        self.downsampling = Downsampling(scale_factor=scale_factor)
        self.mosaic = MosaicRGGB()

    def forward(
            self,
            image: torch.Tensor,
            flow: torch.Tensor,
            smoothstep: torch.Tensor,
            gamma: torch.Tensor,
            rgb2cam: torch.Tensor,
            gains: torch.Tensor,
        ) -> torch.Tensor:
        """
        Input:
            image: (N,3,H,W) tensor
            flow: (N,B,H,W,2) tensor
            smoothstep: (N,1,1,1) boolean tensor, whether to apply smoothstep tone mapping
            gamma: (N,1,1,1) boolean tensor, whether to apply gamma correction
            rgb2cam: (N,3,3) float tensor, color correction matrix
            gains: (N,3,1,1) float tensor, gain values
        Output:
            image_out: (N,4,H/4,W/4) tensor
        """
        image = self.camera_pipeline.forward(image, smoothstep, gamma, rgb2cam, gains)
        image = self.burst_warping.forward(image, flow)
        image = self.downsampling.forward(image)
        image = self.mosaic.forward(image)
        return image

class BurstDenoisingDatasetOperator(nn.Module):
    def __init__(self, eps: float = 1e-8,):
        super().__init__()
        self.camera_pipeline = CameraPipeline(eps=eps)
        self.burst_warping = BurstWarping()

    def forward(
            self,
            image: torch.Tensor,
            flow: torch.Tensor,
            smoothstep: torch.Tensor,
            gamma: torch.Tensor,
            rgb2cam: torch.Tensor,
            gains: torch.Tensor,
        ) -> torch.Tensor:
        """
        Input:
            image: (N,3,H,W) tensor
            flow: (N,B,H,W,2) tensor
            smoothstep: (N,1,1,1) boolean tensor, whether to apply smoothstep tone mapping
            gamma: (N,1,1,1) boolean tensor, whether to apply gamma correction
            rgb2cam: (N,3,3) float tensor, color correction matrix
            gains: (N,3,1,1) float tensor, gain values
        Output:
            image_out: (N,4,H/4,W/4) tensor
        """
        image = self.camera_pipeline.forward(image, smoothstep, gamma, rgb2cam, gains)
        image = self.burst_warping.forward(image, flow)
        return image

class VarianceEstimator(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.shot_noise_level_log = torch.nn.Parameter(torch.full(size=size, fill_value=-7.0), requires_grad=True)
        self.read_noise_level_log = torch.nn.Parameter(torch.full(size=size, fill_value=-7.0), requires_grad=True)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Adds noise to the image according to the NTIRE21 noise model.
        Input:
            image: (*) tensor
        Output:
            noisy_image: (*) tensor
        """
        shot_noise_level = torch.exp(self.shot_noise_level_log.clamp(-15,-1))
        read_noise_level = torch.exp(self.read_noise_level_log.clamp(-15,-1))
        variance = image.clamp(min=0.0) * shot_noise_level + read_noise_level
        return variance

class Middleman(nn.Module):
    def __init__(self, operator, out_size=(384,384)):
        super().__init__()
        self.operator = operator
        self.out_size = out_size

    def forward(self, x, *args, **kwargs):
        x = x*0.5 + 0.5
        x = torch.nn.functional.interpolate(x, size=self.out_size, mode='bilinear', align_corners=False)
        return self.operator.forward(x, *args, **kwargs)

class ZSBRLoss(torch.nn.Module):
    def __init__(
            self,
            forward_operator: nn.Module,
            observed_burst: torch.Tensor,
            meta_info: Dict[str, torch.Tensor],
            use_nll_loss: bool = False,
            discard_border: int = 4,
            upscale_after_pwcnet: bool = True,
            compensate_NTIRE21_flow_bug: bool = True,
            force_learn_noise_levels: bool = False,
            disable_affine_flow: bool = False,
            out_size: tuple = (384,384),
        ):
        super().__init__()

        # Behavioural flags
        self.use_nll_loss = use_nll_loss
        self.discard_border = discard_border
        self.upscale_after_pwcnet = upscale_after_pwcnet
        self.compensate_NTIRE21_flow_bug = compensate_NTIRE21_flow_bug
        self.force_learn_noise_levels = force_learn_noise_levels
        self.disable_affine_flow = disable_affine_flow
        self.out_size = out_size

        # Save the forward operator and batch data
        self.forward_operator = forward_operator
        self.observed_burst = observed_burst
        self.burst_size = observed_burst.shape[1]

        self.smoothstep = meta_info['smoothstep']
        self.gamma = meta_info['gamma']
        self.rgb2cam = meta_info['rgb2cam']
        self.cam2rgb = meta_info['cam2rgb']
        self.gains = meta_info['gains']
        self.learn_noise_levels = False
        if self.use_nll_loss:
            if ('shot_noise_level' not in meta_info.keys()
                  or 'read_noise_level' not in meta_info.keys()
                  or force_learn_noise_levels):
                print("Warning: Meta info does not contain 'shot_noise_level' or 'read_noise_level' key for NLL loss. Defaulting to 1e-3 and enable learning!")
                self.learn_noise_levels = True
                self.variance_estimator = VarianceEstimator(size=(len(self.observed_burst), 1, 1, 1, 1)).to(observed_burst.device)

            else:
                self.shot_noise_level = meta_info['shot_noise_level']
                self.read_noise_level = meta_info['read_noise_level']
                self.variance_estimator = lambda f_pred_x0: f_pred_x0.clamp(min=0.0) * self.shot_noise_level + self.read_noise_level

        # Compute the rgb version of the burst,
        # to be used in PWCNet for optical flow estimation.
        # Run PWCNet to get an initial estimate of the optical flow,
        # then approximate it with a global affine transformation
        # and let the optimization start from there.
        postprocess = CameraPipeline().to(observed_burst.device).eval()
        self.pwcnet = PWCNet(
            load_pretrained=True,
        ).to(observed_burst.device).eval()
        with torch.no_grad():
            def my_grayscale(packed):
                # packed: (...,C,H,W)
                assert packed.shape[-3] == 3, "Expected 3 channels for RGB image, got {}".format(packed.shape[-3])
                tr = torch.tensor([0.2989, 0.5870, 0.1140], device=packed.device)
                gray = torch.einsum('...chw,c->...hw', packed, tr)
                # gray = packed.mean(dim=-3)
                return gray.unsqueeze(-3).expand_as(packed)

            # N,B,C,H,W = observed_burst.shape
            observed_burst_rgb = []
            estimated_flow = []
            for n in range(observed_burst.shape[0]):
                observed_burst_rgb.append(
                    postprocess.inverse(
                        image=demosaic_simple(observed_burst[n]),
                        smoothstep=self.smoothstep[n:n+1],
                        gamma=self.gamma[n:n+1],
                        cam2rgb=self.cam2rgb[n:n+1],
                        gains=self.gains[n:n+1],
                    )
                )
                estimated_flow.append(self._estimate_optical_flow(
                    my_grayscale(observed_burst_rgb[-1]),
                ))

            self.observed_burst_rgb = torch.stack(observed_burst_rgb, dim=0)
            self.estimated_flow = torch.stack(estimated_flow, dim=0)

        if self.compensate_NTIRE21_flow_bug:
            self.estimated_flow = self.estimated_flow - 1.5/(384/2)

        betas_init, model_input = self.approximate_flow_affine(self.estimated_flow)
        self.betas_init = betas_init.detach().clone().to(self.estimated_flow.device)
        self.model_input = model_input.detach().clone().to(self.estimated_flow.device)
        self.flow_shape = self.estimated_flow.shape
        self.betas = torch.nn.Parameter(self.betas_init.detach().clone(), requires_grad=True)
        
        # Here we manage all the optimizable parameters,
        # except the image itself which is optimized in the main loop.
        optim_params = [self.betas]
        if self.learn_noise_levels:
            optim_params += list(self.variance_estimator.parameters())
        self.optimizer = torch.optim.Adam(optim_params, lr=1e-3)

    @staticmethod
    @torch.no_grad()
    def normalize_pwcnet_flow(
        flow,
        align_corners=True,
        remove_bias_pwcnet=False
    ):
        assert flow.dim() == 4 and flow.size(1) == 2, "Flow should have shape (B, 2, H, W)"
        _, _, H, W = flow.size()

        if remove_bias_pwcnet:
            # Remove the bias
            flow[:, 0, :, :] /= (1 - 1/(W/4))
            flow[:, 1, :, :] /= (1 - 1/(H/4))

        if align_corners:
            tenHor = torch.linspace(-1.0, 1.0, flow.shape[3]).view(1, 1, 1, -1).expand(-1, -1, flow.shape[2], -1)
            tenVer = torch.linspace(-1.0, 1.0, flow.shape[2]).view(1, 1, -1, 1).expand(-1, -1, -1, flow.shape[3])
        else:
            tenHor = torch.linspace(-1.0 + (1.0 / flow.shape[3]), 1.0 - (1.0 / flow.shape[3]), flow.shape[3]).view(1, 1, 1, -1).expand(-1, -1, flow.shape[2], -1)
            tenVer = torch.linspace(-1.0 + (1.0 / flow.shape[2]), 1.0 - (1.0 / flow.shape[2]), flow.shape[2]).view(1, 1, -1, 1).expand(-1, -1, -1, flow.shape[3])

        backwarp_tenGrid = torch.cat([tenHor, tenVer], 1).cuda()

        flow = torch.cat([ flow[:, 0:1, :, :] / ((flow.shape[3] - 1.0) / 2.0), flow[:, 1:2, :, :] / ((flow.shape[2] - 1.0) / 2.0) ], 1)

        flow = backwarp_tenGrid + flow

        flow = flow.permute(0, 2, 3, 1)  # (B, H, W, 2)
        assert flow.shape == (flow.size(0), H, W, 2), "Flow should have shape (B, H, W, 2) after normalization"

        return flow

    @torch.no_grad()
    def _estimate_optical_flow(self, burst_rgb):
        """
        Estimate optical flow between the reference frame and other frames in the burst using PWCNet.
        args:
            burst_rgb: A torch tensor of shape [B, 3, h, w], representing a batch of RGB images.
        returns:
            flow: A torch tensor of shape [B, H, W, 2]
        """
        
        if not self.upscale_after_pwcnet:
            burst_rgb = torch.nn.functional.interpolate(
                burst_rgb,
                size=self.out_size,
                mode='bilinear',
                align_corners=True,
            )

        ref_frame = burst_rgb[0].expand(self.burst_size, -1, -1, -1).to('cuda')
        flow = self.pwcnet(ref_frame, burst_rgb).to('cuda')
        assert flow.shape[:2] == (self.burst_size, 2), "Optical flow output shape does not match expected shape: {}".format(flow.shape)

        # Set the flow of the reference frame to zero
        flow[0] = 0.0

        flow = self.normalize_pwcnet_flow(flow)

        if self.upscale_after_pwcnet:
            # Upscale flow to original image size
            flow = torch.nn.functional.interpolate(
                flow.permute(0, 3, 1, 2),
                size=self.out_size,
                mode='bilinear',
                align_corners=True,
            )
            flow = flow.permute(0, 2, 3, 1)

        assert flow.shape == (self.burst_size, self.out_size[0], self.out_size[1], 2), "Optical flow shape does not match expected shape: {}".format(flow.shape)
        return flow

    @staticmethod
    def approximate_flow_affine(flow):
        #################
        # Approximate the flow with a global affine transformation
        #################
        N, B, H, W, _ = flow.shape
        assert flow.shape == (N, B, H, W, 2)
        grid_y, grid_x = torch.meshgrid(torch.arange(H), torch.arange(W))
        grid = torch.stack((grid_x, grid_y), 2).double().unsqueeze(0)
        vgrid_x = grid[:, :, :, 0] / (W - 1)
        vgrid_y = grid[:, :, :, 1] / (H - 1)
        grid = torch.stack((vgrid_x, vgrid_y), dim=3)*2 - 1
        model_input = torch.cat([grid, torch.ones_like(grid[..., :1])], dim=3).double().cpu()
        model_input = model_input.unsqueeze(0).expand(N, B, -1, -1, -1)
        model_output = flow.double().cpu()

        model_input = model_input.reshape(N,B,H*W,3)
        model_output = model_output.reshape(N,B,H*W,2)
        betas = torch.linalg.lstsq(model_input, model_output).solution
        assert betas.shape == (N, B, 3, 2)
        return betas.float(), model_input.float()
        # residual = (model_input @ betas - model_output).reshape(H,W,2)
        flow = torch.einsum('nbij,nbjk->nbik', model_input, betas).to(flow.device).reshape(flow.shape)
        return flow

    def get_estimated_flow(self):
        if self.disable_affine_flow:
            return self.estimated_flow.clone().detach()
        # The flow of the first element of the burst should be the identity
        betas = self.betas + 0.0
        betas[:,0] = self.betas_init[:,0].clone().detach()#torch.eye(3, device=betas.device)[:, :2]
        return torch.einsum('nbij,nbjk->nbik', self.model_input, betas).reshape(self.flow_shape)

    def forward(self, img):
        # This module compute the forward model
        # and the associated loss.
        # input: img: an image tensor of shape (N, 3, H, W) in the range [0, 1]

        N, C, H, W = img.shape
        assert C == 3, "Input image must have 3 channels."

        f_pred_x0 = self.forward_operator.forward(
            img,
            self.get_estimated_flow(),
            self.smoothstep,
            self.gamma,
            self.rgb2cam,
            self.gains,
        )
        assert f_pred_x0.shape == self.observed_burst.shape, "Forward operator output shape does not match observed burst shape."

        if self.discard_border > 0:
            f_pred_x0 = f_pred_x0[..., self.discard_border:-self.discard_border, self.discard_border:-self.discard_border]
            observed_burst = self.observed_burst[..., self.discard_border:-self.discard_border, self.discard_border:-self.discard_border]
        else:
            observed_burst = self.observed_burst

        if not self.use_nll_loss:
            norm_vec = torch.linalg.vector_norm(f_pred_x0 - observed_burst, ord=2, dim=(-1,-2,-3))
        else:
            variance = self.variance_estimator(f_pred_x0)
            norm_vec = F.gaussian_nll_loss(f_pred_x0, observed_burst, variance, reduction='none').sum((-1,-2,-3))
        
        assert norm_vec.shape == self.observed_burst.shape[:2], "Norm vector shape does not match expected shape."
        norm = norm_vec.sum()
        return norm

    def step(self):
        if hasattr(self, 'optimizer'):
            self.optimizer.step()
            self.optimizer.zero_grad()

# def test_camera_pipeline_forward(batch, camera_pipeline):
#     from new_op import InverseCameraPipelineOperator
#     ziyao_camera_pipeline = InverseCameraPipelineOperator().to('cpu').eval()
#     out_mio = camera_pipeline.forward(batch[0], batch[1])
#     out_ref = []
#     for i in range(len(batch[0])):
#         rgb = batch[0][i].cpu()
#         rgb = rgb*2-1.0  # Adjust for ziyao's implementation
#         b = {k:v[i].cpu() for k,v in batch[1].items()}
#         out_ref.append(ziyao_camera_pipeline(rgb, b).squeeze(0))
#     out_ref = torch.stack(out_ref, dim=0).cuda()

#     # import matplotlib.pyplot as plt
#     # plt.scatter(out_mio.flatten().cpu().numpy(), out_ref.flatten().cpu().numpy(), s=1)
#     # plt.xlabel("My Camera Pipeline Output")
#     # plt.ylabel("Reference Camera Pipeline Output")
#     # plt.title("Camera Pipeline Forward Output Comparison")
#     # plt.plot([0,1],[0,1], 'r--')
#     # plt.show()
#     # print("Max absolute difference in camera pipeline forward outputs: ", torch.max(torch.abs(out_mio - out_ref)).item())
#     assert torch.allclose(out_mio, out_ref, atol=1e-6), "Camera pipeline inverse outputs do not match reference implementation!"

# def test_camera_pipeline_inverse(batch, camera_pipeline):
#     from camera_pipeline import process_linear_image_rgb
#     # Test the camera pipeline inverse operator
#     linear = torch.rand_like(batch[0]).to('cuda')
#     out_mio = camera_pipeline.inverse(linear, batch[1])
#     out_ref = []
#     for i in range(len(linear)):
#         l = linear[i].cpu()
#         b = {k:v[i].cpu() for k,v in batch[1].items()}
#         out_ref.append(process_linear_image_rgb(l, b, return_np=False))
#     out_ref = torch.stack(out_ref, dim=0).cuda()
#     assert torch.allclose(out_mio, out_ref, atol=1e-6), "Camera pipeline inverse outputs do not match reference implementation!"

if __name__ == "__main__":
    from dataset import SyntheticBurstVal
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt

    dataset = SyntheticBurstVal(root='/media/HDD2/ziyao/SynBurstVal')
    dataloader = DataLoader(dataset, batch_size=7, shuffle=False)
    batch_gt_linear, batch_meta_info, batch_burst, batch_flow, batch_burst_name = next(iter(dataloader))

    device = 'cuda'


    my_camera_pipeline = CameraPipeline().to(device).eval()
    batch_gt_linear = batch_gt_linear.to(device)
    batch_meta_info = {k:v.to(device) for k,v in batch_meta_info.items()}
    batch_burst = batch_burst.to(device)
    batch_flow = batch_flow.to(device)   

    batch_gt_rgb = my_camera_pipeline.inverse(batch_gt_linear, batch_meta_info)

    batch = [batch_gt_rgb, batch_meta_info, batch_burst, batch_flow]

    with torch.no_grad():
        # # Test the camera pipeline
        # test_camera_pipeline_forward(batch, my_camera_pipeline)
        # test_camera_pipeline_inverse(batch, my_camera_pipeline)

        # Test the burst warping
        burst_warping = BurstWarping().to(device).eval()
        out = burst_warping.forward(batch_gt_rgb, batch_flow)
        assert out.shape == (7, 14, 3, 384, 384), "Burst warping output shape does not match expected shape!"

        # Test the full NTIRE21 operator
        ntire21_operator = NTIRE21Operator().to(device).eval()

        out = ntire21_operator.forward(batch_gt_rgb, batch_flow, batch_meta_info)
        print("NTIRE21 operator output: ", out.shape, out.dtype, out.device, out.min().item(), out.max().item())
        print("Expected: ", batch_burst.shape, batch_burst.dtype, batch_burst.device, batch_burst.min().item(), batch_burst.max().item())

        # Add noise according to the NTIRE21 noise model
        noiser = Noiser().to(device).eval()
        out = noiser.forward(out, batch_meta_info['shot_noise_level'], batch_meta_info['read_noise_level'])


        plt.figure(figsize=(10,10))
        batch_idx = 1
        burst_idx = 0
        ch = 1
        img_ref = batch[2][batch_idx,burst_idx,ch].cpu().numpy()
        img_out = out[batch_idx,burst_idx,ch].cpu().numpy()
        vmin = min(img_ref.min(), img_out.min())
        vmax = max(img_ref.max(), img_out.max())
        plt.subplot(2,2,1)
        plt.title("Expected")
        plt.imshow(img_ref, cmap='gray', vmin=vmin, vmax=vmax)
        plt.subplot(2,2,2)
        plt.title("My NTIRE21 Operator Output")
        plt.imshow(img_out, cmap='gray', vmin=vmin, vmax=vmax)
        plt.subplot(2,1,2)
        plt.hist(img_out.flatten(), bins=100, range=(vmin-0.1, vmax+0.1))
        plt.hist(img_ref.flatten(), bins=100, range=(vmin-0.1, vmax+0.1))
        plt.show()
