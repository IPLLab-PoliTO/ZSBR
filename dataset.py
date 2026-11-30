import torch
import torch.nn.functional as F
import cv2
import numpy as np
import os
import pickle as pkl

class SyntheticBurstVal(torch.utils.data.Dataset):
    def __init__(self, root, burst_size=14):
        self.root = root

        assert os.path.isdir(root), "Root directory does not exist: {}".format(root)
        assert os.path.isdir(os.path.join(root, 'bursts')), "Bursts directory does not exist in root: {}".format(root)
        assert os.path.isdir(os.path.join(root, 'gt')), "GT directory does not exist in root: {}".format(root)

        burst_paths = sorted(os.listdir(os.path.join(root, 'bursts')))
        gt_paths = sorted(os.listdir(os.path.join(root, 'gt')))
        
        self.burst_size = burst_size
        self.length = len(burst_paths)

        assert len(burst_paths) == len(gt_paths), "Number of bursts and GT images do not match: {} vs {}".format(len(burst_paths), len(gt_paths))
        self.out_size = (384, 384)

    def __len__(self):
        return self.length

    def _read_burst(self, index):
        # Check how many images are in the burst folder
        burst_folder = '{}/bursts/{:04d}'.format(self.root, index)
        image_files = sorted(os.listdir(burst_folder))

        burst = []
        for image_file in image_files:
            im = cv2.imread(os.path.join(burst_folder, image_file), cv2.IMREAD_UNCHANGED)
            im_t = torch.from_numpy(im.astype(np.float32)).permute(2, 0, 1).float() / (2**14)
            burst.append(im_t)
        burst = torch.stack(burst, 0)

        # Cut the burst to the specified burst size if necessary
        if burst.shape[0] > self.burst_size:
            burst = burst[:self.burst_size]

        return burst

    def _read_gt_image(self, index):
        gt = cv2.imread('{}/gt/{:04d}/im_rgb.png'.format(self.root, index), cv2.IMREAD_UNCHANGED)
        gt_t = (torch.from_numpy(gt.astype(np.float32)) / 2 ** 14).permute(2, 0, 1).float()
        return gt_t

    def _read_meta_info(self, index):
        with open('{}/gt/{:04d}/meta_info.pkl'.format(self.root, index), "rb") as input_file:
            meta_info = pkl.load(input_file)

        return meta_info

    def __getitem__(self, index):
        """
        Generates a synthetic burst
        args:
            index: Index of the burst

        returns:
            gt: GT image, a torch tensor of shape [3, 384, 384]
            meta_info: A dictionary containing the meta information of the burst
            burst: LR RAW burst, a torch tensor of shape
                    [14, 4, 48, 48]
                    The 4 channels correspond to 'R', 'G', 'G', and 'B' values in the RGGB bayer mosaick.
            seq_name: Name of the burst sequence
        """
        
        # Open the GT image
        gt_linear = self._read_gt_image(index)
        assert gt_linear.shape == (3, 384, 384), "GT image shape does not match the expected shape: {}".format(gt_linear.shape)

        # Open the meta information
        meta_info = self._read_meta_info(index)
        assert isinstance(meta_info, dict), "Meta information is not a dictionary"

        assert set(meta_info.keys()) == {'rgb2cam', 'cam2rgb', 'rgb_gain', 'red_gain', 'blue_gain', 'smoothstep', 'gamma', 'shot_noise_level', 'read_noise_level', 'frame_num'}
        assert torch.allclose(meta_info['rgb2cam'] @ meta_info['cam2rgb'], torch.eye(3), atol=1e-6)

        # Precompute gains
        gains = torch.tensor([1.0 / meta_info['red_gain'], 1.0, 1.0 / meta_info['blue_gain']]) / meta_info['rgb_gain']
        meta_info['gains'] = gains.reshape(3,1,1)

        # Adjust some meta_info entries to be correct shape
        meta_info['smoothstep'] = torch.tensor(meta_info['smoothstep']).bool().reshape(1,1,1)
        meta_info['gamma'] = torch.tensor(meta_info['gamma']).bool().reshape(1,1,1)
        meta_info['shot_noise_level'] = torch.tensor(meta_info['shot_noise_level']).reshape(1,1,1,1)
        meta_info['read_noise_level'] = torch.tensor(meta_info['read_noise_level']).reshape(1,1,1,1)


        # Open the burst
        burst = self._read_burst(index)
        assert burst.shape == (self.burst_size, 4, 48, 48), "Burst shape does not match the expected shape: {}".format(burst.shape)

        return gt_linear, meta_info, burst, "{:04d}".format(index)

class SyntheticBurstDenoising(torch.utils.data.Dataset):
    def __init__(self, root, burst_size=8):
        self.root = root
        assert burst_size <= 8, "Burst size cannot be larger than 8 for the denoising dataset: {}".format(burst_size)
        self.burst_size = burst_size
        self.out_size = (256, 256)

        assert os.path.isdir(root), "Root directory does not exist: {}".format(root)

        # Pre-read the whole dataset
        truths = []
        noisys = []
        sig_reads = []
        sqrt_sig_shots = []
        for filename in ['1.npz','2.npz','4.npz','8.npz']:
            assert os.path.isfile(os.path.join(root, filename)), "Burst file {} does not exist in root: {}".format(filename, os.path.join(root, filename))
            a = np.load(os.path.join(root, filename))
            
            assert set(a.keys()) == {'truth', 'noisy', 'white_level', 'sig_read', 'sqrt_sig_shot'}
            assert a['truth'].shape == (100, 256, 256, 3)
            assert (a['truth'] >= 0).all() and (a['truth'] <= 1).all()
            assert a['noisy'].shape == (100, 256, 256, 8, 3)
            assert a['white_level'].shape == (100,)
            assert np.allclose(a['white_level'],1)
            assert a['sig_read'].shape == (100,)
            assert np.allclose(a['sig_read'],a['sig_read'][0])
            assert a['sqrt_sig_shot'].shape == (100,)
            assert np.allclose(a['sqrt_sig_shot'],a['sqrt_sig_shot'][0])

            # Keep only the images with the highest level of noise
            shot_noise_level = a['sqrt_sig_shot']**2
            if shot_noise_level[0] < 0.03:
                continue
            
            truths.append(a['truth'])
            noisys.append(a['noisy'])
            sig_reads.append(a['sig_read'])
            sqrt_sig_shots.append(a['sqrt_sig_shot'])
        truths = np.concatenate(truths, axis=0)
        noisys = np.concatenate(noisys, axis=0)[:,:,:,:self.burst_size,:]
        sig_reads = np.concatenate(sig_reads, axis=0)
        sqrt_sig_shots = np.concatenate(sqrt_sig_shots, axis=0)

        self.truths = torch.from_numpy(truths).permute(0, 3, 1, 2).float()
        self.noisys = torch.from_numpy(noisys).permute(0, 3, 4, 1, 2).float()
        self.read_noise_level = torch.from_numpy(sig_reads**2).float()
        self.shot_noise_level = torch.from_numpy(sqrt_sig_shots**2).float()

        # assert len(self.truths) == len(self.noisys) == len(self.read_noise_level) == len(self.shot_noise_level) == 400
        
        self.out_size = (256, 256)

    def __len__(self):
        return len(self.truths)
    
    def __getitem__(self, index):
        gt = self.truths[index] # (3, 256, 256)
        noisy_burst = self.noisys[index] # (self.burst_size, 3, 256, 256)

        meta_info = {}
        meta_info['gains'] = torch.ones((3,1,1), dtype=torch.float32)

        # Adjust some meta_info entries to be correct shape
        meta_info['smoothstep'] = torch.full((1,1,1), False, dtype=torch.bool)
        meta_info['gamma'] = torch.full((1,1,1), True, dtype=torch.bool)

        meta_info['rgb2cam'] = torch.eye(3)
        meta_info['cam2rgb'] = torch.eye(3)

        meta_info['shot_noise_level'] = self.shot_noise_level[index].reshape(1,1,1,1)
        meta_info['read_noise_level'] = self.read_noise_level[index].reshape(1,1,1,1)

        return gt, meta_info, noisy_burst, "{:04d}".format(index)

class RealBurstVal(torch.utils.data.Dataset):
    def __init__(self, root, burst_size=14):
        self.root = root

        assert os.path.isdir(root), "Root directory does not exist: {}".format(root)
        self.captures_folder = sorted(os.listdir(os.path.join(root)))
        assert len(self.captures_folder) == 882, "Number of capture folders does not match expected number: {}".format(len(self.captures_folder))
        
        self.burst_size = burst_size
        self.length = len(self.captures_folder)
        self.out_size = (640, 640)

    def __len__(self):
        return self.length

    # @staticmethod
    # def parse_meta_info(meta_info: dict):
    #     assert set(meta_info.keys()) == {'black_level', 'cam_wb', 'daylight_wb', 'color_matrix', 'exif_data', 'crop_info', 'norm_factor'}
    #     new_meta_info = {}
    #     new_meta_info['black_level'] = np.array(meta_info['black_level'])
    #     new_meta_info['cam_wb'] = np.array(meta_info['cam_wb'])
    #     new_meta_info['daylight_wb'] = np.array(meta_info['daylight_wb'])
    #     new_meta_info['color_matrix'] = np.array(meta_info['color_matrix'])
    #     # new_meta_info['exif_data'] = meta_info['exif_data']
    #     # new_meta_info['crop_info'] = meta_info['crop_info']
    #     new_meta_info['norm_factor'] = np.array(meta_info['norm_factor'])
    #     return new_meta_info


    # def _read_burst(self, index):
    #     base_path = os.path.join(self.root, self.captures_folder[index])
    #     assert os.path.isdir(base_path), "Capture folder does not exist: {}".format(base_path)

    #     burst = []
    #     meta_data = {
    #         'cam_wb': [],
    #         'daylight_wb': [],
    #         'color_matrix': [],
    #         'light_factor': []
    #     }
    #     for i in range(self.burst_size):
    #         burst_folder = os.path.join(base_path, 'samsung_{:02d}'.format(i))
    #         burst_img = os.path.join(burst_folder, 'im_raw.png')
    #         burst_pkl = os.path.join(burst_folder, 'meta_info.pkl')
    #         assert os.path.isfile(burst_img), "Burst image does not exist: {}".format(burst_img)
    #         assert os.path.isfile(burst_pkl), "Burst meta info does not exist: {}".format(burst_pkl)
    #         im_raw = cv2.imread(burst_img, cv2.IMREAD_UNCHANGED)
    #         im_raw = np.transpose(im_raw, (2, 0, 1)).astype(np.int16)
    #         im_raw = torch.from_numpy(im_raw)
    #         with open(burst_pkl, "rb") as input_file:
    #             meta_data_i = pkl.load(input_file)
    #             assert set(meta_data_i.keys()) == {'black_level', 'cam_wb', 'daylight_wb', 'color_matrix', 'exif_data', 'crop_info', 'norm_factor'}, "Meta information keys do not match expected keys: {}".format(set(meta_data_i.keys()))
    #             for k in ['cam_wb', 'daylight_wb', 'color_matrix']:
    #                 meta_data[k].append(meta_data_i[k])

    #             # Compute a light_factor accounting for the exposure, iso and f_number
    #             exposure_time = meta_data_i['exif_data']['Image ExposureTime'].values[0].decimal()
    #             iso = meta_data_i['exif_data']['Image ISOSpeedRatings'].values[0]
    #             f_number = meta_data_i['exif_data']['Image FNumber'].values[0].decimal()
    #             light_factor = exposure_time * iso / (f_number ** 2)
    #             meta_data['light_factor'].append(light_factor)

    #         # Do the preprocessing as described in:
    #         # https://github.com/goutamgmb/NTIRE21_BURSTSR/blob/e2f13638b31d1e9530d3487581f11d387ea267c0/datasets/burstsr_dataset.py#L33
    #         # https://github.com/goutamgmb/NTIRE21_BURSTSR/blob/e2f13638b31d1e9530d3487581f11d387ea267c0/datasets/burstsr_dataset.py#L54
    #         assert np.allclose(meta_data_i['black_level'], 0), "Black level is not zero: {}".format(meta_data_i['black_level'])
    #         assert meta_data_i['norm_factor'] == 1023.0, "Norm factor is not 1023.0: {}".format(meta_data_i['norm_factor'])
    #         im_raw = im_raw / 1023.0

    #         burst.append(im_raw)

    #     burst = torch.stack(burst, 0)

    #     meta_data['cam_wb'] = torch.tensor(meta_data['cam_wb'])
    #     meta_data['daylight_wb'] = torch.tensor(meta_data['daylight_wb'])
    #     meta_data['color_matrix'] = torch.tensor(meta_data['color_matrix'])
    #     meta_data['light_factor'] = torch.tensor(meta_data['light_factor'])

    #     assert meta_data['color_matrix'].shape == (self.burst_size, 3, 4), "Color matrix shape does not match expected shape: {}".format(meta_data['color_matrix'].shape)
    #     assert torch.allclose(meta_data['color_matrix'][:,:,-1], torch.zeros(self.burst_size, 3), atol=1e-6), "Last column of color matrix is not all zeros: {}".format(meta_data['color_matrix'][:,:,-1])
    #     meta_data['color_matrix'] = meta_data['color_matrix'][:,:,:3]

    #     return burst, meta_data

    @staticmethod
    def bradford_adaptation_matrix(src_white_xyz, dst_white_xyz):
        M = np.array([[ 0.8951,  0.2664, -0.1614],
                    [-0.7502,  1.7135,  0.0367],
                    [ 0.0389, -0.0685,  1.0296]], dtype=np.float64)
        M_inv = np.linalg.inv(M)
        src_cone = M @ src_white_xyz
        dst_cone = M @ dst_white_xyz
        D = np.diag(dst_cone / src_cone)
        return M_inv @ D @ M

    @staticmethod
    def compute_cam_to_linear_srgb(forward_matrix1):
        """
        Build ONE matrix: camera RGB (WB-applied) -> linear sRGB (D65).
        forward_matrix1: cameraRGB -> XYZ(D50)
        """
        forward_matrix1 = np.asarray(forward_matrix1, dtype=np.float64).reshape(3, 3)

        # XYZ(D50) -> XYZ(D65)
        D50 = np.array([0.96422, 1.0, 0.82521], dtype=np.float64)
        D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
        A = RealBurstVal.bradford_adaptation_matrix(D50, D65)

        # XYZ(D65) -> linear sRGB(D65)
        M_xyz_to_srgb = np.array([[ 3.2406, -1.5372, -0.4986],
                                [-0.9689,  1.8758,  0.0415],
                                [ 0.0557, -0.2040,  1.0570]], dtype=np.float64)

        # Combined
        return M_xyz_to_srgb @ A @ forward_matrix1

    def _read_burst(self, index):
        base_path = os.path.join(self.root, self.captures_folder[index])
        assert os.path.isdir(base_path), "Capture folder does not exist: {}".format(base_path)

        burst = []
        meta_data = {
            'gains': [],
            'cam2rgb': [],
            'rgb2cam': [],
        }
        for i in range(self.burst_size):
            burst_folder = os.path.join(base_path, 'samsung_{:02d}'.format(i))
            burst_img = os.path.join(burst_folder, 'im_raw.png')
            burst_pkl = os.path.join(burst_folder, 'meta_info.pkl')
            assert os.path.isfile(burst_img), "Burst image does not exist: {}".format(burst_img)
            assert os.path.isfile(burst_pkl), "Burst meta info does not exist: {}".format(burst_pkl)
            im_raw = cv2.imread(burst_img, cv2.IMREAD_UNCHANGED)
            im_raw = np.transpose(im_raw, (2, 0, 1)).astype(np.int16)
            im_raw = torch.from_numpy(im_raw)
            with open(burst_pkl, "rb") as input_file:
                meta_data_i = pkl.load(input_file)
                assert set(meta_data_i.keys()) == {'black_level', 'cam_wb', 'daylight_wb', 'color_matrix', 'exif_data', 'crop_info', 'norm_factor'}, "Meta information keys do not match expected keys: {}".format(set(meta_data_i.keys()))
                
                exif_data = meta_data_i["exif_data"]

                # ForwardMatrix1 (0xC714): camera RGB -> XYZ D50
                forward_matrix1 = np.array(
                    [m.decimal() for m in exif_data["Image Tag 0xC714"].values],
                    dtype=np.float64
                ).reshape(3, 3)

                cam_to_rgb = RealBurstVal.compute_cam_to_linear_srgb(forward_matrix1)

                black_level_4 = np.array(
                    [m.decimal() for m in exif_data["Image BlackLevel"].values],
                    dtype=np.float64
                ).reshape(4, 1, 1)

                white_level = np.array(
                    [m for m in exif_data["Image Tag 0xC61D"].values],
                )
                assert white_level.dtype == np.int64, f"Expected white level to be uint64, got {white_level.dtype}"
                assert white_level.size == 1, f"Expected white level to be a single scalar, got array of shape {white_level.shape}"
                white_level = float(white_level[0])
                
                gains = np.array(
                    [m.decimal() for m in exif_data["Image Tag 0xC628"].values],
                    dtype=np.float64
                )

            # 1) black subtract + normalize
            im_raw = (im_raw - black_level_4) / np.maximum(white_level - black_level_4, 1.0)
            im_raw = np.clip(im_raw, 0.0, 1.0)

            meta_data['gains'].append(torch.from_numpy(gains))
            meta_data['cam2rgb'].append(torch.from_numpy(cam_to_rgb))
            meta_data['rgb2cam'].append(torch.from_numpy(np.linalg.inv(cam_to_rgb)))

            burst.append(im_raw)

        burst = torch.stack(burst, 0).float()
        meta_data['gains'] = torch.stack(meta_data['gains'], 0).unsqueeze(-1).unsqueeze(-1).float()
        meta_data['cam2rgb'] = torch.stack(meta_data['cam2rgb'], 0).float()
        meta_data['rgb2cam'] = torch.stack(meta_data['rgb2cam'], 0).float()
        return burst, meta_data

    def _read_gt_image(self, index):
        base_path = os.path.join(self.root, self.captures_folder[index])
        assert os.path.isdir(base_path), "Capture folder does not exist: {}".format(base_path)
        gt_img = os.path.join(base_path, 'canon/im_raw.png')
        gt_pkl = os.path.join(base_path, 'canon/meta_info.pkl')
        assert os.path.isfile(gt_img), "gt image does not exist: {}".format(gt_img)
        assert os.path.isfile(gt_pkl), "gt meta info does not exist: {}".format(gt_pkl)
        
        im_raw = cv2.imread(gt_img, cv2.IMREAD_UNCHANGED)
        im_raw = np.transpose(im_raw, (2, 0, 1)).astype(np.int16)
        im_raw = torch.from_numpy(im_raw)

        with open(gt_pkl, "rb") as input_file:
            meta_data = pkl.load(input_file)
            assert set(meta_data.keys()) == {'black_level', 'cam_wb', 'daylight_wb', 'rgb_xyz_matrix', 'xyz_srgb_matrix', 'exif_data', 'norm_factor'}, "GT meta information keys do not match expected keys: {}".format(set(meta_data.keys()))

            meta_data['black_level'] = torch.tensor(meta_data['black_level'])
            meta_data['cam_wb'] = torch.tensor(meta_data['cam_wb'])
            meta_data['daylight_wb'] = torch.tensor(meta_data['daylight_wb'])
            meta_data['rgb_xyz_matrix'] = torch.tensor(meta_data['rgb_xyz_matrix'])

            assert meta_data['rgb_xyz_matrix'].shape == (4, 3), "RGB to XYZ matrix shape does not match expected shape: {}".format(meta_data['rgb_xyz_matrix'].shape)
            assert torch.allclose(meta_data['rgb_xyz_matrix'][-1,:], torch.tensor([0.0, 0.0, 0.0])), "Last row of RGB to XYZ matrix is not all zeros: {}".format(meta_data['rgb_xyz_matrix'][-1,:])
            meta_data['rgb_xyz_matrix'] = meta_data['rgb_xyz_matrix'][:3,:]

            meta_data['xyz_srgb_matrix'] = torch.tensor(meta_data['xyz_srgb_matrix'])


            assert meta_data['norm_factor'] == 16383.0, "Norm factor is not 16383.0: {}".format(meta_data['norm_factor'])
            meta_data.pop('norm_factor')

            # Compute a light_factor accounting for the exposure, iso and f_number
            exposure_time = meta_data['exif_data']['EXIF ExposureTime'].values[0].decimal()
            iso = meta_data['exif_data']['EXIF ISOSpeedRatings'].values[0]
            f_number = meta_data['exif_data']['EXIF FNumber'].values[0].decimal()
            light_factor = exposure_time * iso / (f_number ** 2)
            meta_data['light_factor'] = torch.tensor(light_factor)


        # Do the preprocessing as described in:
        # https://github.com/goutamgmb/NTIRE21_BURSTSR/blob/e2f13638b31d1e9530d3487581f11d387ea267c0/datasets/burstsr_dataset.py#L142
        # https://github.com/goutamgmb/NTIRE21_BURSTSR/blob/e2f13638b31d1e9530d3487581f11d387ea267c0/datasets/burstsr_dataset.py#L162
        im_raw = im_raw - meta_data['black_level'].reshape(3, 1, 1)
        im_raw = im_raw / 16383.0

        # Clean unnecessary meta information to save memory
        meta_data.pop('black_level')
        meta_data.pop('exif_data')

        return im_raw, meta_data

    def __getitem__(self, index):
        """
        Generates a synthetic burst
        args:
            index: Index of the burst

        returns:
            gt: GT image, a torch tensor of shape [3, 384, 384]
            meta_info: A dictionary containing the meta information of the burst
            burst: LR RAW burst, a torch tensor of shape
                    [14, 4, 48, 48]
                    The 4 channels correspond to 'R', 'G', 'G', and 'B' values in the RGGB bayer mosaick.
            seq_name: Name of the burst sequence
        """
        
        # Open the GT image
        gt_linear, gt_meta_info = self._read_gt_image(index)
        assert gt_linear.shape == (3, 640, 640), "GT image shape does not match the expected shape: {}".format(gt_linear.shape)

        # Open the burst and meta information
        burst, burst_meta_info = self._read_burst(index)
        assert burst.shape == (self.burst_size, 4, 80, 80), "Burst shape does not match the expected shape: {}".format(burst.shape)
        assert isinstance(burst_meta_info, dict), "Meta information is not a dictionary"
        # assert set(meta_info.keys()) == {'rgb2cam', 'cam2rgb', 'rgb_gain', 'red_gain', 'blue_gain', 'smoothstep', 'gamma', 'shot_noise_level', 'read_noise_level', 'frame_num'}
        # assert torch.allclose(meta_info['rgb2cam'] @ meta_info['cam2rgb'], torch.eye(3), atol=1e-6)

        # # Precompute gains
        # gains = torch.tensor([1.0 / meta_info['red_gain'], 1.0, 1.0 / meta_info['blue_gain']]) / meta_info['rgb_gain']
        # meta_info['gains'] = gains.reshape(3,1,1)

        # # Adjust some meta_info entries to be correct shape
        # meta_info['smoothstep'] = torch.tensor(meta_info['smoothstep']).bool().reshape(1,1,1)
        # meta_info['gamma'] = torch.tensor(meta_info['gamma']).bool().reshape(1,1,1)
        # meta_info['shot_noise_level'] = torch.tensor(meta_info['shot_noise_level']).reshape(1,1,1,1)
        # meta_info['read_noise_level'] = torch.tensor(meta_info['read_noise_level']).reshape(1,1,1,1)

        burst_meta_info['smoothstep'] = torch.full((1,1,1), False, dtype=torch.bool)
        burst_meta_info['gamma'] = torch.full((1,1,1), True, dtype=torch.bool)

        assert burst_meta_info['gains'].shape == (self.burst_size, 3, 1, 1), "Gains shape does not match expected shape: {}".format(burst_meta_info['gains'].shape)
        # TODO: The gains are different across burst frames! This introduces at most 0.7% relative error.
        burst_meta_info['gains'] = burst_meta_info['gains'].mean(0)

        assert burst_meta_info['cam2rgb'].shape == (self.burst_size, 3, 3), "Color matrix shape does not match expected shape: {}".format(burst_meta_info['cam2rgb'].shape)
        assert burst_meta_info['rgb2cam'].shape == (self.burst_size, 3, 3), "Color matrix shape does not match expected shape: {}".format(burst_meta_info['cam2rgb'].shape)
        assert torch.allclose(burst_meta_info['cam2rgb'][[0]], burst_meta_info['cam2rgb'], atol=1e-6), "cam2rgb matrices are not all the same across burst frames"
        assert torch.allclose(burst_meta_info['rgb2cam'][[0]], burst_meta_info['rgb2cam'], atol=1e-6), "rgb2cam matrices are not all the same across burst frames"
        burst_meta_info['cam2rgb'] = burst_meta_info['cam2rgb'][0]
        burst_meta_info['rgb2cam'] = burst_meta_info['rgb2cam'][0]

        return (gt_linear, gt_meta_info), burst_meta_info, burst, "{:04d}".format(index)


if __name__ == "__main__":
    dataset = SyntheticBurstVal(root='/media/HDD2/ziyao/SynBurstVal')
    print("Dataset length: ", len(dataset))

    for i in range(5): #range(len(dataset)):
        gt_linear, meta_info, burst, burst_name = dataset[i]
        print("Burst name: ", burst_name)
        print("\t GT shape: ", gt_linear.shape)
        print("\t Burst shape: ", burst.shape)
        print("\t Meta info keys: ", meta_info.keys())

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=7, shuffle=False)
    batch = next(iter(dataloader))

    assert batch[0].shape == (7, 3, 384, 384), "Batch GT shape does not match expected shape: {}".format(batch[0].shape)
    assert batch[2].shape == (7, 14, 4, 48, 48), "Batch burst shape does not match expected shape: {}".format(batch[2].shape)
    assert isinstance(batch[1], dict), "Batch meta info is not a dictionary"
    for k in batch[1].keys():
        assert isinstance(batch[1][k],torch.Tensor), "Batch meta info key {} is not a tensor".format(k)
        assert batch[1][k].shape[0] == 7, "Batch meta info key {} does not have batch size 7: {}".format(k, batch[1][k].shape)


        