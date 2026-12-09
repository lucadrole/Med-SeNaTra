import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision import transforms, tv_tensors
import lightning.pytorch as pl
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .transforms import gamma_and_brightness, add_gaussian_noise, _crop_or_pad_3d

import numpy as np
import h5py

def build_train_transforms(img_size, input_mode='single_channel', verbose=False, intensity_augmentation=False, gaussian_noise=True,):
    '''
    Transforms for training, returns function that takes mask and img.
    NOTE: Elastic deforms in the training loop

    ``gaussian_noise`` gates the additive-noise op *within* the intensity block
    (it only has any effect when ``intensity_augmentation`` is True). Turn it off
    for reconstruction: there the target is the augmented input itself, so noise
    corrupts the target too and the model is asked to reproduce an unpredictable
    field. For a proper denoising setup, keep it off here and enable the task's
    own denoising option (which corrupts only the input, not the target).
    '''
        
    if verbose:
        print("build_train_transforms called with:")
        print(f"  img_size: {img_size}")
        print(f"  input_mode: {input_mode}")
 
    if isinstance(img_size, int):
        resize_size = (img_size, img_size)
    else:
        resize_size = img_size
 
    # Geometric transforms (to be applied jointly to image and mask)
    ## these are the "easy ones"
    geom = v2.Compose([
        v2.Resize(resize_size),
        v2.RandomAffine(
            degrees=10,
            translate=(0.1, 0.1),
            scale=(0.8, 1.2),
            interpolation=transforms.InterpolationMode.BILINEAR,  # image
        ),
    ])

    if intensity_augmentation:
        ops = [v2.Lambda(gamma_and_brightness)]
        if gaussian_noise:
            ops.append(v2.Lambda(add_gaussian_noise))
        intensity = v2.Compose(ops)
    else:
        intensity = v2.Identity()
 
    
    def apply(image, mask):
        # image: Tensor [C,H,W] or [H,W]
        # mask:  Tensor [H,W] (class ids) or [1,H,W]                     
        mask = tv_tensors.Mask(mask)  # tells v2 "this is a mask"
 
        # Apply geometry jointly (v2 will use nearest for Mask automatically)
        image, mask = geom(image, mask)
        # Apply image-only intensity transforms
        image = intensity(image)
                
        if image.ndim == 2:
            image = image.unsqueeze(0)  # [1,H,W]
        if input_mode == 'replicate_channels' and image.shape[0] == 1:
            image = image.repeat(3,1,1)  # [3,H,W]
            
            # if imagenet_rgb_norm:
            #     # Apply ImageNet RGB normalisation
            #     imagenet_mean = torch.tensor([0.485, 0.456, 0.406], dtype=image.dtype, device=image.device).view(3,1,1)
            #     imagenet_std = torch.tensor([0.229, 0.224, 0.225], dtype=image.dtype, device=image.device).view(3,1,1)
            #     image = (image - imagenet_mean) / (imagenet_std + 1e-6)
 
        return image, mask
 
    return apply

def build_val_transforms(img_size, input_mode='single_channel', verbose=False):
    
    if verbose:
        print("build_val_transforms called with:")
        print(f"  img_size: {img_size}")
        print(f"  input_mode: {input_mode}")
    
    geom = v2.Compose([
        v2.Resize(img_size),
        v2.CenterCrop(img_size),
    ])
 
        
    def apply(image, mask):
        mask = tv_tensors.Mask(mask)
        image, mask = geom(image, mask)
        if image.ndim == 2:
            image = image.unsqueeze(0)  # [1,H,W]
        if input_mode == 'replicate_channels' and image.shape[0] == 1:
            image = image.repeat(3,1,1)  # [3,H,W]
 
        return image, mask
 
    return apply

def build_volume_transforms(img_size, input_mode='single_channel', verbose=False):
    """
    Transforms for 3D volumes that will be used as batches.
    Returns function that takes (images, labels) where images is [D, H, W] and labels is [D, H, W]
    Output will be [D, C, H, W] ready to be used as a batch.
    """
    
    if verbose:
        print("build_volume_transforms called with:")
        print(f"  img_size: {img_size}")
        print(f"  input_mode: {input_mode}")
    
    # Geometric transforms
    geom = v2.Compose([
        v2.Resize(img_size),
        v2.CenterCrop(img_size),
    ])
    
    # Intensity transforms
    
    def apply(images, labels):
        # images: Tensor [D, H, W]
        # labels: Tensor [D, H, W]
        
        # Add channel dim: [D, H, W] -> [D, 1, H, W]
        if images.ndim == 3:
            images = images.unsqueeze(1)  # [D, 1, H, W]
        
        # Process each slice through geometric transforms
        transformed_images = []
        transformed_labels = []
        for i in range(images.shape[0]):
            img_slice = images[i]  # [1, H, W] or [C, H, W]
            label_slice = labels[i]  # [H, W]
            
            label_mask = tv_tensors.Mask(label_slice)
            img_slice, label_mask = geom(img_slice, label_mask)
            
            transformed_images.append(img_slice)
            transformed_labels.append(label_mask)
        
        images = torch.stack(transformed_images, dim=0)  # [D, C, H, W]
        labels = torch.stack(transformed_labels, dim=0)  # [D, H, W]
        
        
        # Handle channel replication for the entire batch
        if input_mode == 'replicate_channels' and images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)  # [D, 1, H, W] -> [D, 3, H, W]
                    
        return images, labels
    
    return apply

def build_volume_3d_transforms(
    mode="train",                  # "train" or "val"
    volume_input_mode="crop",      # "crop" (random/centre sub-volume), "whole" (resize whole vol), or "full" (uncropped, for sliding-window eval)
    crop_size=None,                # (D, H, W) target when volume_input_mode == "crop"
    whole_size=None,               # (D, H, W) resize target ("whole"), or in-plane base for "crop"
    input_mode="single_channel",   # or "replicate_channels"
    intensity_augmentation=False,
    gaussian_noise=True,           # gate additive noise inside the intensity block
):
    """3D volumetric transform: maps (D,H,W) image + (D,H,W) label →
    (C,D,H,W) image + (D,H,W) label, ready to stack into a (B,C,D,H,W) batch.

    The intensity augmentations are the same element-wise ops used in 2D
    (gamma/brightness, gaussian noise, contrast inversion); geometry is a 3D
    resize/crop with trilinear (image) / nearest (label) interpolation.
    """
    train = (mode == "train")
    if volume_input_mode == "crop":
        assert crop_size is not None, "crop_size (D,H,W) required for volume_input_mode='crop'"
        crop_size = tuple(int(s) for s in crop_size)
    if whole_size is not None:
        whole_size = tuple(int(s) for s in whole_size)
    if volume_input_mode == "whole":
        assert whole_size is not None, "whole_size (D,H,W) required for volume_input_mode='whole'"

    def apply(image, label):
        # image, label: (D, H, W)
        img5 = image.float()[None, None]              # (1,1,D,H,W)
        lab5 = label.float()[None, None]              # (1,1,D,H,W)

        if volume_input_mode == "whole":
            img5 = F.interpolate(img5, size=whole_size, mode="trilinear", align_corners=False)
            lab5 = F.interpolate(lab5, size=whole_size, mode="nearest")
        elif volume_input_mode == "full":
            # full, un-cropped volume (used for sliding-window evaluation);
            # optional resize only, no cropping
            if whole_size is not None:
                img5 = F.interpolate(img5, size=whole_size, mode="trilinear", align_corners=False)
                lab5 = F.interpolate(lab5, size=whole_size, mode="nearest")
        else:  # crop
            if whole_size is not None:                # optional resize before cropping
                img5 = F.interpolate(img5, size=whole_size, mode="trilinear", align_corners=False)
                lab5 = F.interpolate(lab5, size=whole_size, mode="nearest")
            img5, lab5 = _crop_or_pad_3d(img5, lab5, crop_size, random_crop=train)

        img = img5[0]                                 # (1, D, H, W)
        lab = lab5[0, 0].long()                       # (D, H, W)

        # geometric flips (train only) — flip along any spatial axis
        Warning("Geometric transform not implmeneted yet")

        # intensity augmentations (train only) — element-wise, dimension-agnostic
        if train and intensity_augmentation:
            img = gamma_and_brightness(img)
            if gaussian_noise:
                img = add_gaussian_noise(img)

        
        if input_mode == "replicate_channels" and img.shape[0] == 1:
            img = img.repeat(3, 1, 1, 1)              # (3, D, H, W)

        return img, lab

    return apply

class HDF5Dataset(Dataset):
    """Custom Dataset for loading data from HDF5 files. 2D"""
    def __init__(self, 
                 hdf5_path, 
                 indices=None, 
                 num_volumes=None, 
                 finetune_volume_indices=None,
                 transforms=None,
                 volume_transforms=None,
                 data_key='images',
                 label_key='labels',
                 volume_depth=256,
                 dataset_name=None,
                 verbose=True,
                ):
            """
            Args (edit):
            hdf5_path: Path to .hdf5 file
            indices: Optional indices or slice to subset the dataset
            num_volumes: Optional number of volumes to use (alternative to indices)
            finetune_volume_indices: Optional list of volume indices to use
            transforms: Optional transform to apply to images
            data_key: Key for images in HDF5 file (default: 'images')
            label_key: Key for labels in HDF5 file (default: 'labels')
            volume_depth: Depth of the volume for 3D data (default: 256)
            """

            super().__init__()
            self.hdf5_path = hdf5_path
            self.transforms = transforms
            self.volume_transforms = volume_transforms
            self.data_key = data_key
            self.label_key = label_key
            self.volume_depth = volume_depth
            self._file = None
            self.dataset_name = dataset_name
        

            with h5py.File(self.hdf5_path, "r") as f:
                self._n_total = f[self.data_key].shape[0]
            
            # optionally select subset - specify number of volumes
            if num_volumes is not None:
                max_volumes = self._n_total // volume_depth
                if num_volumes > max_volumes:
                    raise ValueError(
                        f"num_volumes={num_volumes} but dataset only has {max_volumes} volumes."
                    )
                finetune_volume_indices = list(range(num_volumes))
            
            # --- Volume selection: keep all slices of each selected volume ---
            if finetune_volume_indices is not None:
                max_volumes = self._n_total // volume_depth
                slice_indices = []
                for vol_idx in finetune_volume_indices:
                    if vol_idx < 0 or vol_idx >= max_volumes:
                        raise IndexError(
                            f"Volume index {vol_idx} out of range. "
                            f"Dataset has {max_volumes} volumes (indices 0-{max_volumes - 1})."
                        )
                    vol_start = vol_idx * volume_depth
                    slice_indices.extend(range(vol_start, vol_start + volume_depth))
                indices = np.array(slice_indices, dtype=np.int64)
                if verbose:
                    print(
                        f"Using volume indices {finetune_volume_indices}, "
                        f"all {volume_depth} slices per volume, total {len(indices)} slices."
                    )

            # --- Normalise `indices` into self.indices ---
            if indices is None:
                self.indices = None
            elif isinstance(indices, slice):
                self.indices = indices
            else:
                if isinstance(indices, torch.Tensor):
                    indices = indices.detach().cpu().numpy()
                indices = np.asarray(indices).astype(np.int64)
                indices = np.where(indices < 0, indices + self._n_total, indices)
                if (indices < 0).any() or (indices >= self._n_total).any():
                    raise IndexError("Some indices are out of bounds for the dataset.")
                self.indices = indices

    def __len__(self):
        """Number of slices in the dataset: the full file, or the size of the
        selected subset (slice range or explicit indices)."""
        if self.indices is None:
            length = self._n_total
        elif isinstance(self.indices, slice):
            length = len(range(*self.indices.indices(self._n_total)))
        else:
            length = len(self.indices)
        return length
    
    def volume_length(self):
        return len(self) // self.volume_depth

    def _get_file(self):
        # Lazily open one HDF5 handle per process (safe for DataLoader workers).
        if self._file is None:
            self._file = h5py.File(self.hdf5_path, "r")
        return self._file

    def _map_index(self, idx):
        """Map a virtual dataset index to the real HDF5 index it refers to,
        accounting for any active subset."""
        if self.indices is None:
            return int(idx)
        if isinstance(self.indices, slice):
            start, stop, step = self.indices.indices(self._n_total)
            real = start + idx * step
            if real >= stop:
                raise IndexError("Index out of range for the sliced dataset.")
            return int(real)
        else:
            return int(self.indices[idx])

    
    def __getitem__(self, idx):
        
        real_idx = self._map_index(idx)
        f = self._get_file()
        image = f[self.data_key][real_idx]
        label = f[self.label_key][real_idx]
 
        image = torch.as_tensor(image).float()
        label = torch.as_tensor(label).long()
        
        if image.ndim == 2:
            image = image.unsqueeze(0)   # [1, H, W]
 
        # Apply transforms
        if self.transforms is not None:
            image, label = self.transforms(image, label)

        return image, label

    def get_volume(self, volume_idx):
        """Return an entire volume as (D, [C], H, W) image + (D, H, W) label.

        Used for volume-level Dice: gathers the `volume_depth` contiguous slices of
        volume `volume_idx` (respecting any active subset) and applies
        `volume_transforms`, which yields (D, C, H, W) images ready to batch.
        """
        f = self._get_file()
        virtual_start_idx = volume_idx * self.volume_depth
        real_start_idx = self._map_index(virtual_start_idx)
        real_end_idx = real_start_idx + self.volume_depth
        images = f[self.data_key][real_start_idx:real_end_idx]
        labels = f[self.label_key][real_start_idx:real_end_idx]

        images = torch.as_tensor(images).float()  # [D, H, W] or [D, C, H, W]
        labels = torch.as_tensor(labels).long()   # [D, H, W]

        if self.volume_transforms is not None:
            images, labels = self.volume_transforms(images, labels)

        return images, labels

    def __del__(self):
        try:
            if self._file is not None:
                self._file.close()
        except Exception:
            pass

class Volume3DDataset(Dataset):
    """Volumetric counterpart of HDF5Dataset for 3D SeNaTra training/eval.

    The HDF5 file stores 2D slices contiguously per volume (volume v occupies rows
    [v*volume_depth : (v+1)*volume_depth]); this dataset reconstructs full volumes
    and yields a single item per volume:
        image: (C, D, H, W) float
        label: (D, H, W)    long
    `transform_3d` (see build_volume_3d_transforms) handles resize/crop + augmentation.
    """

    def __init__(self, hdf5_path, volume_depth=256, transform_3d=None,
                 full_transform_3d=None,
                 data_key='images', label_key='labels',
                 volume_indices=None, num_volumes=None, dataset_name=None):
        self.hdf5_path = hdf5_path
        self.volume_depth = volume_depth
        self.transform_3d = transform_3d
        # transform used by get_volume() for whole-volume (sliding-window) eval:
        # no cropping, optional resize + normalisation only
        self.full_transform_3d = full_transform_3d
        self.data_key = data_key
        self.label_key = label_key
        self.dataset_name = dataset_name
        self._file = None

        with h5py.File(self.hdf5_path, "r") as f:
            n_total = f[self.data_key].shape[0]
        max_volumes = n_total // volume_depth

        if volume_indices is not None and num_volumes is not None:
            raise ValueError("Specify only one of 'volume_indices' or 'num_volumes'.")
        if volume_indices is not None:
            self.volume_indices = list(volume_indices)
        elif num_volumes is not None:
            if num_volumes > max_volumes:
                raise ValueError(f"num_volumes={num_volumes} but file has {max_volumes} volumes.")
            self.volume_indices = list(range(num_volumes))
        else:
            self.volume_indices = list(range(max_volumes))
        for v in self.volume_indices:
            if v < 0 or v >= max_volumes:
                raise IndexError(f"Volume index {v} out of range (0-{max_volumes - 1}).")

    def __len__(self):
        return len(self.volume_indices)

    def volume_length(self):
        return len(self)

    def _get_file(self):
        if self._file is None:
            self._file = h5py.File(self.hdf5_path, 'r')
        return self._file

    def __getitem__(self, idx):
        vol_idx = self.volume_indices[idx]
        f = self._get_file()
        start = vol_idx * self.volume_depth
        end = start + self.volume_depth
        images = torch.as_tensor(f[self.data_key][start:end]).float()  # (D, H, W)
        labels = torch.as_tensor(f[self.label_key][start:end]).long()  # (D, H, W)
        # collapse any stored channel axis (file may store (D, C, H, W))
        if images.ndim == 4:
            images = images[:, 0] if images.shape[1] == 1 else images.mean(1)
        if self.transform_3d is not None:
            images, labels = self.transform_3d(images, labels)
        else:
            images = images.unsqueeze(0)  # (1, D, H, W)
        return images, labels

    def get_volume(self, idx):
        """Return the full, un-cropped volume for sliding-window evaluation.

        image: (C, D, H, W) float, label: (D, H, W) long. Uses `full_transform_3d`
        (resize/normalise only, no crop) so the model can be evaluated over the entire
        volume rather than a single centre crop.
        """
        vol_idx = self.volume_indices[idx]
        f = self._get_file()
        start = vol_idx * self.volume_depth
        end = start + self.volume_depth
        images = torch.as_tensor(f[self.data_key][start:end]).float()  # (D, H, W)
        labels = torch.as_tensor(f[self.label_key][start:end]).long()  # (D, H, W)
        if images.ndim == 4:
            images = images[:, 0] if images.shape[1] == 1 else images.mean(1)
        tf = self.full_transform_3d if self.full_transform_3d is not None else self.transform_3d
        if tf is not None:
            images, labels = tf(images, labels)
        else:
            images = images.unsqueeze(0)  # (1, D, H, W)
        return images, labels

    def __del__(self):
        try:
            if self._file is not None:
                self._file.close()
        except Exception:
            pass


class BiomedDataModule(pl.LightningDataModule):
    "For now just HCP compatible. I am follinwg the datamodule structure from lighting"
    
    def __init__(self,
                 train_path,
                 volume_depth=256,
                 finetune_vol_num = None, # if not None, will use only the first finetune_vol_num volumes for training
                 finetune_volume_indices = None,
                 val_path = None,
                 val_path_2 = None,
                 val_2_name = "t2", # name for the second val set, used in logging
                 shuffle_val=False,
                 batch_size=256,
                 num_workers=8,
                 img_size=256,
                 data_key='images',
                 label_key='labels',
                 input_mode = 'single_channel', # 'single_channel' or 'replicate_channels'
                 compute_volume_dice = False,
                 intensity_augmentation = False,
                 gaussian_noise = True,   # additive noise inside the intensity block; turn off for reconstruction
                 test_path = None,
                 test_path_2 = None,
                 test_2_name = "t2",
                 # --- 3D volumetric mode (default off → unchanged 2D slice behaviour) ---
                 volumetric = False,
                 volume_input_mode = "crop",   # "crop" or "whole"
                 crop_size = None,             # (D, H, W) for volume_input_mode="crop"
                 whole_size = None,            # (D, H, W) for "whole" (or in-plane base for "crop")
    ):
        super().__init__()

        self.save_hyperparameters()

        self.volumetric = volumetric
        self.volume_input_mode = volume_input_mode
        self.crop_size = crop_size
        self.whole_size = whole_size

        self.train_path = train_path
        self.volume_depth = volume_depth
        self.finetune_vol_num = finetune_vol_num
        self.finetune_volume_indices = finetune_volume_indices
        self.val_path = val_path
        self.shuffle_val = shuffle_val
        self.val_path_2 = val_path_2
        self.val_2_name = val_2_name
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.img_size = img_size
        self.data_key = data_key
        self.label_key = label_key

        self.input_mode = input_mode
        self.compute_volume_dice = compute_volume_dice
        self.intensity_augmentation = intensity_augmentation
        self.gaussian_noise = gaussian_noise
        self.test_path = test_path
        self.test_path_2 = test_path_2
        self.test_2_name = test_2_name
        self.train_dataset = None
        self.val_dataset = None
        self.val_dataset_2 = None
        self.test_dataset = None
        self.test_dataset_2 = None

    def prepare_data(self):
        pass  
 
    def _setup_volumetric(self, stage):
        """3D volumetric setup: one (C,D,H,W) item per reconstructed volume."""

        common = dict(volume_input_mode=self.volume_input_mode, crop_size=self.crop_size,
                      whole_size=self.whole_size, input_mode=self.input_mode)
        train_tf = build_volume_3d_transforms(
            mode="train", intensity_augmentation=self.intensity_augmentation,
            gaussian_noise=self.gaussian_noise,
            **common)
        eval_tf = build_volume_3d_transforms(mode="val", **common)
        # whole-volume transform for sliding-window evaluation (no crop, resize+norm only)
        full_tf = build_volume_3d_transforms(
            mode="val", volume_input_mode="full", crop_size=None,
            whole_size=self.whole_size, input_mode=self.input_mode,
        )

        def _make(path, tf, name=None):
            return Volume3DDataset(
                path, volume_depth=self.volume_depth, transform_3d=tf,
                full_transform_3d=full_tf,
                data_key=self.data_key, label_key=self.label_key,
                volume_indices=self.finetune_volume_indices, num_volumes=self.finetune_vol_num,
                dataset_name=name,
            )

        if stage in (None, 'fit', 'validate'):
            self.train_dataset = _make(self.train_path, train_tf)
            if self.val_path is not None:
                self.val_dataset = _make(self.val_path, eval_tf)
            if self.val_path_2 is not None:
                self.val_dataset_2 = _make(self.val_path_2, eval_tf, name=self.val_2_name)
        elif stage == 'test':
            if self.test_path is not None:
                self.test_dataset = _make(self.test_path, eval_tf)
            if self.test_path_2 is not None:
                self.test_dataset_2 = _make(self.test_path_2, eval_tf, name=self.test_2_name)
        else:
            raise NotImplementedError("Stage not implemented in setup().")

    def setup(self, stage=None):
        # multi gpu

        if self.volumetric:
            return self._setup_volumetric(stage)

        if stage in (None, 'fit', 'validate'):
            train_tf = build_train_transforms(
                self.img_size, input_mode=self.input_mode,
                intensity_augmentation=self.intensity_augmentation,
                gaussian_noise=self.gaussian_noise,
            )
            val_tf = build_val_transforms(self.img_size, input_mode=self.input_mode)

            self.train_dataset = HDF5Dataset(
                self.train_path,
                transforms=train_tf,
                indices=None,
                data_key=self.data_key,
                label_key=self.label_key,
                num_volumes=self.finetune_vol_num,
                finetune_volume_indices=self.finetune_volume_indices,
                volume_depth=self.volume_depth,
                )

            volume_tf = (
                build_volume_transforms(self.img_size, input_mode=self.input_mode)
                if self.compute_volume_dice else None
            )
            
            if self.val_path is not None:
                self.val_dataset = HDF5Dataset(
                    self.val_path,
                    transforms=val_tf,
                    volume_transforms=volume_tf,
                    data_key=self.data_key,
                    label_key=self.label_key,
                    volume_depth=self.volume_depth,
                )
            if self.val_path_2 is not None:
                self.val_dataset_2 = HDF5Dataset(
                    self.val_path_2,
                    dataset_name=self.val_2_name,
                    transforms=val_tf,
                    volume_transforms=volume_tf,
                    data_key=self.data_key,
                    label_key=self.label_key,
                    volume_depth=self.volume_depth,
                    )
        elif stage == 'test':
            val_tf = build_val_transforms(self.img_size, input_mode=self.input_mode)
            volume_tf = build_volume_transforms(self.img_size, input_mode=self.input_mode)
            if self.test_path is not None:
                self.test_dataset = HDF5Dataset(
                    self.test_path,
                    transforms=val_tf,
                    volume_transforms=volume_tf,
                    data_key=self.data_key,
                    label_key=self.label_key,
                    volume_depth=self.volume_depth,    
                )
            if self.test_path_2 is not None:
                self.test_dataset_2 = HDF5Dataset(
                    self.test_path_2,
                    dataset_name=self.test_2_name,
                    transforms=val_tf,
                    volume_transforms=volume_tf,
                    data_key=self.data_key,
                    label_key=self.label_key,
                    volume_depth=self.volume_depth,    
                )
        else:
            raise NotImplementedError("Stage not implemented in setup().")

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=len(self.train_dataset) >= self.batch_size,
        )
    def val_dataloader(self):
        if self.val_dataset is None:
            return None
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=bool(self.shuffle_val),
            num_workers=0,  # HDF5 files don't work well with multiprocessing - use main process only
            drop_last=False,
        )
    def test_dataloader(self):
        if self.test_dataset is None:
            return None
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            drop_last=False,
        )




                







