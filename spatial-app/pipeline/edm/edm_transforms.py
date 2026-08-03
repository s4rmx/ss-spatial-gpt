"""Minimal image-tuple transforms for EDM inference."""

from __future__ import annotations

import numpy as np
import torch
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode


def get_tuple_transform_ops(resize=None, normalize=True, unscale=False):
    ops = []
    if resize:
        ops.append(TupleResize(resize))
    if normalize:
        ops.append(TupleToTensorScaled())
        ops.append(
            TupleNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )
    else:
        if unscale:
            ops.append(TupleToTensorUnscaled())
        else:
            ops.append(TupleToTensorScaled())
    return TupleCompose(ops)


class ToTensorScaled:
    def __call__(self, im):
        if not isinstance(im, torch.Tensor):
            arr = np.array(im, dtype=np.float32).transpose((2, 0, 1))
            arr /= 255.0
            return torch.from_numpy(arr)
        return im


class TupleToTensorScaled:
    def __init__(self):
        self.to_tensor = ToTensorScaled()

    def __call__(self, im_tuple):
        return [self.to_tensor(im) for im in im_tuple]


class ToTensorUnscaled:
    def __call__(self, im):
        return torch.from_numpy(np.array(im, dtype=np.float32).transpose((2, 0, 1)))


class TupleToTensorUnscaled:
    def __init__(self):
        self.to_tensor = ToTensorUnscaled()

    def __call__(self, im_tuple):
        return [self.to_tensor(im) for im in im_tuple]


class TupleResize:
    def __init__(self, size, mode=InterpolationMode.BICUBIC):
        self.size = size
        self.resize = transforms.Resize(size, mode, antialias=True)

    def __call__(self, im_tuple):
        return [self.resize(im) for im in im_tuple]


class TupleNormalize:
    def __init__(self, mean, std):
        self.normalize = transforms.Normalize(mean=mean, std=std)

    def __call__(self, im_tuple):
        return [self.normalize(im) for im in im_tuple]


class TupleCompose:
    def __init__(self, transforms_list):
        self.transforms = transforms_list

    def __call__(self, im_tuple):
        for t in self.transforms:
            im_tuple = t(im_tuple)
        return im_tuple
