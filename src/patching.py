"""EMPatches utilities for high-resolution patch extraction."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Iterable


class Patches:
    def __init__(self, imgs, indices):
        self.imgs = list(imgs)
        self.old_imgs = None
        self._EM_indices = indices

    def is_updated(self) -> bool:
        return self.old_imgs is not None


class EMPatches:
    def extract_patches(self, img, patchsize, overlap=None, stride=None):
        height, width = img.shape[0], img.shape[1]
        window_size_x = min(patchsize, width)
        window_size_y = min(patchsize, height)

        if stride is not None:
            step_x, step_y = stride, stride
        elif overlap is not None:
            overlap_x = int(math.floor(window_size_x * overlap))
            overlap_y = int(math.floor(window_size_y * overlap))
            step_x = window_size_x - overlap_x
            step_y = window_size_y - overlap_y
        else:
            step_x = step_y = 1

        last_x = width - window_size_x
        last_y = height - window_size_y
        x_offsets = list(range(0, last_x + 1, step_x))
        y_offsets = list(range(0, last_y + 1, step_y))
        if not x_offsets or x_offsets[-1] != last_x:
            x_offsets.append(last_x)
        if not y_offsets or y_offsets[-1] != last_y:
            y_offsets.append(last_y)

        img_patches, indices = [], []
        for x_offset in x_offsets:
            for y_offset in y_offsets:
                if img.ndim >= 3:
                    patch = img[
                        slice(y_offset, y_offset + window_size_y),
                        slice(x_offset, x_offset + window_size_x),
                    ]
                else:
                    patch = img[
                        slice(y_offset, y_offset + window_size_y),
                        slice(x_offset, x_offset + window_size_x),
                    ]
                img_patches.append(patch)
                indices.append((y_offset, y_offset + window_size_y, x_offset, x_offset + window_size_x))

        return img_patches, indices
