import os
import io
import time
import torch
import random
import csv
import requests
import numpy as np
import h5py
import xarray as xr
from torch import nn
from torch.utils.data import Dataset
import albumentations as A
import fsspec
import timm
from torchvision import datasets, transforms

from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2
import wandb, tqdm

import torchvision
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torchvision.ops import MLP

from multiprocessing import Manager
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import datetime
from pathlib import Path
import tempfile
import shutil
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA

from mapminer import models




class LeJEPA(nn.Module):
    def __init__(self, out_dims=128):
        super().__init__()
        self.encoder = models.DINOv3(architecture="vit-s", pretrained=True)
        self.mlp = MLP(384, [2048, 2048, out_dims], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        """
        x : shape (N, V, C, H, W)
        out : shape (N, V, D,H/16,W/16)
        """
        N, V, C, H, W = x.shape
        x = x.reshape(N * V, C, H, W)
        x = self.encoder.model.forward_features(x)['x_norm_clstoken']

        proj = self.mlp(x.reshape(-1, x.shape[1]))

        if len(x.shape) > 2:
            _, Dx, H, W = x.shape
            _, Dp = proj.shape
            proj = proj.reshape(N, V, Dp, H, W)
            x = x.reshape(N, V, Dx, H, W)
        else:
            proj = proj.reshape(N, V, -1)
            x = x.reshape(N, V, -1)

        return x, proj


class LeJEPA_noproj(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = models.DINOv3(architecture="vit-s", pretrained=True)

    def forward(self, x):
        N, V, C, H, W = x.shape
        x = x.reshape(N * V, C, H, W)
        emb = self.encoder.model.forward_features(x)['x_norm_clstoken']
        emb = emb.reshape(N, V, -1)
        return emb, emb


class StudentWithProjector(nn.Module):
    def __init__(self, arch: str, n_classes: int, teacher_dim: int, pretrained: bool = True):
        super().__init__()
        backbone, student_dim = self._build_backbone(arch, pretrained)
        self.backbone    = backbone
        self.fc          = nn.Linear(student_dim, n_classes)
        hidden_dim       = student_dim * 2
        self.projector   = nn.Sequential(
            nn.Linear(student_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, teacher_dim),
        )
        self.student_dim = student_dim
        self.teacher_dim = teacher_dim

    @staticmethod
    def _build_backbone(arch, pretrained):
        if arch == "resnet50":
            weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            m = torchvision.models.resnet50(weights=weights)
            dim = m.fc.in_features      # 2048
            m.fc = nn.Identity()
        elif arch == "resnet18":
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.resnet18(weights=weights)
            dim = m.fc.in_features      # 512
            m.fc = nn.Identity()
        elif arch == "mobilenetv2":
            weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.mobilenet_v2(weights=weights)
            dim = m.classifier[1].in_features  # 1280
            m.classifier = nn.Identity()
        elif arch == "mobilenetv3":
            weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.mobilenet_v3_small(weights=weights)
            dim = m.classifier[0].in_features  # 576
            m.classifier = nn.Identity()
        else:
            raise ValueError(f"Nieznana architektura: {arch}")
        return m, dim

    def forward(self, x):
        feat    = self.backbone(x)          # (B, student_dim)
        logits  = self.fc(feat)             # (B, n_classes)
        proj    = self.projector(feat)      # (B, teacher_dim)
        return logits, feat, proj

class StudentWithAT(nn.Module):
    def __init__(self, arch: str, n_classes: int, pretrained: bool = True):
        super().__init__()
        self.arch        = arch
        self.feat_maps   = {}   # klucz → tensor (B, C, H, W)
        self._hooks      = []

        backbone, feat_dim, at_layers = self._build(arch, pretrained)
        self.backbone  = backbone
        self.feat_dim  = feat_dim
        self.at_layers = at_layers          # nazwy warstw zwracanych przez hooki
        self.fc        = nn.Linear(feat_dim, n_classes)

        self._register_hooks()

    @staticmethod
    def _build(arch, pretrained):
        if arch == "resnet50":
            w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            m = torchvision.models.resnet50(weights=w)
            dim = m.fc.in_features
            m.fc = nn.Identity()
            layers = ["layer1", "layer2", "layer3", "layer4"]

        elif arch == "resnet18":
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.resnet18(weights=w)
            dim = m.fc.in_features
            m.fc = nn.Identity()
            layers = ["layer1", "layer2", "layer3", "layer4"]

        elif arch == "mobilenetv2":
            w = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.mobilenet_v2(weights=w)
            dim = m.classifier[1].in_features
            m.classifier = nn.Identity()
            # co czwarty blok z 19 bloków features
            layers = [f"features.{i}" for i in [4, 8, 12, 18]]

        elif arch == "mobilenetv3":
            w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.mobilenet_v3_small(weights=w)
            dim = m.classifier[0].in_features
            m.classifier = nn.Identity()
            layers = [f"features.{i}" for i in [1, 3, 6, 11]]

        else:
            raise ValueError(f"Nieznana architektura: {arch}")

        return m, dim, layers

    def _register_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.feat_maps.clear()

        for name in self.at_layers:
            module = self._get_submodule(name)
            if module is None:
                print(f"[AT] Ostrzeżenie: nie znaleziono warstwy {name}")
                continue

            def make_hook(n):
                def hook(_, __, output):
                    if not isinstance(output, torch.Tensor):
                        output = output[0]
                    self.feat_maps[n] = output
                return hook

            h = module.register_forward_hook(make_hook(name))
            self._hooks.append(h)

    def _get_submodule(self, name: str):
        obj = self.backbone
        for part in name.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj

    def forward(self, x):
        self.feat_maps.clear()
        feat   = self.backbone(x)       # (B, feat_dim)
        logits = self.fc(feat)          # (B, n_classes)
        return logits, feat, dict(self.feat_maps)


class ViTAttentionExtractor:
    def __init__(self, model, block_ids=(2, 5, 8, 11)):
        self.model      = model
        self.block_ids  = list(block_ids)
        self.feat_maps  = {}
        self._hooks     = []
        self._register()

    def _register(self):
        m = self.model.model
        if hasattr(m, "num_register_tokens") and m.num_register_tokens > 0:
            self._n_reg = m.num_register_tokens
        elif hasattr(m, "num_registers"):
            self._n_reg = m.num_registers
        elif hasattr(m, "register_tokens"):
            self._n_reg = m.register_tokens.shape[1]
        else:
            patch_size = getattr(m, "patch_size", 14)
            img_size   = 224
            n_patches  = (img_size // patch_size) ** 2   # 256 dla patch_size=14 → 16x16; 196 dla 14x14
            if hasattr(m, "patch_embed") and hasattr(m.patch_embed, "num_patches"):
                n_patches = m.patch_embed.num_patches
            self._n_reg = 4
            print(f"[ViTAttentionExtractor] Nie znaleziono num_register_tokens, "
                  f"przyjmuję n_reg={self._n_reg}. Jeśli błąd, ustaw ręcznie.")

        print(f"[ViTAttentionExtractor] num_register_tokens = {self._n_reg}")

        blocks = self.model.model.blocks
        for idx in self.block_ids:
            def make_hook(i):
                def hook(_, __, output):
                    if isinstance(output, (tuple, list)):
                        output = output[0]
                    patch_tokens = output[:, 1 + self._n_reg:, :]  # (B, N_patches, C)
                    B, N, C = patch_tokens.shape
                    H = W = int(N ** 0.5)
                    if H * W != N:
                        raise RuntimeError(
                            f"Liczba patch tokenów ({N}) nie jest kwadratem po "
                            f"odrzuceniu {self._n_reg} register tokenów. "
                            f"Sprawdź atrybut num_register_tokens w modelu."
                        )
                    self.feat_maps[i] = patch_tokens.permute(0, 2, 1).reshape(B, C, H, W)
                return hook
            h = blocks[idx].register_forward_hook(make_hook(idx))
            self._hooks.append(h)

    @torch.no_grad()
    def extract(self, img_norm: torch.Tensor) -> dict:
        self.feat_maps.clear()
        self.model.model.forward_features(img_norm)
        return dict(self.feat_maps)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()