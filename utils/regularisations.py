import os
import torch
import numpy as np
import csv
import tqdm
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import v2
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from mapminer import models



class SIGReg(torch.nn.Module):
    def __init__(self, knots=17, device='cpu'):
        super().__init__()
        self.device = device
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        N, V = proj.shape[:2]
        proj = proj.reshape(N, V, -1).transpose(0, 1)
        A = torch.randn(proj.size(-1), 256, device=self.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2) * (256 / proj.size(-2))
        return statistic



class IMQKSDReg(torch.nn.Module):
    def __init__(self, c=1.0, beta=-0.5, device='cpu'):
        super().__init__()
        self.c = c
        self.beta = beta

    def forward(self, proj):
        N, V = proj.shape[:2]
        proj = proj.reshape(N, V, -1).transpose(0, 1)
        D = proj.size(-1)
        A = torch.randn(D, 256, device=proj.device)
        A = A / (A.norm(p=2, dim=0) + 1e-8)
        proj = proj @ A
        x = proj.mean(0)
        sx = -x
        diff = x.unsqueeze(1) - x.unsqueeze(0)
        dist_sq = diff.pow(2).sum(-1)
        K = (self.c + dist_sq).pow(self.beta)
        coeff = 2 * self.beta * (self.c + dist_sq).pow(self.beta - 1)
        grad_K = coeff.unsqueeze(-1) * (-diff)
        
        t1 = K * (sx.unsqueeze(1) * sx.unsqueeze(0)).sum(-1)
        t2 = (sx.unsqueeze(1) * grad_K).sum(-1)
        t3 = (sx.unsqueeze(0) * grad_K).sum(-1)
        t3 = -t3
        coeff2 = 4 * self.beta * (self.beta - 1) * dist_sq * (self.c + dist_sq).pow(self.beta - 2)
        t4 = x.shape[-1] * coeff + coeff2

        ksd = t1 + t2 + t3 + t4
        ksd = (ksd**2).mean()
        return ksd


class VICReg(torch.nn.Module):
    def __init__(self, gamma: float = 1.0, mu: float = 25.0,
                 nu: float = 1.0, eps: float = 1e-4):
        super().__init__()
        self.gamma = gamma
        self.mu    = mu
        self.nu    = nu
        self.eps   = eps
 
    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        N, V, D = proj.shape[0], proj.shape[1], proj.shape[-1]
        z = proj.reshape(N, V, -1).mean(dim=1)          # (N, D)
 
        z = z - z.mean(dim=0)                           # (N, D)
 
        std = z.var(dim=0, unbiased=True).add(self.eps).sqrt()  # (D,)
        loss_var = torch.relu(self.gamma - std).mean()
 
        cov = (z.T @ z) / (N - 1)                       # (D, D)
 
        mask = ~torch.eye(D, dtype=torch.bool, device=z.device)
        loss_cov = cov[mask].pow(2).sum() / D
 
        return self.mu * loss_var + self.nu * loss_cov