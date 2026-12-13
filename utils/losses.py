import os
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
import torch.nn.functional as F
import torch.nn as nn
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from collections import OrderedDict
import matplotlib.pyplot as plt
import tqdm


def alignment_loss(student_out: torch.Tensor,
                   teacher_out: torch.Tensor,
                   center: torch.Tensor,
                   tau_s: float = 0.1,
                   tau_t: float = 0.04) -> torch.Tensor:
    t = F.normalize((teacher_out - center) / tau_t, dim=-1).detach()
    s = F.normalize(student_out / tau_s, dim=-1)
    return (1.0 - (s * t).sum(dim=-1)).mean()   # ∈ [0, 2]


def dino_loss(student_out, teacher_out, center, tau_s=0.1, tau_t=0.04):
    teacher_out = F.softmax((teacher_out - center) / tau_t, dim=-1).detach()
    student_out = F.log_softmax(student_out / tau_s, dim=-1)
    return -(teacher_out * student_out).sum(dim=-1).mean()


def rsd_loss(feat_teacher: torch.Tensor,
             feat_student: torch.Tensor,
             kappa: float = 1.0) -> torch.Tensor:
    ft = F.normalize(feat_teacher, dim=-1)
    fs = F.normalize(feat_student, dim=-1)
    rcc = ft.T @ fs                                    # (D, D)
    idt = torch.eye(rcc.shape[0], device=rcc.device)
    loss = (rcc - idt).pow(2)
    loss[~idt.bool()] *= kappa
    return loss.mean()


class ArcFaceHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, s: float = 30.0, m: float = 0.5):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(n_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)

    def get_logits(self, x: torch.Tensor,
                   labels: torch.Tensor | None = None) -> torch.Tensor:
        x_norm = F.normalize(x, dim=-1)
        W_norm = F.normalize(self.weight, dim=-1)
        cos_theta = (x_norm @ W_norm.T).clamp(-1 + 1e-7, 1 - 1e-7)  # (B, C)
 
        if labels is not None:
            theta = cos_theta.acos()
            theta[range(len(labels)), labels] += self.m
            return self.s * theta.cos()
        else:
            return self.s * cos_theta

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, dim=-1)
        W_norm = F.normalize(self.weight, dim=-1)

        cos_theta = (x_norm @ W_norm.T).clamp(-1 + 1e-7, 1 - 1e-7)  # (B, n_classes)
        theta     = cos_theta.acos()

        theta[range(len(labels)), labels] += self.m

        logits = self.s * theta.cos()
        return F.cross_entropy(logits, labels)


def hinton_kd_loss(student_logits: torch.Tensor,
                   teacher_logits: torch.Tensor,
                   temperature: float = 4.0) -> torch.Tensor:
    T = temperature
    p_teacher = F.softmax(teacher_logits.detach() / T, dim=-1)
    log_p_student = F.log_softmax(student_logits / T, dim=-1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (T ** 2)

def at_loss(t_feat: torch.Tensor,
            s_feat: torch.Tensor,
            p: float = 2.0) -> torch.Tensor:
    at_t = attention_map(t_feat, p)
    at_s = attention_map(s_feat, p)

    if at_t.shape != at_s.shape:
        H_t = int(at_t.shape[1] ** 0.5)
        H_s = int(at_s.shape[1] ** 0.5)
        at_s_2d = at_s.view(at_s.shape[0], 1, H_s, H_s)
        at_s_2d = F.interpolate(at_s_2d, size=(H_t, H_t),
                                mode='bilinear', align_corners=False)
        at_s = at_s_2d.flatten(1)
        at_s = F.normalize(at_s, p=2, dim=1)

    return (at_t - at_s).pow(2).mean()


def attention_map(feat: torch.Tensor, p: float = 2.0) -> torch.Tensor:
    a = feat.abs().pow(p).sum(dim=1)
    a = a.flatten(1)
    return F.normalize(a, p=2, dim=1)
