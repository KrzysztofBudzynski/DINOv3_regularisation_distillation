#!/usr/bin/env python
# coding: utf-8
import os
from sklearn.model_selection import train_test_split
import torch

torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import argparse
import tqdm
from utils.functions import load_encoder, build_dataset
from mapminer import models

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--dataset",    default="rp2k")
parser.add_argument("-g", "--gpu",        default="0")
parser.add_argument("-m", "--model",      default=None, help="ścieżka do enkodera (None = pretrained)")
parser.add_argument("-t", "--tag",        default=None)
parser.add_argument("-c", "--classifier", default=None, help="ścieżka do zapisanego klasyfikatora (pomija trening)")
parser.add_argument("--epochs",           type=int,   default=100)
parser.add_argument("--lr",               type=float, default=1e-4)
parser.add_argument("--batch_size",       type=int,   default=256)
parser.add_argument("-u", "--unseen", action="store_true")
parser.add_argument("--ood",          type=float, default=None,
                    help="Ewaluacja na klasach OOD – dopełnienie class_fraction (seed=42). "
                         "Np. --ood 0.7 ewaluuje na 30%% klas niewybranych przez class_fraction=0.7.")
parser.add_argument("--class_fraction", type=float, default=1.0,
                    help="Ułamek klas używanych do treningu (0 < x ≤ 1.0, seed=42).")
parser.add_argument("--output_dir",   type=str, default="../modele/lp/")

args = parser.parse_args()

if args.ood is not None and args.unseen:
    raise ValueError("--ood i --unseen są wzajemnie wykluczające się.")
if args.ood is not None and not (0.0 < args.ood < 1.0):
    raise ValueError("--ood musi być w przedziale (0, 1), np. --ood 0.7")
if not (0.0 < args.class_fraction <= 1.0):
    raise ValueError("--class_fraction musi być w przedziale (0, 1]")

DEVICE      = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
DATA_ROOT   = "/data/rp2k_no_duplicates_N_50_M_120" if args.dataset == "rp2k" else "/data/imagenet100"
TEST        = args.dataset == "rp2k"
TAG         = args.tag or (args.model.split("/")[-1].split(".")[:-1] if args.model else "dinov3_baseline")
NUM_WORKERS = 4

# Wyznacz podzbiór klas (class_fraction lub ood)
_all_classes = sorted([
    c for c in os.listdir(os.path.join(DATA_ROOT, "train"))
    if os.path.isdir(os.path.join(DATA_ROOT, "train", c))
])

def _select_classes(fraction):
    rng = np.random.default_rng(42)
    n = max(1, int(round(len(_all_classes) * fraction)))
    return sorted(rng.choice(_all_classes, size=n, replace=False).tolist())

if args.ood is not None:
    # OOD: klasy NIE wybrane przez class_fraction=args.ood
    selected = set(_select_classes(args.ood))
    class_subset = sorted(c for c in _all_classes if c not in selected)
    print(f"Tryb: OOD | class_fraction={args.ood:.2f} | "
          f"Klas treningowych: {len(selected)} | Klas OOD: {len(class_subset)}")
elif args.class_fraction < 1.0:
    class_subset = _select_classes(args.class_fraction)
    print(f"Tryb: class_fraction={args.class_fraction:.2f} | Klas: {len(class_subset)}/{len(_all_classes)}")
else:
    class_subset = None
    print(f"Tryb: {'unseen' if args.unseen else 'standardowy'} | Klas: {len(_all_classes)}")

from torchvision import transforms as T
from torch.utils.data import ConcatDataset

_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
])

if args.ood is not None:
    # Buduj loadery ręcznie – tylko klasy OOD z folderu test, z remapowaniem etykiet
    from torchvision import datasets as D
    test_full = D.ImageFolder(os.path.join(DATA_ROOT, "test"), transform=_transform)

    ood_class_set = set(class_subset)
    allowed_test_idx = {
        idx for cls, idx in test_full.class_to_idx.items()
        if cls in ood_class_set
    }
    ood_kept = [i for i, (_, lbl) in enumerate(test_full.samples)
                if lbl in allowed_test_idx]
    sorted_ood_idx = sorted(allowed_test_idx)
    remap_ood = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(sorted_ood_idx)}

    ood_labels = np.array([remap_ood[test_full.targets[i]] for i in ood_kept])

    class _RemappedOOD(torch.utils.data.Dataset):
        def __init__(self, dataset, indices, remap):
            self.dataset = dataset
            self.indices = indices
            self.remap   = remap
        def __len__(self): return len(self.indices)
        def __getitem__(self, idx):
            img, lbl = self.dataset[self.indices[idx]]
            return img, self.remap[lbl]

    support_idx, query_idx = train_test_split(
        np.arange(len(ood_kept)), test_size=0.4,
        stratify=ood_labels, random_state=42,
    )
    support_ds = _RemappedOOD(test_full, [ood_kept[i] for i in support_idx], remap_ood)
    query_ds   = _RemappedOOD(test_full, [ood_kept[i] for i in query_idx],   remap_ood)
    train_loader = DataLoader(support_ds,
                              batch_size=args.batch_size, shuffle=False,
                              num_workers=NUM_WORKERS)
    test_loader  = DataLoader(query_ds,
                              batch_size=args.batch_size, shuffle=False,
                              num_workers=NUM_WORKERS)
    print(f"OOD support: {len(support_ds)} | OOD query: {len(query_ds)}")
else:
    train_loader, test_loader = build_dataset(DATA_ROOT, batch_size=args.batch_size,
                                             num_workers=NUM_WORKERS, shuffle=False,
                                             test=TEST, unseen_only=args.unseen,
                                             class_subset=class_subset)

if args.model is None:
    print("Ładowanie DINOv3 ViT-S (pretrained)...")
    encoder = models.DINOv3(architecture="vit-s", pretrained=True)
else:
    print(f"Ładowanie enkodera: {args.model}")
    encoder = load_encoder(args.model, DEVICE)
encoder = encoder.to(DEVICE)
encoder.eval()

@torch.no_grad()
def extract(loader):
    embs, lbls = [], []
    for images, labels in tqdm.tqdm(loader, desc="Ekstrakcja"):
        images = (images * 255).to(torch.uint8).to(DEVICE)
        images = encoder.normalize(images)
        feats  = encoder.model.forward_features(images)["x_norm_clstoken"]
        embs.append(feats.cpu())
        lbls.append(labels)
    return torch.cat(embs), torch.cat(lbls)

print("Ekstrakcja train...")
train_emb, train_lbl = extract(train_loader)
print("Ekstrakcja test...")
test_emb,   test_lbl   = extract(test_loader)

emb_dim   = train_emb.shape[1]
n_classes = len(train_lbl.unique())
print(f"Wymiar osadzeń: {emb_dim}, liczba klas: {n_classes}")

train_ds = TensorDataset(train_emb, train_lbl)
test_ds   = TensorDataset(test_emb,   test_lbl)
train_emb_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
test_emb_loader   = DataLoader(test_ds,   batch_size=args.batch_size, shuffle=False)

classifier = nn.Linear(emb_dim, n_classes).to(DEVICE)
criterion  = nn.CrossEntropyLoss()

if args.classifier is not None:
    print(f"Ładowanie klasyfikatora: {args.classifier} – pomijam trening.")
    classifier.load_state_dict(torch.load(args.classifier, map_location=DEVICE))
else:
    optimizer  = torch.optim.Adam(classifier.parameters(), lr=args.lr)
    best_acc   = 0.0
    best_epoch = 0

    for epoch in range(args.epochs):
        classifier.train()
        correct, total, loss_sum = 0, 0, 0.0
        for emb, lbl in train_emb_loader:
            emb, lbl = emb.to(DEVICE), lbl.to(DEVICE)
            optimizer.zero_grad()
            logits = classifier(emb)
            loss   = criterion(logits, lbl)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * lbl.size(0)
            correct  += (logits.argmax(1) == lbl).sum().item()
            total    += lbl.size(0)
        train_acc  = correct / total
        train_loss = loss_sum / total

        classifier.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for emb, lbl in test_emb_loader:
                emb, lbl = emb.to(DEVICE), lbl.to(DEVICE)
                logits   = classifier(emb)
                correct += (logits.argmax(1) == lbl).sum().item()
                total   += lbl.size(0)
        test_acc = correct / total

        if test_acc > best_acc:
            best_acc   = test_acc
            best_epoch = epoch + 1
            torch.save(classifier.state_dict(), args.output_dir + f"best_linear_probe_{TAG}.pt")

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
              f"test_acc: {test_acc:.4f} | best: {best_acc:.4f} (ep {best_epoch})")

    print(f"\nNajlepsza dokładność: {best_acc:.4f} (epoka {best_epoch})")
    print(f"Ładowanie najlepszego klasyfikatora do ewaluacji top-k...")
    classifier.load_state_dict(torch.load(args.output_dir + f"best_linear_probe_{TAG}.pt", map_location=DEVICE))

def top_k_accuracy(logits_all, labels_all, k_list=(1, 5, 10, 20)):
    results = {}
    maxk    = max(k_list)
    _, pred = logits_all.topk(maxk, dim=1, largest=True, sorted=True)  # (N, maxk)
    pred    = pred.t()                                                   # (maxk, N)
    correct = pred.eq(labels_all.unsqueeze(0).expand_as(pred))          # (maxk, N)
    for k in k_list:
        correct_k = correct[:k].any(dim=0).float().sum()
        results[k] = (correct_k / labels_all.size(0)).item()
    return results

classifier.eval()
all_logits, all_labels = [], []
with torch.no_grad():
    for emb, lbl in tqdm.tqdm(test_emb_loader, desc="Ewaluacja top-k"):
        emb, lbl = emb.to(DEVICE), lbl.to(DEVICE)
        all_logits.append(classifier(emb))
        all_labels.append(lbl)

all_logits = torch.cat(all_logits)
all_labels = torch.cat(all_labels)
topk = top_k_accuracy(all_logits, all_labels, k_list=[1, 5, 10, 20])

print(f"\nEwaluacja top-k [{TAG}]")
for k, acc in topk.items():
    print(f"top-{k:2d}: {acc:.4f}")