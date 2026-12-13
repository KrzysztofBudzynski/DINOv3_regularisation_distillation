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

from mapminer import models

from utils.models import LeJEPA
from utils.losses import ArcFaceHead

def evaluate_encoder(encoder, train_loader, val_loader, tag, device):
    print(f"\n=== Ewaluacja: {tag} ===")
    print("Ekstrakcja train...")
    train_emb, train_lbl = extract_embeddings(encoder, train_loader, device)
    print("Ekstrakcja val...")
    val_emb, val_lbl = extract_embeddings(encoder, val_loader, device)

    print(f"Kształt train: {train_emb.shape}")
    print(f"Średnia: {train_emb.mean():.4f}, std: {train_emb.std():.4f}")

    train_emb = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)
    val_emb = val_emb / np.linalg.norm(val_emb, axis=1, keepdims=True)

    for k in [1, 3, 5, 11, 21]:
        knn = KNeighborsClassifier(n_neighbors=k, metric='cosine', n_jobs=-1)
        knn.fit(train_emb, train_lbl)
        acc = np.mean(knn.predict(val_emb) == val_lbl)
        print(f"k = {k:2d} -> accuracy = {acc:.4f}")

    pca = PCA()
    pca.fit(train_emb)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_99 = np.searchsorted(cumvar, 0.99) + 1
    print(f"Wymiarowość embeddings: {train_emb.shape[1]}")
    print(f"Liczba składowych dla 99% wariancji: {n_99}")
    print(f"Efektywna wymiarowość: {n_99 / train_emb.shape[1] * 100:.1f}% przestrzeni")

    return train_emb, train_lbl, val_emb, val_lbl

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def plot_tsne_embeddings(emb, lbl, path='images/tsne_plot.png', perplexity=30, max_iter=1000, seed=42):
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=max_iter, random_state=seed)
    emb_2d = tsne.fit_transform(emb)

    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(lbl)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        idx = lbl == label
        plt.scatter(emb_2d[idx, 0], emb_2d[idx, 1],
                    c=[colors[i]], label=label, alpha=0.6, s=10)

    if len(unique_labels) <= 20:
        plt.legend(markerscale=2, fontsize='small', loc='best')
    
    plt.title('t-SNE – wizualizacja osadzeń')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def load_encoder(ckpt_path, device):
    encoder = models.DINOv3(architecture="vit-s", pretrained=False)
    state_dict = torch.load(ckpt_path, map_location=device)
    if list(state_dict.keys())[0].startswith("module."):
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:]
            new_state_dict[name] = v
        state_dict = new_state_dict
    encoder.load_state_dict(state_dict)
    encoder = encoder.to(device)
    encoder.eval()
    return encoder


@torch.no_grad()
def extract_embeddings(encoder, loader, device):
    encoder.eval()
    embeddings_list = []
    labels_list = []
    for images, labels in tqdm.tqdm(loader, desc="Extracting"):
        images = (images * 255).to(torch.uint8).to(device)
        images = encoder.normalize(images)
        features = encoder.model.forward_features(images)['x_norm_clstoken']
        embeddings_list.append(features.cpu().numpy())
        labels_list.append(labels.numpy())
    return np.concatenate(embeddings_list), np.concatenate(labels_list)


def load_model(ckpt_path, device):
    model = LeJEPA(out_dims=256).to(device)
    state_dict = torch.load(ckpt_path, map_location=device)
    if list(state_dict.keys())[0].startswith("module."):
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:]
            new_state_dict[name] = v
        state_dict = new_state_dict
    model.load_state_dict(state_dict)
    model.eval()
    return model


def evaluate(model, train_loader, test_loader, tag, device):
    model.eval()
    print(f"\n=== Ewaluacja: {tag} ===")
    print("Ekstrakcja train (proj)...")
    train_emb, train_lbl = extract_embeddings_proj(model, train_loader, device)
    print("Ekstrakcja val (proj)...")
    test_emb, test_lbl = extract_embeddings_proj(model, test_loader, device)

    print(f"Kształt train: {train_emb.shape}")
    print(f"Średnia: {train_emb.mean():.4f}, std: {train_emb.std():.4f}")

    train_emb = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)
    test_emb   = test_emb   / np.linalg.norm(test_emb, axis=1, keepdims=True)

    for k in [1, 3, 5, 11, 21]:
        knn = KNeighborsClassifier(n_neighbors=k, metric='cosine', n_jobs=-1)
        knn.fit(train_emb, train_lbl)
        acc = np.mean(knn.predict(test_emb) == test_lbl)
        print(f"k = {k:2d} -> accuracy = {acc:.4f}")

    pca = PCA()
    pca.fit(train_emb)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_99 = np.searchsorted(cumvar, 0.99) + 1
    print(f"Wymiarowość embeddings: {train_emb.shape[1]}")
    print(f"Liczba składowych dla 99% wariancji: {n_99}")
    print(f"Efektywna wymiarowość: {n_99 / train_emb.shape[1] * 100:.1f}% przestrzeni")


@torch.no_grad()
def extract_embeddings_proj(model, loader, device):
    model.eval()
    embeddings_list = []
    labels_list = []
    encoder = model.encoder
    for images, labels in tqdm.tqdm(loader, desc="Extracting"):
        images = (images * 255).to(torch.uint8).to(device)
        images = encoder.normalize(images)
        images = images.unsqueeze(1)
        _, proj = model(images)
        proj = proj.squeeze(1)                     # (N, D)
        embeddings_list.append(proj.cpu().numpy())
        labels_list.append(labels.numpy())
    return np.concatenate(embeddings_list), np.concatenate(labels_list)


class _RemappedSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, remap):
        self.dataset = dataset
        self.indices = indices
        self.remap   = remap
 
    def __len__(self):
        return len(self.indices)
 
    def __getitem__(self, idx):
        img, lbl = self.dataset[self.indices[idx]]
        return img, self.remap[lbl]
 
 
def build_dataset(data_root, batch_size=64, shuffle=False, num_workers=4,
                  test=False, unseen_only=False, class_subset=None):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
 
    full_dataset = datasets.ImageFolder(os.path.join(data_root, "train"),
                                        transform=transform)
 
    if class_subset is not None:
        class_subset_set = set(class_subset)
        allowed_class_idx = {
            idx for cls, idx in full_dataset.class_to_idx.items()
            if cls in class_subset_set
        }
        kept_indices = [
            i for i, (_, lbl) in enumerate(full_dataset.samples)
            if lbl in allowed_class_idx
        ]
        sorted_cls_idx = sorted(allowed_class_idx)
        remap = {old: new for new, old in enumerate(sorted_cls_idx)}
        full_dataset = _RemappedSubset(full_dataset, kept_indices, remap)
        targets = np.array([remap[full_dataset.dataset.targets[i]] for i in kept_indices])
    else:
        targets = np.array(full_dataset.targets)
 
    train_indices, val_indices = train_test_split(
        np.arange(len(targets)),
        test_size=0.2,
        stratify=targets,
        random_state=42
    )
 
    if not test:
        train_loader = DataLoader(Subset(full_dataset, train_indices),
                                  batch_size=batch_size, shuffle=shuffle,
                                  num_workers=num_workers)
        val_loader   = DataLoader(Subset(full_dataset, val_indices),
                                  batch_size=batch_size, shuffle=shuffle,
                                  num_workers=num_workers)
        return train_loader, val_loader
 
    test_dataset = datasets.ImageFolder(os.path.join(data_root, "test"),
                                        transform=transform)
    val_dataset  = Subset(full_dataset, val_indices)
 
    if not unseen_only:
        from torch.utils.data import ConcatDataset
        combined_test = ConcatDataset([val_dataset, test_dataset])
 
        train_loader = DataLoader(Subset(full_dataset, train_indices),
                                  batch_size=batch_size, shuffle=shuffle,
                                  num_workers=num_workers)
        test_loader  = DataLoader(combined_test,
                                  batch_size=batch_size, shuffle=shuffle,
                                  num_workers=num_workers)
        return train_loader, test_loader
 
    else:
        from torch.utils.data import ConcatDataset
 
        combined_unseen = ConcatDataset([val_dataset, test_dataset])
 
        val_labels  = np.array([full_dataset.targets[i] for i in val_indices])
        test_labels = np.array([s[1] for s in test_dataset.samples])
        combined_labels = np.concatenate([val_labels, test_labels])
 
        combined_indices = np.arange(len(combined_unseen))
        unseen_train_idx, unseen_test_idx = train_test_split(
            combined_indices,
            test_size=0.4,
            stratify=combined_labels,
            random_state=42
        )
 
        unseen_train_loader = DataLoader(Subset(combined_unseen, unseen_train_idx),
                                         batch_size=batch_size, shuffle=shuffle,
                                         num_workers=num_workers)
        unseen_test_loader  = DataLoader(Subset(combined_unseen, unseen_test_idx),
                                         batch_size=batch_size, shuffle=shuffle,
                                         num_workers=num_workers)
        return unseen_train_loader, unseen_test_loader



def freeze_encoder_except_last_n(model, n):
    encoder = model.module.encoder if isinstance(model, nn.DataParallel) else model.encoder
    for param in encoder.parameters():
        param.requires_grad = False

    if hasattr(encoder.model, "blocks"):
        blocks = encoder.model.blocks
    elif hasattr(encoder, "blocks"):
        blocks = encoder.blocks
    else:
        print("Nie znaleziono atrybutu 'blocks' – pomijam odblokowywanie.")
        return

    num_blocks = len(blocks)
    start_idx  = 0 if n == -1 else max(0, num_blocks - n)
    for idx in range(start_idx, num_blocks):
        for param in blocks[idx].parameters():
            param.requires_grad = True

    for attr in ("model.norm", "norm"):
        obj = encoder
        for part in attr.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            for param in obj.parameters():
                param.requires_grad = True

    label = "Wszystkie bloki trenowane." if n == -1 else f"Odblokowano ostatnie {n} bloków (z {num_blocks})."
    print(label)


def lambda_schedule(epoch: int, warmup: int, lambda_max: float) -> float:
    if warmup <= 0:
        return lambda_max
    return lambda_max * min(1.0, (epoch + 1) / warmup)

def load_teacher_with_arcface(ckpt_path: str, device: str):
    raw = torch.load(ckpt_path, map_location=device)
 
    if isinstance(raw, dict) and "encoder" in raw:
        encoder_sd = raw["encoder"]
    else:
        encoder_sd = raw
 
    if list(encoder_sd.keys())[0].startswith("module."):
        new_sd = OrderedDict()
        for k, v in encoder_sd.items():
            new_sd[k[7:]] = v
        encoder_sd = new_sd
 
    encoder = models.DINOv3(architecture="vit-s", pretrained=False)
    encoder.load_state_dict(encoder_sd)
    encoder = encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
 
    arcface_head = None
    if isinstance(raw, dict) and "arcface_head" in raw:
        cfg = raw["arcface_config"]
        arcface_head = ArcFaceHead(
            in_dim=cfg["in_dim"],
            n_classes=cfg["n_classes"],
            s=cfg["s"],
            m=cfg["m"],
        )
        arcface_head.load_state_dict(raw["arcface_head"])
        arcface_head = arcface_head.to(device)
        arcface_head.eval()
        for p in arcface_head.parameters():
            p.requires_grad = False
        print(f"Wczytano ArcFaceHead: {cfg['n_classes']} klas, "
              f"s={cfg['s']}, m={cfg['m']}")
    else:
        print("Brak ArcFaceHead w checkpoincie – destylacja Hintona niedostępna.")
 
    return encoder, arcface_head