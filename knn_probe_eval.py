#!/usr/bin/env python
# coding: utf-8
"""Jednorazowa ewaluacja enkodera: k-NN + sonda liniowa.

Cechy (x_norm_clstoken) sa wyciągane JEDNYKROZNIE dla obu metod.
Zbiór testowy = agregacja folderów val/ i test/ (val nie był używany
w treningu enkodera). Tryb unseen: podział zbioru testowego (agregacji
val+test) na znane/nieznane klasy, z podziałem nieznanych 60/40.

Uwaga: dla --data_root wskazującego katalog rp2k struktura to train/,
val/, test/ (każdy z pełnym zestawem klas).

Sonda liniowa: epoka wybierana na części val/ zbioru testowego, wynik
raportowany na części test/ (bez wycieku wyboru epoki).
"""

import os
import csv
import argparse
import datetime

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Dataset, TensorDataset, ConcatDataset
from torchvision import datasets, transforms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import tqdm

from mapminer import models

torch.multiprocessing.set_sharing_strategy("file_system")

parser = argparse.ArgumentParser()
parser.add_argument("--data_root", type=str,
                    default="/data/rp2k_no_duplicates_N_50_M_120",
                    help="Katalog danych z podfolderami train/, val/, test/.")
parser.add_argument("-g", "--gpu", default="0", help="cuda gpu id")
parser.add_argument("-m", "--model", default=None,
                    help="ścieżka do enkodera (brak = pretrained DINOv3)")
parser.add_argument("-t", "--tag", default=None, help="tag runu")
parser.add_argument("-u", "--unseen", action="store_true",
                    help="Podział zbioru testowego (val+test) na klasy znane "
                         "(--known_fraction, seed=42) i nieznane; "
                         "nieznane dzielone 60/40 support/eval.")
parser.add_argument("-c", "--class_fraction", type=float, default=1.0,
                    help="Ułamek klas używanych do ewaluacji (0 < x <= 1.0, seed=42).")
parser.add_argument("--ood", type=float, default=None,
                    help="Ewaluacja na klasach OOD – dopełnienie class_fraction "
                         "(seed=42). Np. --ood 0.7 ewaluuje na 30%% klas.")
parser.add_argument("--known_fraction", type=float, default=0.7,
                    help="Tryb --unseen: ułamek klas 'znanych' (seed=42). "
                         "Powinien równać się class_fraction użytemu w treningu.")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--num_workers", type=int, default=4)

# Sonda liniowa
parser.add_argument("--probe_epochs", type=int, default=100)
parser.add_argument("--probe_lr", type=float, default=1e-4,
                    help="Zgodne z linear_probe.py (skrypt, którym trenowano "
                         "głowy liniowe nauczyciela w pracy). Cechy są "
                         "L2-znormalizowane, więc lr jest wyższy niż przy "
                         "surowych cechach, ale niższy niż 1e-2.")
parser.add_argument("--probe_batch_size", type=int, default=256)
parser.add_argument("--classifier", default=None,
                    help="ścieżka do zapisanego klasyfikatora (pomija trening sondy)")
parser.add_argument("--output_dir", type=str, default="../modele/lp/")
parser.add_argument("--csv", default=None,
                    help="Plik CSV, do którego po ewaluacji zostanie dopisany wiersz "
                         "(nazwa modelu + metryki). Tworzony razem z nagłówkiem, jeśli nie istnieje.")

args = parser.parse_args()

if args.ood is not None and args.unseen:
    raise ValueError("--ood i --unseen są wzajemnie wykluczające się.")
if args.ood is not None and not (0.0 < args.ood < 1.0):
    raise ValueError("--ood musi być w przedziale (0, 1), np. --ood 0.7")
if not (0.0 < args.class_fraction <= 1.0):
    raise ValueError("--class_fraction musi być w przedziale (0, 1]")

DEVICE = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
DATA_ROOT = args.data_root

for split in ("train", "val", "test"):
    if not os.path.isdir(os.path.join(DATA_ROOT, split)):
        raise FileNotFoundError(f"Brak katalogu {split}/ w {DATA_ROOT}")

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ---------------------------------------------------------------------------
# Enkoder (ładowany raz)
# ---------------------------------------------------------------------------
if args.model is None:
    print("Ładowanie DINOv3 ViT-S (pretrained)...")
    encoder = models.DINOv3(architecture="vit-s", pretrained=True)
else:
    print(f"Ładowanie enkodera: {args.model}")
    from utils.functions import load_encoder
    encoder = load_encoder(args.model, DEVICE)
encoder = encoder.to(DEVICE)
encoder.eval()

# ---------------------------------------------------------------------------
# Zbiory danych: train/, val/, test/ (osobne ImageFoldery)
# ---------------------------------------------------------------------------
train_full = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), transform=_transform)
val_full = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), transform=_transform)
test_folder = datasets.ImageFolder(os.path.join(DATA_ROOT, "test"), transform=_transform)
if val_full.class_to_idx != test_folder.class_to_idx:
    raise RuntimeError("Rozjazdy class_to_idx między val/ i test/ – "
                       "agregacja val+test nie jest bezpieczna.")
TEST_CLASSES = val_full.classes  # identyczne w val i test
if train_full.class_to_idx != val_full.class_to_idx:
    only_tr = sorted(set(train_full.classes) - set(val_full.classes))
    only_va = sorted(set(val_full.classes) - set(train_full.classes))
    raise RuntimeError(
        "Zestawy klas train/ i val/ różnią się (etykiety byłyby niespójne). "
        f"Tylko w train: {only_tr[:5]}{'...' if len(only_tr) > 5 else ''} | "
        f"tylko w val/test: {only_va[:5]}{'...' if len(only_va) > 5 else ''}. "
        "Usuń takie klasy (balance_splits.py --drop_orphans).")

all_classes = sorted(train_full.classes)


def select_classes(fraction, classes=None):
    """Deterministyczny podzbiór nazw klas (seed=42)."""
    rng = np.random.default_rng(42)
    classes = all_classes if classes is None else classes
    n = max(1, int(round(len(classes) * fraction)))
    return sorted(rng.choice(classes, size=n, replace=False).tolist())


# Podzbiór klas (class_fraction / OOD)
if args.ood is not None:
    selected = set(select_classes(args.ood))
    class_subset = sorted(c for c in all_classes if c not in selected)
    print(f"Tryb: OOD | class_fraction={args.ood:.2f} | "
          f"Klas referencyjnych: {len(selected)} | Klas OOD: {len(class_subset)}")
elif args.class_fraction < 1.0:
    class_subset = select_classes(args.class_fraction)
    print(f"Tryb: class_fraction={args.class_fraction:.2f} | "
          f"Klas: {len(class_subset)}/{len(all_classes)}")
else:
    class_subset = None
    print(f"Tryb: {'unseen' if args.unseen else 'standardowy'} | "
          f"Klas: {len(all_classes)}")


class _RemappedSubset(Dataset):
    """Podzbiór Datasetu z remapowaniem etykiet wg słownika."""
    def __init__(self, dataset, indices, remap):
        self.dataset, self.indices, self.remap = dataset, indices, remap

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, lbl = self.dataset[self.indices[idx]]
        return img, self.remap[lbl]


def class_indices(imagefolder, subset):
    """Indeksy klas z podzbioru (posortowane) + remap stary->nowy."""
    allowed = {idx for cls, idx in imagefolder.class_to_idx.items() if cls in subset}
    sorted_idx = sorted(allowed)
    remap = {old: new for new, old in enumerate(sorted_idx)}
    return sorted_idx, remap


def kept_indices(imagefolder, allowed):
    return [i for i, (_, lbl) in enumerate(imagefolder.samples) if lbl in allowed]


# Budowa zbiorów: train/ oraz agregacja val/+test/, opcjonalnie zawężone
# do podzbioru klas (class_fraction / OOD) ze spójnym remapem etykiet.
if class_subset is not None:
    sub = set(class_subset)
    sorted_idx = sorted(
        idx for cls, idx in val_full.class_to_idx.items() if cls in sub)
    remap = {old: new for new, old in enumerate(sorted_idx)}
    allowed = set(sorted_idx)
    val_kept = [i for i, (_, lbl) in enumerate(val_full.samples) if lbl in allowed]
    test_kept = [i for i, (_, lbl) in enumerate(test_folder.samples) if lbl in allowed]
    tr_kept = [i for i, (_, lbl) in enumerate(train_full.samples) if lbl in allowed]
    train_ds = _RemappedSubset(train_full, tr_kept, remap)
    # agregacja val+test: val ma indeksy 0..len(val)-1, test przesunięte o len(val)
    test_ds = _RemappedSubset(
        ConcatDataset([val_full, test_folder]),
        val_kept + [len(val_full) + i for i in test_kept], remap)
    n_classes = len(sorted_idx)
else:
    train_ds = train_full
    test_ds = ConcatDataset([val_full, test_folder])
    n_classes = len(TEST_CLASSES)

print(f"Train: {len(train_ds)} obrazów | Test (val+test): {len(test_ds)} obrazów | "
      f"Klas: {n_classes}")

# Liczba obrazów z val/ na początku zbioru testowego (val+test): potrzebne do
# rozdzielenia val (wybór epoki sondy) i test (raport).
n_val_part = len(val_kept) if class_subset is not None else len(val_full)

# Tryb unseen: podział zbioru testowego (agregacji val+test) na klasy znane /
# nieznane (--known_fraction, seed=42); nieznane dzielone 60/40 support/eval
# stratified po klasach. Wszystko po indeksach (bez ponownego ładowania obrazów).
if args.unseen:
    known_names = set(select_classes(args.known_fraction))
    n_val = len(val_full)
    glob_idx = test_ds.indices if isinstance(test_ds, _RemappedSubset) \
        else list(range(len(test_ds)))
    # etykiety źródłowe (przed remapem) i po remapie dla każdego elementu test_ds
    src_labels = np.array([
        val_full.samples[gi][1] if gi < n_val else test_folder.samples[gi - n_val][1]
        for gi in glob_idx])
    lbl_all = (np.array([remap[l] for l in src_labels])
               if class_subset is not None else src_labels)

    known_labels = {val_full.class_to_idx[c] for c in known_names}
    known_mask = np.isin(src_labels, list(known_labels))
    known_idx = np.where(known_mask)[0]
    unseen_idx = np.where(~known_mask)[0]
    unseen_targets = src_labels[unseen_idx]

    if len(unseen_idx) >= 10:
        u_train_idx, u_eval_idx = train_test_split(
            unseen_idx, test_size=0.4, stratify=unseen_targets, random_state=42)
    else:
        u_train_idx, u_eval_idx = train_test_split(
            unseen_idx, test_size=0.4, random_state=42)
        print("Uwaga: za mało danych unseen – podział bez stratyfikacji.")
    print(f"Unseen: known: {len(known_idx)} | unseen support: {len(u_train_idx)} "
          f"| unseen eval: {len(u_eval_idx)} | known_fraction={args.known_fraction}")

train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers)
test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers)

# ---------------------------------------------------------------------------
# Ekstrakcja cech – JEDEN RAZ, dla obu metod
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract(loader, desc):
    embs, lbls = [], []
    for images, labels in tqdm.tqdm(loader, desc=desc):
        images = (images * 255).to(torch.uint8).to(DEVICE)
        images = encoder.normalize(images)
        feats = encoder.model.forward_features(images)["x_norm_clstoken"]
        embs.append(feats.cpu().numpy())
        lbls.append(labels.numpy())
    return np.concatenate(embs), np.concatenate(lbls)


print("Ekstrakcja train...")
train_emb_np, train_lbl_np = extract(train_loader, "Ekstrakcja train")
print("Ekstrakcja test (val+test)...")
test_emb_np, test_lbl_np = extract(test_loader, "Ekstrakcja test")

# Składowe trybu unseen: te same cechy, wycięte po indeksach (bez drugiej ekstrakcji)
if args.unseen:
    known_emb, known_lbl = test_emb_np[known_idx], lbl_all[known_idx]
    unseen_sup_emb, unseen_sup_lbl = test_emb_np[u_train_idx], lbl_all[u_train_idx]
    unseen_eval_emb, unseen_eval_lbl = test_emb_np[u_eval_idx], lbl_all[u_eval_idx]
else:
    known_emb = known_lbl = unseen_sup_emb = unseen_sup_lbl = None
    unseen_eval_emb = unseen_eval_lbl = None


def l2_normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


train_emb = l2_normalize(train_emb_np)
test_emb = l2_normalize(test_emb_np)

tag = args.tag or (os.path.basename(args.model).split(".")[0] if args.model
                   else "dinov3_baseline")

mode = ("ood" if args.ood is not None else "unseen" if args.unseen
        else "class_fraction" if args.class_fraction < 1.0 else "standard")
results = {
    "model": tag,
    "model_path": args.model or "pretrained_dinov3",
    "data_root": DATA_ROOT,
    "mode": mode,
    "class_fraction": args.ood if args.ood is not None else args.class_fraction,
    "n_classes": n_classes,
    "n_train": len(train_emb),
    "n_test": len(test_emb),
}

# ============================================================================
# 1) EWALUACJA k-NN
# ============================================================================
print("\n=== Ewaluacja k-NN ===")
print(f"Kształt osadzeń: {train_emb.shape} / {test_emb.shape}")

for k in [1, 3, 5, 11, 21]:
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn.fit(train_emb, train_lbl_np)
    acc = np.mean(knn.predict(test_emb) == test_lbl_np)
    print(f"k = {k:2d} -> accuracy = {acc:.4f}")
    results[f"knn_k{k}"] = float(acc)

pca = PCA()
pca.fit(train_emb)
cumvar = np.cumsum(pca.explained_variance_ratio_)
n_99 = int(np.searchsorted(cumvar, 0.99) + 1)
print(f"Wymiarowość embeddings: {train_emb.shape[1]}")
print(f"Liczba składowych dla 99% wariancji: {n_99}")
print(f"Efektywna wymiarowość: {n_99 / train_emb.shape[1] * 100:.1f}% przestrzeni")
results["pca99_n"] = n_99
results["pca99_pct"] = n_99 / train_emb.shape[1] * 100

# k-NN w trybie unseen: support = unseen support (60%), ewaluacja = unseen eval (40%).
# (Klasy znane nie mają etykiet w supporcie, więc "known acc" k-NN nie ma sensu.)
if args.unseen:
    print("\n--- k-NN unseen ---")
    unseen_sup_emb_n = l2_normalize(unseen_sup_emb)
    unseen_eval_emb_n = l2_normalize(unseen_eval_emb)
    for k in [1, 3, 5, 11, 21]:
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
        knn.fit(unseen_sup_emb_n, unseen_sup_lbl)
        acc_unseen = np.mean(knn.predict(unseen_eval_emb_n) == unseen_eval_lbl)
        print(f"k = {k:2d} -> unseen acc = {acc_unseen:.4f}")
        results[f"unseen_knn_k{k}"] = float(acc_unseen)

# t-SNE osadzeń testowych
os.makedirs("images", exist_ok=True)
image_path = os.path.join("images", tag + ".png")
tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
emb_2d = tsne.fit_transform(test_emb)
plt.figure(figsize=(10, 8))
unique_labels = np.unique(test_lbl_np)
colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
for i, label in enumerate(unique_labels):
    idx = test_lbl_np == label
    plt.scatter(emb_2d[idx, 0], emb_2d[idx, 1],
                c=[colors[i]], label=label, alpha=0.6, s=10)
if len(unique_labels) <= 20:
    plt.legend(markerscale=2, fontsize="small", loc="best")
plt.title(f"t-SNE – {tag}")
plt.tight_layout()
plt.savefig(image_path, dpi=150)
plt.close()
print(f"Zapisano t-SNE: {image_path}")

# ============================================================================
# 2) SONDA LINIOWA (na tych samych cechach)
# Epoka wybierana na części val/, wynik raportowany na części test/.
# ============================================================================
print("\n=== Sonda liniowa ===")
val_emb, val_lbl_np = test_emb[:n_val_part], test_lbl_np[:n_val_part]
tst_emb, tst_lbl_np = test_emb[n_val_part:], test_lbl_np[n_val_part:]
if len(val_emb) == 0 or len(tst_emb) == 0:
    raise RuntimeError("Sonda wymaga niepustych val/ i test/ (po filtrowaniu klas).")
print(f"Sonda: wybór epoki na val ({len(val_emb)}), raport na test ({len(tst_emb)})")


def make_loader(emb_np, lbl_np, shuffle):
    ds = TensorDataset(torch.from_numpy(emb_np).to(DEVICE),
                       torch.from_numpy(lbl_np.astype(np.int64)).to(DEVICE))
    return DataLoader(ds, batch_size=args.probe_batch_size, shuffle=shuffle)


@torch.no_grad()
def probe_logits(model, loader):
    model.eval()
    logits, labels = [], []
    for emb, lbl in loader:
        logits.append(model(emb))
        labels.append(lbl)
    return torch.cat(logits), torch.cat(labels)


train_emb_loader = make_loader(train_emb, train_lbl_np, True)
val_emb_loader = make_loader(val_emb, val_lbl_np, False)
test_emb_loader = make_loader(tst_emb, tst_lbl_np, False)

torch.manual_seed(42)
classifier = nn.Linear(train_emb.shape[1], n_classes).to(DEVICE)
criterion = nn.CrossEntropyLoss()
os.makedirs(args.output_dir, exist_ok=True)

if args.classifier is not None:
    print(f"Ładowanie klasyfikatora: {args.classifier} – pomijam trening.")
    classifier.load_state_dict(torch.load(args.classifier, map_location=DEVICE))
else:
    optimizer = torch.optim.Adam(classifier.parameters(), lr=args.probe_lr)
    best_val, best_epoch = -1.0, 0
    best_path = os.path.join(args.output_dir, f"best_linear_probe_{tag}.pt")

    for epoch in range(args.probe_epochs):
        classifier.train()
        correct, total, loss_sum = 0, 0, 0.0
        for emb, lbl in train_emb_loader:
            optimizer.zero_grad()
            logits = classifier(emb)
            loss = criterion(logits, lbl)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * lbl.size(0)
            correct += (logits.argmax(1) == lbl).sum().item()
            total += lbl.size(0)
        train_acc, train_loss = correct / total, loss_sum / total

        v_logits, v_labels = probe_logits(classifier, val_emb_loader)
        val_acc = (v_logits.argmax(1) == v_labels).float().mean().item()
        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch + 1
            torch.save(classifier.state_dict(), best_path)

        print(f"Epoch {epoch+1:3d}/{args.probe_epochs} | "
              f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
              f"val_acc: {val_acc:.4f} | best_val: {best_val:.4f} (ep {best_epoch})")

    print(f"\nNajlepsza dokładność na val: {best_val:.4f} (epoka {best_epoch})")
    results["probe_best_val"] = best_val
    results["probe_best_epoch"] = best_epoch
    print("Ładowanie najlepszego klasyfikatora do ewaluacji top-k na test...")
    classifier.load_state_dict(torch.load(best_path, map_location=DEVICE))


def top_k_accuracy(logits_all, labels_all, k_list=(1, 5, 10, 20)):
    results = {}
    maxk = min(max(k_list), logits_all.shape[1])
    _, pred = logits_all.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(labels_all.unsqueeze(0).expand_as(pred))
    for k in k_list:
        kk = min(k, maxk)
        results[k] = (correct[:kk].any(dim=0).float().sum()
                      / labels_all.size(0)).item()
    return results


all_logits, all_labels = probe_logits(classifier, test_emb_loader)
topk = top_k_accuracy(all_logits, all_labels, k_list=[1, 5, 10, 20])

print(f"\nEwaluacja top-k [{tag}] (test, n={len(tst_emb)})")
for k, acc in topk.items():
    print(f"top-{k:2d}: {acc:.4f}")
    results[f"probe_top{k}"] = acc

# Sonda liniowa w trybie unseen: klasyfikacja znane vs nieznane (binarna).
# Trening: known (60%) + unseen support; ewaluacja: known (40%) + unseen eval.
if args.unseen:
    print("\n--- Sonda liniowa unseen ---")
    if len(known_emb) < 2:
        print("Za mało obrazów klas znanych – pomijam.")
    else:
        known_n = l2_normalize(known_emb)
        sup_n = l2_normalize(unseen_sup_emb)
        ev_n = l2_normalize(unseen_eval_emb)
        k_tr, k_ev = train_test_split(np.arange(len(known_n)), test_size=0.4,
                                      random_state=42)
        X_tr = np.concatenate([known_n[k_tr], sup_n])
        y_tr = np.concatenate([np.ones(len(k_tr)), np.zeros(len(sup_n))])
        torch.manual_seed(42)
        bin_cls = nn.Linear(X_tr.shape[1], 2).to(DEVICE)
        bin_opt = torch.optim.Adam(bin_cls.parameters(), lr=args.probe_lr)
        bin_loader = make_loader(X_tr, y_tr, True)
        for epoch in range(args.probe_epochs):
            bin_cls.train()
            for emb, lbl in bin_loader:
                bin_opt.zero_grad()
                nn.functional.cross_entropy(bin_cls(emb), lbl).backward()
                bin_opt.step()
        bin_cls.eval()
        with torch.no_grad():
            k_pred = bin_cls(torch.from_numpy(known_n[k_ev]).to(DEVICE)).argmax(1)
            u_pred = bin_cls(torch.from_numpy(ev_n).to(DEVICE)).argmax(1)
        known_bin_acc = (k_pred == 1).float().mean().item()
        unseen_bin_acc = (u_pred == 0).float().mean().item()
        print(f"known acc (binarna, held-out): {known_bin_acc:.4f}")
        print(f"unseen acc (binarna, held-out): {unseen_bin_acc:.4f}")
        print(f"balanced acc: {(known_bin_acc + unseen_bin_acc) / 2:.4f}")
        results["unseen_probe_known_acc"] = known_bin_acc
        results["unseen_probe_unseen_acc"] = unseen_bin_acc
        results["unseen_probe_balanced_acc"] = (known_bin_acc + unseen_bin_acc) / 2


# ============================================================================
# 3) ZAPIS WYNIKÓW DO CSV
# ============================================================================
CSV_COLUMNS = (
    ["timestamp", "model", "model_path", "data_root", "mode", "class_fraction",
     "n_classes", "n_train", "n_test"]
    + [f"knn_k{k}" for k in (1, 3, 5, 11, 21)]
    + ["pca99_n", "pca99_pct", "probe_best_epoch", "probe_best_val"]
    + [f"probe_top{k}" for k in (1, 5, 10, 20)]
    + [f"unseen_knn_k{k}" for k in (1, 3, 5, 11, 21)]
    + ["unseen_probe_known_acc", "unseen_probe_unseen_acc", "unseen_probe_balanced_acc"]
)


def append_csv(path, row):
    """Dopisuje wiersz do CSV (z blokadą pliku, bo kilka procesów może pisać naraz).
    Jeśli plik istnieje, używa jego nagłówka; brakujące metryki zostają puste."""
    import fcntl
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        first = f.readline().strip()
        if first:
            columns = next(csv.reader([first]))
        else:
            columns = CSV_COLUMNS
            csv.writer(f).writerow(columns)
        extra = [k for k in row if k not in columns]
        if extra:
            print(f"Uwaga: kolumny spoza nagłówka {path} pominięte: {extra}")
        f.seek(0, os.SEEK_END)
        csv.writer(f).writerow([row.get(c, "") for c in columns])
        fcntl.flock(f, fcntl.LOCK_UN)


if args.csv:
    results["timestamp"] = datetime.datetime.now().isoformat(timespec="seconds")
    append_csv(args.csv, results)
    print(f"Dopisano wiersz do {args.csv}")
