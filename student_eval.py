#!/usr/bin/env python
# coding: utf-8
import os
import hashlib
import argparse
import numpy as np
import torch
import torch.nn as nn
import tqdm
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from utils.models import StudentWithProjector

torch.multiprocessing.set_sharing_strategy('file_system')

parser = argparse.ArgumentParser(description="Ewaluacja ucznia (KNN + LP)")
parser.add_argument("--model",        type=str, required=True,
                    help="Ścieżka do .pt zapisanego przez distill.py")
parser.add_argument("--arch",         type=str, default="resnet50",
                    choices=["resnet50", "resnet18", "mobilenetv2", "mobilenetv3"])
parser.add_argument("--n_classes",    type=int, default=None,
                    help="Liczba klas użyta podczas treningu ucznia. "
                         "Wymagana w trybie --ood (checkpoint ma tę liczbę "
                         "wynikającą z --class_fraction treningu ucznia). "
                         "W trybie --unseen opcjonalna. "
                         "W trybie domyślnym None = wykrywana z datasetu.")
parser.add_argument("--teacher_dim",  type=int, default=384)
parser.add_argument("--data_root",    type=str, default="/data/rp2k_no_duplicates_N_50_M_120")
parser.add_argument("-d", "--dataset", type=str, default="rp2k")
parser.add_argument("--batch_size",   type=int, default=256)
parser.add_argument("--num_workers",  type=int, default=8)
parser.add_argument("--gpu",          type=str, default="0")
parser.add_argument("--tag",          type=str, default=None)
parser.add_argument("--image_dir",    type=str, default="images/")
parser.add_argument("--lp_max_iter",  type=int, default=1000,
                    help="Maks. iteracje dla linear probing (LogisticRegression)")
parser.add_argument("--tsne",         action="store_true",
                    help="Generuj wizualizację t-SNE (wolne przy dużych datasetach)")
parser.add_argument("-u", "--unseen", action="store_true",
                    help="Ewaluacja generalizacji: KNN na klasach niewidzianych "
                         "podczas treningu. Split budowany z val + test.")
parser.add_argument("--ood", type=float, default=None,
                    help="Ewaluacja na klasach odrzuconych przez --class_fraction. "
                         "--ood 0.7 wyznacza te same klasy co --class_fraction 0.7 "
                         "(seed=42) i ewaluuje na pozostałych 30%% klas. "
                         "Split budowany z val + test. Wymaga --n_classes "
                         "zgodnego z checkpointem ucznia.")
args = parser.parse_args()

DEVICE = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
tag = args.tag if args.tag else os.path.splitext(os.path.basename(args.model))[0]
os.makedirs(args.image_dir, exist_ok=True)


def split_hash(indices):
    """Stabilny hash identyfikujący split (16 hex znaków, jak w porownanie*.csv)."""
    arr = np.sort(np.asarray(indices, dtype=np.int64))
    return hashlib.blake2b(arr.tobytes(), digest_size=8).hexdigest()


if args.dataset == "rp2k":
    args.data_root = "/data/rp2k_no_duplicates_N_50_M_120"

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

full_dataset = datasets.ImageFolder(
    os.path.join(args.data_root, "train"),
    transform=val_transform,
)
n_classes_dataset = len(full_dataset.classes)

# --- walidacja wartości --ood ---
if args.ood is not None and not (0.0 < args.ood < 1.0):
    raise ValueError("--ood musi być w przedziale (0, 1), np. --ood 0.7")

# --- wybór trybu: --ood ma pierwszeństwo, jeśli podano oba ---
if args.ood is not None:
    if args.unseen:
        print("[INFO] Podano --ood i --unseen; --ood ma pierwszeństwo "
              "(klasy OOD są z definicji unseen).")
    if args.n_classes is None:
        raise SystemExit(
            "Tryb --ood wymaga --n_classes: liczba klas ucznia zależy od "
            "--class_fraction użytego w distill.py (np. 753 = 70%% z 1076 "
            "klas RP2K). Podaj --n_classes zgodne z checkpointem.")
    eval_mode = "ood"
    n_classes = args.n_classes
elif args.unseen:
    eval_mode = "unseen"
    n_classes = args.n_classes if args.n_classes is not None else n_classes_dataset
else:
    eval_mode = "default"
    n_classes = args.n_classes if args.n_classes is not None else n_classes_dataset

# --- budowa splitów ---
if eval_mode == "ood":
    all_classes = sorted(
        c for c in os.listdir(os.path.join(args.data_root, "train"))
        if os.path.isdir(os.path.join(args.data_root, "train", c))
    )
    rng = np.random.default_rng(42)
    n_selected = max(1, int(round(len(all_classes) * args.ood)))
    selected = set(rng.choice(all_classes, size=n_selected, replace=False).tolist())
    ood_set = {c for c in all_classes if c not in selected}
    print(f"Tryb: ood | class_fraction={args.ood:.2f} | "
          f"Klas treningowych: {len(selected)} | Klas OOD: {len(ood_set)} | "
          f"Liczba klas (model, hardcoded): {n_classes}")

    val_full  = datasets.ImageFolder(os.path.join(args.data_root, "val"),
                                     transform=val_transform)
    test_full = datasets.ImageFolder(os.path.join(args.data_root, "test"),
                                     transform=val_transform)
    if val_full.classes != test_full.classes:
        raise RuntimeError("Foldery val i test różne zbiory klas!")

    val_targets  = np.array(val_full.targets)
    test_targets = np.array(test_full.targets)

    val_ood_idx  = [i for i, lbl in enumerate(val_targets)
                    if val_full.classes[lbl] in ood_set]
    test_ood_idx = [i for i, lbl in enumerate(test_targets)
                    if test_full.classes[lbl] in ood_set]
    if not val_ood_idx and not test_ood_idx:
        raise RuntimeError("Brak próbek OOD w folderach val i test.")

    val_subset  = Subset(val_full, val_ood_idx)
    test_subset = Subset(test_full, test_ood_idx)
    combined = ConcatDataset([val_subset, test_subset])
    combined_labels = np.concatenate([val_targets[val_ood_idx],
                                      test_targets[test_ood_idx]])

    # Guard: stratyfikacja wymaga >=2 próbek na klasę (inaczej sklearn rzuca).
    n_ood_cls = len(ood_set)
    stratify = combined_labels if np.bincount(combined_labels, minlength=n_ood_cls).min() >= 2 else None
    sup_idx, qry_idx = train_test_split(
        np.arange(len(combined)), test_size=0.4,
        stratify=stratify, random_state=42,
    )
    train_loader = DataLoader(Subset(combined, sup_idx),
                              batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(Subset(combined, qry_idx),
                              batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    print(f"OOD support: {len(sup_idx)} | OOD query: {len(qry_idx)} "
          f"(val OOD: {len(val_subset)} + test OOD: {len(test_subset)})")
    print(f"[split hash] support_hash={split_hash(sup_idx)} "
          f"query_hash={split_hash(qry_idx)}")

elif eval_mode == "unseen":
    print(f"Tryb: unseen | Liczba klas (model): {n_classes} | "
          f"Liczba klas (dataset): {n_classes_dataset}")

    val_full  = datasets.ImageFolder(os.path.join(args.data_root, "val"),
                                     transform=val_transform)
    test_full = datasets.ImageFolder(os.path.join(args.data_root, "test"),
                                     transform=val_transform)
    val_targets  = np.array(val_full.targets)
    test_targets = np.array(test_full.targets)

    combined = ConcatDataset([val_full, test_full])
    combined_labels = np.concatenate([val_targets, test_targets])

    # Guard: stratyfikacja wymaga >=2 próbek na klasę.
    stratify = combined_labels if np.bincount(combined_labels, minlength=n_classes_dataset).min() >= 2 else None
    sup_idx, qry_idx = train_test_split(
        np.arange(len(combined)), test_size=0.4,
        stratify=stratify, random_state=42,
    )
    train_loader = DataLoader(Subset(combined, sup_idx),
                              batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(Subset(combined, qry_idx),
                              batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    print(f"Unseen support: {len(sup_idx)} | query: {len(qry_idx)} "
          f"(val: {len(val_full)} + test: {len(test_full)})")
    print(f"[split hash] support_hash={split_hash(sup_idx)} "
          f"query_hash={split_hash(qry_idx)}")

else:
    print(f"Liczba klas (model): {n_classes} | Liczba klas (dataset): {n_classes_dataset}")

    # POPRAWIONY BŁĄD (wyciek danych): wcześniejsza wersja dzieliła train/
    # 80/20 tym samym reseptem seed=42, którego użył distill.py do swojego
    # wewnętrznego podziału train/val — zbiór ewaluacyjny nakładał się na dane
    # treningowe ucznia. Ewaluacja na klasach widzianych prowadzi teraz na
    # folderach val/ + test/, których uczeń NIE widział podczas treningu
    # (distill.py trenował wyłącznie na train/). Podział 60/40 support/query
    # zgodny z protokołem z sekcji 3.1 pracy.
    val_full  = datasets.ImageFolder(os.path.join(args.data_root, "val"),
                                     transform=val_transform)
    test_full = datasets.ImageFolder(os.path.join(args.data_root, "test"),
                                     transform=val_transform)
    if val_full.class_to_idx != test_full.class_to_idx:
        raise RuntimeError("Rozjazdy class_to_idx między val/ i test/.")
    if val_full.classes != full_dataset.classes:
        raise RuntimeError(
            "Zestawy klas val/test różnią się od train/ – etykiety ucznia "
            "(0..n_classes-1) nie pasują do folderów ewaluacyjnych.")

    val_targets  = np.array(val_full.targets)
    test_targets = np.array(test_full.targets)
    combined = ConcatDataset([val_full, test_full])
    combined_labels = np.concatenate([val_targets, test_targets])

    # Guard: stratyfikacja wymaga >=2 próbek na klasę.
    per_class = np.bincount(combined_labels, minlength=n_classes_dataset)
    stratify = combined_labels if (per_class.min() >= 2 if len(per_class) else False) else None
    sup_idx, qry_idx = train_test_split(
        np.arange(len(combined)), test_size=0.4,
        stratify=stratify, random_state=42,
    )
    train_loader = DataLoader(Subset(combined, sup_idx),
                              batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(Subset(combined, qry_idx),
                              batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    print(f"Tryb: standardowy (val+test) | Support: {len(sup_idx)} | "
          f"Query: {len(qry_idx)} (val: {len(val_full)} + test: {len(test_full)})")
    print(f"[split hash] support_hash={split_hash(sup_idx)} "
          f"query_hash={split_hash(qry_idx)}")

print(f"\nŁadowanie ucznia: {args.model}")
student = StudentWithProjector(
    arch=args.arch,
    n_classes=n_classes,
    teacher_dim=args.teacher_dim,
    pretrained=False,
).to(DEVICE)
state_dict = torch.load(args.model, map_location=DEVICE)
student.load_state_dict(state_dict)
student.eval()
print(f"Model załadowany. student_dim={student.student_dim}")


@torch.no_grad()
def extract_features(loader, use_proj=False):
    embs, lbls = [], []
    for images, labels in tqdm.tqdm(loader, desc="Ekstrakcja"):
        images = images.to(DEVICE, non_blocking=True)
        _, feat, proj = student(images)
        vec = proj if use_proj else feat
        embs.append(vec.cpu().float().numpy())
        lbls.append(labels.numpy())
    return np.concatenate(embs), np.concatenate(lbls)


def kl_to_isotropic_gaussian(embeddings, reg=1e-6):
    d = embeddings.shape[1]
    mu = np.mean(embeddings, axis=0)
    cov = np.cov(embeddings, rowvar=False)
    cov_reg = cov + reg * np.eye(d)
    trace_cov = np.trace(cov_reg)
    mu_sq = mu @ mu
    log_det_cov = np.linalg.slogdet(cov_reg)[1]
    return 0.5 * (trace_cov + mu_sq - d - log_det_cov)


def evaluate_knn(train_emb, train_lbl, val_emb, val_lbl, label=""):
    train_n = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)
    val_n   = val_emb   / np.linalg.norm(val_emb,   axis=1, keepdims=True)
    print(f"\n--- KNN [{label}] ---")
    for k in [1, 3, 5, 11, 21]:
        knn = KNeighborsClassifier(n_neighbors=k, metric='cosine', n_jobs=-1)
        knn.fit(train_n, train_lbl)
        acc = np.mean(knn.predict(val_n) == val_lbl)
        print(f"  k={k:2d} → {acc:.4f}")


def evaluate_linear_probe(train_emb, train_lbl, val_emb, val_lbl, label=""):
    train_n = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)
    val_n   = val_emb   / np.linalg.norm(val_emb,   axis=1, keepdims=True)
    print(f"\n--- Linear Probing [{label}] ---")
    clf = LogisticRegression(max_iter=args.lp_max_iter, C=1.0, solver='lbfgs',
                             n_jobs=-1)
    clf.fit(train_n, train_lbl)
    acc = clf.score(val_n, val_lbl)
    print(f"  Dokładność: {acc:.4f}")
    return acc


def pca_stats(emb, label=""):
    pca = PCA()
    pca.fit(emb)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_99 = np.searchsorted(cumvar, 0.99) + 1
    print(f"\n--- PCA [{label}] ---")
    print(f"  Wymiarowość: {emb.shape[1]}")
    print(f"  Składowe dla 99% wariancji: {n_99} "
          f"({n_99/emb.shape[1]*100:.1f}% przestrzeni)")
    kl = kl_to_isotropic_gaussian(emb)
    print(f"  Dywergencja KL od izotropowego Gaussianu: {kl:.4f}")


def plot_tsne(emb, lbl, path, label=""):
    print(f"t-SNE [{label}]...")
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
    emb_2d = tsne.fit_transform(emb)
    plt.figure(figsize=(10, 8))
    unique = np.unique(lbl)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique)))
    for i, lab in enumerate(unique):
        idx = lbl == lab
        plt.scatter(emb_2d[idx, 0], emb_2d[idx, 1],
                    c=[colors[i]], alpha=0.6, s=10)
    plt.title(f't-SNE – {label}')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Zapisano: {path}")


print("\n" + "="*60)
print(f"Ewaluacja ucznia: {tag}")
print("="*60)

print("\n[1/2] Wyciąganie cech backbone (feat)...")
train_feat, train_lbl = extract_features(train_loader, use_proj=False)
val_feat,   val_lbl   = extract_features(val_loader,   use_proj=False)

print(f"Kształt feat: {train_feat.shape}")
print(f"Średnia: {train_feat.mean():.4f} | std: {train_feat.std():.4f}")

evaluate_knn(train_feat, train_lbl, val_feat, val_lbl, label="backbone")
evaluate_linear_probe(train_feat, train_lbl, val_feat, val_lbl, label="backbone")
pca_stats(train_feat, label="backbone")

if args.tsne:
    plot_tsne(val_feat[:2000], val_lbl[:2000],
              path=os.path.join(args.image_dir, f"{tag}_backbone_tsne.png"),
              label=f"{tag}/backbone")

print("\n[2/2] Wyciąganie cech projektora (proj)...")
train_proj, _ = extract_features(train_loader, use_proj=True)
val_proj,   _ = extract_features(val_loader,   use_proj=True)

print(f"Kształt proj: {train_proj.shape}")
print(f"Średnia: {train_proj.mean():.4f} | std: {train_proj.std():.4f}")

evaluate_knn(train_proj, train_lbl, val_proj, val_lbl, label="projector")
evaluate_linear_probe(train_proj, train_lbl, val_proj, val_lbl, label="projector")
pca_stats(train_proj, label="projector")

if args.tsne:
    plot_tsne(val_proj[:2000], val_lbl[:2000],
              path=os.path.join(args.image_dir, f"{tag}_proj_tsne.png"),
              label=f"{tag}/projector")

print("\n" + "="*60)
print("Ewaluacja zakończona.")
