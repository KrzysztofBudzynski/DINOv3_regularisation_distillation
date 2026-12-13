import os
import random
import argparse
import csv
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms, models
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import train_test_split
import tqdm

from utils.functions import load_encoder, lambda_schedule
from utils.regularisations import SIGReg, IMQKSDReg, VICReg
from utils.models import StudentWithProjector
from utils.losses import rsd_loss, hinton_kd_loss
from utils.data import RemappedSubset
from mapminer import models as mapminer_models

torch.multiprocessing.set_sharing_strategy('file_system')

parser = argparse.ArgumentParser(description="Destylacja cech ViT → CNN (RSD)")
parser.add_argument("--data_root",            type=str,   default="/data/rp2k_no_duplicates_N_50_M_120")
parser.add_argument("--dataset",              type=str,   default="rp2k")
parser.add_argument("--teacher_model",        type=str,   default=None,
                    help="Ścieżka do enkodera nauczyciela (None = pretrained DINOv3)")
parser.add_argument("--student_arch",         type=str,   default="resnet50",
                    choices=["resnet50", "resnet18", "mobilenetv2", "mobilenetv3"])
parser.add_argument("--reg_type",             type=str,   default="none",
                    choices=["none", "sigreg", "imqksd", "vicreg"])
parser.add_argument("--lambda_reg",           type=float, default=0.001)
parser.add_argument("--vicreg_gamma",         type=float, default=1.0,
                    help="Próg odch. std w członie variance VICReg")
parser.add_argument("--vicreg_mu",            type=float, default=25.0,
                    help="Waga członu variance w VICReg")
parser.add_argument("--vicreg_nu",            type=float, default=1.0,
                    help="Waga członu covariance w VICReg")
parser.add_argument("--lambda_warmup_epochs", type=int,   default=10)
parser.add_argument("--distill_weight",       type=float, default=1.0,
                    help="Waga straty destylacji względem CE")
parser.add_argument("--kappa",                type=float, default=1.0,
                    help="Waga elementów poza-diagonalnych w RSD loss")
parser.add_argument("--teacher_head",         type=str,   default=None,
                    help="Ścieżka do zapisanej głowy liniowej nauczyciela "
                         "(nn.Linear – format z linear_probe.py). "
                         "Jeśli podana, aktywuje destylację Hintona na logitach.")
parser.add_argument("--kd_weight",            type=float, default=1.0,
                    help="Waga straty Hintona względem CE (aktywna tylko z --teacher_head)")
parser.add_argument("--kd_temperature",       type=float, default=4.0,
                    help="Temperatura wygładzania w destylacji Hintona (T≥1)")
parser.add_argument("--epochs",               type=int,   default=50)
parser.add_argument("--batch_size",           type=int,   default=256)
parser.add_argument("--lr",                   type=float, default=5e-5)
parser.add_argument("--weight_decay",         type=float, default=1e-5)
parser.add_argument("--patience",             type=int,   default=10)
parser.add_argument("--num_workers",          type=int,   default=8)
parser.add_argument("--output_dir",           type=str,   default="../modele")
parser.add_argument("--log_dir",              type=str,   default="../logs")
parser.add_argument("--device",               type=str,   default="cuda:0")
parser.add_argument("--tag",                  type=str,   default="")
parser.add_argument("--class_fraction",       type=float, default=1.0,
                    help="Ułamek klas używanych do treningu (0 < x ≤ 1.0). "
                         "Klasy wybierane losowo z ustalonym seedem. "
                         "Domyślnie 1.0 – cały zbiór.")
parser.add_argument("--seed",          type=int, default=None,
                    help="Seed dla inicjalizacji wag, kolejności batchy i augmentacji. "
                         "Nie wpływa na podział klas ani train/val (stałe 42). "
                         "None = zachowanie jak dotychczas (bez seedowania).")
parser.add_argument("--deterministic", action="store_true",
                    help="cudnn.deterministic=True, benchmark=False (wolniej).")
parser.add_argument("--reg_target",    type=str, default="backbone",
                    choices=["backbone", "proj", "both"],
                    help="Gdzie stosować regularyzację ucznia: cechy backbone'u, "
                         "wyjście projektora lub oba.")

args = parser.parse_args()

if args.tag == "":
    teacher_tag = "pretrained" if args.teacher_model is None else "finetuned"
    args.tag = (f"distill_{args.student_arch}_{teacher_tag}"
                f"_reg{args.reg_type}_{args.reg_target}_lam{args.lambda_reg}"
                + (f"_cls{args.class_fraction:.2f}" if args.class_fraction < 1.0 else "")
                + f"_dw{args.distill_weight}"
                + (f"_seed{args.seed}" if args.seed is not None else ""))

DEVICE = args.device if torch.cuda.is_available() else "cpu"
print(f"Urządzenie: {DEVICE}")

if not (0.0 < args.class_fraction <= 1.0):
    raise ValueError(f"--class_fraction musi być w przedziale (0, 1], "
                     f"otrzymano: {args.class_fraction}")

_all_classes = sorted(os.listdir(os.path.join(args.data_root, "train")))
_all_classes = [c for c in _all_classes
                if os.path.isdir(os.path.join(args.data_root, "train", c))]

if args.class_fraction < 1.0:
    rng = np.random.default_rng(42)
    n_selected = max(1, int(round(len(_all_classes) * args.class_fraction)))
    selected_classes = sorted(
        rng.choice(_all_classes, size=n_selected, replace=False).tolist()
    )
    print(f"Podzbiór klas: {n_selected}/{len(_all_classes)} "
          f"(class_fraction={args.class_fraction:.2f})")
else:
    selected_classes = _all_classes
    print(f"Trening na pełnym zbiorze: {len(_all_classes)} klas.")

def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)

train_gen = None
if args.seed is not None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    train_gen = torch.Generator()
    train_gen.manual_seed(args.seed)
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Seed: {args.seed}")

os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(args.log_dir,    exist_ok=True)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    #transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

full_dataset_all = datasets.ImageFolder(
    os.path.join(args.data_root, "train"),
    transform=train_transform,
)
full_n_classes = len(full_dataset_all.classes)
print(f"Liczba wszystkich klas w folderze: {full_n_classes}")

selected_orig_indices = [full_dataset_all.class_to_idx[cls] for cls in selected_classes]
class_to_new_idx = {orig: new for new, orig in enumerate(selected_orig_indices)}

n_classes = len(selected_classes)
print(f"Liczba klas (subzbioru): {n_classes}")

targets = np.array(full_dataset_all.targets)

# Podział 80/20 próbek z folderu train/, tylko dla wybranych klas
# (class_fraction), stratyfikowany po klasie, stały random_state=42.
selected_idx = np.where(np.isin(targets, selected_orig_indices))[0]
train_idx, val_idx = train_test_split(
    selected_idx, test_size=0.2,
    stratify=targets[selected_idx], random_state=42,
)


class SubsetRemapped(Dataset):
    """Podzbiór próbek (po indeksach) z remapowaniem etykiet orig -> 0..n-1."""
    def __init__(self, base, indices, mapping):
        self.base, self.indices, self.mapping = base, indices, mapping

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y = self.base[int(self.indices[i])]
        return x, self.mapping[y]


val_dataset_full = datasets.ImageFolder(
    os.path.join(args.data_root, "train"),
    transform=val_transform,
)
# te same pliki, ale rozłączne indeksy: train z augmentacjami, val bez
train_dataset = SubsetRemapped(full_dataset_all,  train_idx, class_to_new_idx)
val_dataset   = SubsetRemapped(val_dataset_full, val_idx,   class_to_new_idx)

train_loader = DataLoader(train_dataset,
                          batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True,
                          generator=train_gen, worker_init_fn=seed_worker)
val_loader   = DataLoader(val_dataset,
                          batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True,
                          worker_init_fn=seed_worker)
print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

if args.teacher_model is None:
    print("Ładowanie DINOv3 ViT-S (pretrained)...")
    teacher_encoder = mapminer_models.DINOv3(architecture="vit-s", pretrained=True)
else:
    print(f"Ładowanie nauczyciela: {args.teacher_model}")
    teacher_encoder = load_encoder(args.teacher_model, DEVICE)

teacher_encoder = teacher_encoder.to(DEVICE)
teacher_encoder.eval()
for p in teacher_encoder.parameters():
    p.requires_grad = False

TEACHER_DIM = 384

if args.teacher_head is not None:
    print(f"Ładowanie głowy liniowej nauczyciela: {args.teacher_head}")
    head_sd = torch.load(args.teacher_head, map_location=DEVICE)
    teacher_head = nn.Linear(TEACHER_DIM, full_n_classes).to(DEVICE)
    try:
        teacher_head.load_state_dict(head_sd)
    except RuntimeError as e:
        raise RuntimeError(
            "Głowa liniowa nauczyciela ma inny kształt niż nn.Linear(384, "
            f"{full_n_classes}) (liczba klas w --teacher_head != liczba klas "
            "w pełnym train/). Sonda Hintona musi być wytrenowana na pełnym "
            "zbiorze klas (linear_probe.py bez --class_fraction); podzbiór "
            "klas jest wycinany indeksami selected_orig_indices.") from e
    teacher_head.eval()
    for p in teacher_head.parameters():
        p.requires_grad = False
    USE_HINTON = True
    print(f"Destylacja Hintona aktywna: kd_weight={args.kd_weight}, T={args.kd_temperature}")
else:
    teacher_head = None
    USE_HINTON   = False
    print("Destylacja Hintona nieaktywna (--teacher_head nie podany). "
          "Aby użyć destylacji Hintona, wytrenuj głowę liniową skryptem "
          "linear_probe.py i podaj ścieżkę do zapisanego pliku .pt.")

student = StudentWithProjector(
    arch=args.student_arch,
    n_classes=n_classes,
    teacher_dim=TEACHER_DIM,
    pretrained=True,
).to(DEVICE)
print(f"Uczeń: {args.student_arch} | "
      f"student_dim={student.student_dim} → teacher_dim={TEACHER_DIM}")

criterion_ce = nn.CrossEntropyLoss()

def make_regularizer():
    if args.reg_type == "sigreg":
        return SIGReg(device=DEVICE).to(DEVICE)
    if args.reg_type == "imqksd":
        return IMQKSDReg(device=DEVICE).to(DEVICE)
    if args.reg_type == "vicreg":
        return VICReg(gamma=args.vicreg_gamma, mu=args.vicreg_mu,
                      nu=args.vicreg_nu).to(DEVICE)
    return None

reg_backbone = make_regularizer() if args.reg_target in ("backbone", "both") else None
reg_proj     = make_regularizer() if args.reg_target in ("proj", "both") else None
print(f"Regularyzacja: {args.reg_type} @ {args.reg_target}")

optimizer = AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
scaler    = GradScaler()

log_path = os.path.join(args.log_dir, f"train_log_{args.tag}.csv")
with open(log_path, "w", newline="") as f:
    csv.writer(f).writerow(["epoch", "ce_loss", "rsd_loss", "kd_loss", "reg_loss",
                         "lambda_eff", "total_loss", "train_acc", "val_acc", "best_val_acc"])

best_val_acc     = 0.0
patience_counter = 0

for epoch in range(args.epochs):
    student.train()
    lambda_eff = lambda_schedule(epoch, args.lambda_warmup_epochs, args.lambda_reg)

    ce_epoch, rsd_epoch, kd_epoch, reg_epoch, total_epoch = 0.0, 0.0, 0.0, 0.0, 0.0
    steps = 0

    pbar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

    train_total, train_correct = 0, 0
    for images, labels in pbar:
        images  = images.to(DEVICE, non_blocking=True)
        labels  = labels.to(DEVICE, non_blocking=True)

        with torch.no_grad():
            # Obrazy z train_transform mają już normalizację ImageNet – są podawane
            # do enkodera bezpośrednio. POPRAWIONY BŁĄD: wcześniejsza wersja robiła
            # rzut uint8 -> encoder.normalize, co przy już znormalizowanych wejściach
            # dwukrotnie normalizowało i kwantyzowało cech… nauczyciela.
            t_feats = teacher_encoder.model.forward_features(images)["x_norm_clstoken"]
            t_logits = teacher_head(t_feats) if USE_HINTON else None
            if USE_HINTON:
                t_logits = t_logits[:, selected_orig_indices]

        optimizer.zero_grad()
        with autocast(DEVICE):
            logits, s_feats, s_proj = student(images)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

            loss_ce = criterion_ce(logits, labels)

            # RSD łączy cechy nauczyciela (x_norm_clstoken, 384-d) z wyjściem
            # projektora ucznia – projector ma wymiar teacher_dim, więc macierz
            # korelacji krzyżowej jest poprawnie wymiarowa.
            loss_rsd = rsd_loss(t_feats, s_proj, kappa=args.kappa)

            if USE_HINTON:
                loss_kd = hinton_kd_loss(logits, t_logits,
                                         temperature=args.kd_temperature)
            else:
                loss_kd = torch.tensor(0.0, device=DEVICE)
                
            reg_loss = torch.tensor(0.0, device=DEVICE)
            if reg_backbone is not None:
                reg_loss = reg_loss + reg_backbone(s_feats.unsqueeze(1)).mean()
            if reg_proj is not None:
                reg_loss = reg_loss + reg_proj(s_proj.unsqueeze(1)).mean()

            total_loss = (loss_ce
                          + args.distill_weight * loss_rsd
                          + args.kd_weight      * loss_kd
                          + lambda_eff          * reg_loss)
        train_acc = train_correct / train_total

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        ce_epoch    += loss_ce.item()
        rsd_epoch   += loss_rsd.item()
        kd_epoch    += loss_kd.item()
        reg_epoch   += reg_loss.item()
        total_epoch += total_loss.item()
        steps       += 1

        pbar.set_postfix({
            "ce":    f"{loss_ce.item():.4f}",
            "rsd":   f"{loss_rsd.item():.4f}",
            "kd":    f"{loss_kd.item():.4f}",
            "reg":   f"{reg_loss.item():.4f}",
            "total": f"{total_loss.item():.4f}",
        })

    scheduler.step()

    student.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            with autocast(DEVICE):
                logits, _, _ = student(images)
            val_correct += (logits.argmax(1) == labels).sum().item()
            val_total   += labels.size(0)
    val_acc = val_correct / val_total

    ce_avg    = ce_epoch    / steps
    rsd_avg   = rsd_epoch   / steps
    kd_avg    = kd_epoch    / steps
    reg_avg   = reg_epoch   / steps
    total_avg = total_epoch / steps

    print(f"[{args.tag}] Epoch {epoch+1:3d} | "
          f"ce: {ce_avg:.4f} | rsd: {rsd_avg:.4f} | kd: {kd_avg:.4f} | "
          f"reg: {reg_avg:.4f} | λ: {lambda_eff:.5f} | "
          f"total: {total_avg:.4f} | train_acc: {train_acc:.4f} | val_acc: {val_acc:.4f}")

    with open(log_path, "a", newline="") as f:
        csv.writer(f).writerow([epoch+1, ce_avg, rsd_avg, kd_avg, reg_avg, 
                            lambda_eff, total_avg, train_acc, val_acc, best_val_acc])

    if val_acc > best_val_acc:
        best_val_acc     = val_acc
        patience_counter = 0
        torch.save(student.state_dict(),
                   os.path.join(args.output_dir, f"best_{args.tag}.pt"))
        print(f"Nowy najlepszy model: val_acc={best_val_acc:.4f}")
    else:
        patience_counter += 1
        print(f"  Early stopping: {patience_counter}/{args.patience} "
              f"(best: {best_val_acc:.4f})")
        if patience_counter >= args.patience:
            print("Zatrzymuję trening.")
            break

torch.save(student.state_dict(),
           os.path.join(args.output_dir, f"final_{args.tag}.pt"))
print(f"\nNajlepsza val_acc: {best_val_acc:.4f}")
print("Trening zakończony")
