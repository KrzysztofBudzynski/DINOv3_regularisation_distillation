import copy
import os, sys, random
import argparse
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
import tqdm

from utils.functions import freeze_encoder_except_last_n, lambda_schedule
from utils.models import LeJEPA, LeJEPA_noproj
from utils.regularisations import SIGReg, IMQKSDReg, VICReg
from utils.losses import dino_loss, ArcFaceHead
from utils.data import MultiViewDatasetWithLabels

parser = argparse.ArgumentParser()
parser.add_argument("--dataset",              type=str,   default="rp2k")
parser.add_argument("--data_root",            type=str,   default="/data/rp2k_no_duplicates_N_50_M_120")
parser.add_argument("--reg_type",             type=str,   default="none",
                    choices=["none", "sigreg", "imqksd", "vicreg"])
parser.add_argument("--reg_target",           type=str,   default="head",
                    choices=["head", "embedding"])
parser.add_argument("--lambda_reg",           type=float, default=0.001)
parser.add_argument("--vicreg_gamma",         type=float, default=1.0,
                    help="Próg odch. std w członie variance VICReg")
parser.add_argument("--vicreg_mu",            type=float, default=25.0,
                    help="Waga członu variance w VICReg")
parser.add_argument("--vicreg_nu",            type=float, default=1.0,
                    help="Waga członu covariance w VICReg")
parser.add_argument("--use_proj",             action="store_true")
parser.add_argument("--proj_dim",             type=int,   default=256)
parser.add_argument("--unfreeze_blocks",      type=int,   default=4)
parser.add_argument("--epochs",               type=int,   default=50)
parser.add_argument("--batch_size",           type=int,   default=256)
parser.add_argument("--lr",                   type=float, default=5e-5)
parser.add_argument("--n_global_views",       type=int,   default=2)
parser.add_argument("--n_local_views",        type=int,   default=6)
parser.add_argument("--tau_s",                type=float, default=0.1)
parser.add_argument("--tau_t",                type=float, default=0.04)
parser.add_argument("--ema_decay",            type=float, default=0.996)
parser.add_argument("--center_momentum",      type=float, default=0.9)
parser.add_argument("--lambda_warmup_epochs", type=int,   default=10)
parser.add_argument("--patience",             type=int,   default=10)
parser.add_argument("--output_dir",           type=str,   default="../logs")
parser.add_argument("--device",               type=str,   default="cuda:0")
parser.add_argument("--tag",                  type=str,   default="")
parser.add_argument("--arcface",              action="store_true",
                    help="Włącz stratę arcface na osadzeniach")
parser.add_argument("--arcface_weight",       type=float, default=1.0,
                    help="Waga straty arcface względem straty dino")
parser.add_argument("--arcface_s",            type=float, default=30.0,
                    help="Skala w arcface")
parser.add_argument("--arcface_m",            type=float, default=0.5,
                    help="Margines kątowy w arcface")
parser.add_argument("--arcface_warmup_epochs",type=int,   default=5,
                    help="Warmup epok dla wagi arcface")
parser.add_argument("--class_fraction",       type=float, default=1.0,
                    help="Ułamek klas używanych do treningu (0 < x ≤ 1.0). "
                         "Klasy wybierane losowo z ustalonym seedem. "
                         "Domyślnie 1.0 – cały zbiór.")
parser.add_argument("--seed",                 type=int, default=42,
                    help="Seed dla kolejności batchy i inicjalizacji wag. "
                         "Nie wpływa na podział klas (stałe 42).")

args = parser.parse_args()

if args.tag == "":
    proj_suffix = "_proj" if args.use_proj else "_noproj"
    reg_suffix  = f"_{args.reg_type}_{args.reg_target}" if args.reg_type != "none" else ""
    if args.reg_type == "vicreg":
        reg_suffix += f"_g{args.vicreg_gamma}_mu{args.vicreg_mu}_nu{args.vicreg_nu}"
    arc_suffix  = f"_arcface_s{args.arcface_s}_m{args.arcface_m}" if args.arcface else ""
    cls_suffix  = f"_cls{args.class_fraction:.2f}" if args.class_fraction < 1.0 else ""
    args.tag    = (f"dino_ft{proj_suffix}{reg_suffix}{arc_suffix}{cls_suffix}"
                   f"_ft{args.unfreeze_blocks}_lr{args.lr}_lam{args.lambda_reg}")

DEVICE = args.device if torch.cuda.is_available() else "cpu"
print(f"Urządzenie: {DEVICE}")

if args.seed is not None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(f"Seed: {args.seed}")

os.makedirs(args.output_dir, exist_ok=True)
log_path = os.path.join(args.output_dir, f"train_log_{args.tag}.csv")
with open(log_path, "w", newline="") as f:
    csv.writer(f).writerow(["epoch", "dino_loss", "arcface_loss",
                             "reg_loss", "lambda_eff", "arcface_w", "total_loss"])


_all_classes = sorted(os.listdir(os.path.join(args.data_root, "train")))
_all_classes = [c for c in _all_classes
                if os.path.isdir(os.path.join(args.data_root, "train", c))]

if not (0.0 < args.class_fraction <= 1.0):
    raise ValueError(f"--class_fraction musi być w przedziale (0, 1], "
                     f"otrzymano: {args.class_fraction}")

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


train_dataset = MultiViewDatasetWithLabels(
    os.path.join(args.data_root, "train"),
    n_global=args.n_global_views,
    n_local=args.n_local_views,
    dataset=args.dataset,
    allowed_classes=selected_classes if args.class_fraction < 1.0 else None,
)
train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                          shuffle=True, num_workers=8, pin_memory=True)

model = LeJEPA(out_dims=args.proj_dim).to(DEVICE) if args.use_proj else LeJEPA_noproj().to(DEVICE)

freeze_encoder_except_last_n(model, args.unfreeze_blocks)

teacher = copy.deepcopy(model)
for p in teacher.parameters():
    p.requires_grad = False
teacher.eval()

_x = torch.zeros(1, 1, 3, 224, 224, device=DEVICE)
with torch.no_grad():
    _, _proj = teacher(_x)
out_dim = _proj.shape[-1]
print(f"Wymiar projekcji: {out_dim}")

center = torch.zeros(out_dim, device=DEVICE)

n_classes = len(selected_classes)
print(f"Liczba klas (trening): {n_classes} / {len(_all_classes)} wszystkich")

arcface_head = None
if args.arcface:
    arcface_head = ArcFaceHead(
        in_dim=384,
        n_classes=n_classes,
        s=args.arcface_s,
        m=args.arcface_m,
    ).to(DEVICE)
    print(f"ArcFace: s={args.arcface_s}, m={args.arcface_m}, n_classes={n_classes}")

regularizer = None
if args.reg_type == "sigreg":
    regularizer = SIGReg(device=DEVICE).to(DEVICE)
elif args.reg_type == "imqksd":
    regularizer = IMQKSDReg(device=DEVICE).to(DEVICE)
elif args.reg_type == "vicreg":
    regularizer = VICReg(
        gamma=args.vicreg_gamma,
        mu=args.vicreg_mu,
        nu=args.vicreg_nu,
    ).to(DEVICE)
    print(f"VICReg: gamma={args.vicreg_gamma}, mu={args.vicreg_mu}, "
          f"nu={args.vicreg_nu}, target={args.reg_target}")

params = list(filter(lambda p: p.requires_grad, model.parameters()))
if arcface_head is not None:
    params += list(arcface_head.parameters())

opt    = AdamW(params, lr=args.lr, weight_decay=1e-5)
scaler = GradScaler()

def ema_update(student: nn.Module, teacher: nn.Module, decay: float):
    with torch.no_grad():
        for ps, pt in zip(student.parameters(), teacher.parameters()):
            pt.data.mul_(decay).add_((1.0 - decay) * ps.data)

best_dino_loss   = float("inf")
patience_counter = 0

for epoch in range(args.epochs):
    model.train()
    if arcface_head is not None:
        arcface_head.train()
    teacher.eval()

    dino_epoch    = 0.0
    arcface_epoch = 0.0
    reg_epoch     = 0.0
    total_epoch   = 0.0
    steps         = 0

    lambda_eff   = lambda_schedule(epoch, args.lambda_warmup_epochs, args.lambda_reg)

    arcface_w    = lambda_schedule(epoch, args.arcface_warmup_epochs, args.arcface_weight)

    pbar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
    for batch in pbar:
        global_views = batch["global"].to(DEVICE, non_blocking=True)
        local_views  = batch["local"].to(DEVICE,  non_blocking=True)
        labels       = batch["label"].to(DEVICE,  non_blocking=True)

        opt.zero_grad()

        with autocast(DEVICE):
            with torch.no_grad():
                _, teacher_proj = teacher(global_views)

            student_emb_global, student_proj_global = model(global_views)
            student_emb_local,  student_proj_local  = model(local_views)
            student_proj = torch.cat([student_proj_global, student_proj_local], dim=1)
            student_emb  = torch.cat([student_emb_global,  student_emb_local],  dim=1)

            loss_dino = torch.tensor(0.0, device=DEVICE)
            n_pairs   = 0
            Vg = teacher_proj.shape[1]
            for v in range(student_proj.shape[1]):
                for t in range(Vg):
                    if v == t:
                        continue
                    loss_dino = loss_dino + dino_loss(
                        student_proj[:, v], teacher_proj[:, t], center,
                        tau_s=args.tau_s, tau_t=args.tau_t,
                    )
                    n_pairs += 1
            loss_dino = loss_dino / max(n_pairs, 1)

            loss_arcface = torch.tensor(0.0, device=DEVICE)
            if arcface_head is not None:
                emb_for_arc = student_emb_global[:, 0, :]  # (N, 384)
                loss_arcface = arcface_head(emb_for_arc, labels)

            loss_reg = torch.tensor(0.0, device=DEVICE)
            if regularizer is not None:
                reg_target = student_emb if args.reg_target == "embedding" else student_proj
                loss_reg = regularizer(reg_target).mean()

            total_loss = (loss_dino
                          + arcface_w    * loss_arcface
                          + lambda_eff   * loss_reg)

        scaler.scale(total_loss).backward()
        scaler.step(opt)
        scaler.update()

        ema_update(model, teacher, args.ema_decay)

        with torch.no_grad():
            batch_center = teacher_proj.reshape(-1, out_dim).mean(0)
            center.mul_(args.center_momentum).add_((1.0 - args.center_momentum) * batch_center)

        dino_epoch    += loss_dino.item()
        arcface_epoch += loss_arcface.item()
        reg_epoch     += loss_reg.item()
        total_epoch   += total_loss.item()
        steps         += 1

        pbar.set_postfix({
            "dino": f"{loss_dino.item():.4f}",
            "arc":  f"{loss_arcface.item():.4f}",
            "reg":  f"{loss_reg.item():.4f}",
            "tot":  f"{total_loss.item():.4f}",
        })

    dino_avg    = dino_epoch    / steps
    arcface_avg = arcface_epoch / steps
    reg_avg     = reg_epoch     / steps
    total_avg   = total_epoch   / steps

    with open(log_path, "a", newline="") as f:
        csv.writer(f).writerow([epoch+1, dino_avg, arcface_avg,
                                 reg_avg, lambda_eff, arcface_w, total_avg])

    print(f"[{args.tag}] Epoch {epoch+1:3d} | "
          f"dino: {dino_avg:.5f} | arc: {arcface_avg:.5f} | "
          f"reg: {reg_avg:.5f} | λ: {lambda_eff:.5f} | "
          f"arc_w: {arcface_w:.5f} | total: {total_avg:.5f}")

    if dino_avg < best_dino_loss - 1e-5:
        best_dino_loss   = dino_avg
        patience_counter = 0
        inner = model.module if isinstance(model, nn.DataParallel) else model
        torch.save(inner.encoder.state_dict(),
                   os.path.join(args.output_dir, f"best_encoder_{args.tag}.pt"))
        torch.save(inner.state_dict(),
                   os.path.join(args.output_dir, f"best_full_{args.tag}.pt"))

        checkpoint = {"encoder": inner.state_dict()}
        if arcface_head is not None:
            checkpoint["arcface_head"] = arcface_head.state_dict()
            checkpoint["arcface_config"] = {
                "in_dim":    384,
                "n_classes": n_classes,
                "s":         args.arcface_s,
                "m":         args.arcface_m,
            }
        torch.save(checkpoint,
                   os.path.join(args.output_dir, f"best_ckpt_{args.tag}.pt"))
    else:
        patience_counter += 1
        print(f"  Early stopping: {patience_counter}/{args.patience} "
              f"(best dino: {best_dino_loss:.5f})")
        if patience_counter >= args.patience:
            print("Early stopping.")
            break

inner = model.module if isinstance(model, nn.DataParallel) else model
torch.save(inner.encoder.state_dict(),
           os.path.join(args.output_dir, f"final_encoder_{args.tag}.pt"))
torch.save(inner.state_dict(),
           os.path.join(args.output_dir, f"final_full_{args.tag}.pt"))

checkpoint = {"encoder": inner.state_dict()}
if arcface_head is not None:
    checkpoint["arcface_head"] = arcface_head.state_dict()
    checkpoint["arcface_config"] = {
        "in_dim":    384,
        "n_classes": n_classes,
        "s":         args.arcface_s,
        "m":         args.arcface_m,
    }
torch.save(checkpoint, os.path.join(args.output_dir, f"final_ckpt_{args.tag}.pt"))
print(f"Zapisano model (tag = {args.tag})")
print("Trening zakończony.")