# Embedding Regularization Methods in Knowledge Distillation / Metody regularyzacji osadzeń w destylacji wiedzy

**Language / Język:** [Polski](#polski) | [English](#english)

---

<a name="polski"></a>
# Polski

Repozytorium zawiera kluczowe skrypty eksperymentalne oraz wyniki pracy magisterskiej
inż. Krzysztofa Budzyńskiego (promotor: dr inż. Grzegorz Sarwas, Warsaw University of
Technology, 2026).

Praca dotyczy wykorzystania metod regularyzacji osadzeń (embedding regularization)
w procesie destylacji wiedzy pomiędzy modelem nauczyciela opartym na transformery
wizyjnego (DINOv3 ViT-S) a modelami ucznia wykorzystującymi sieci splotowe
(ResNet50, MobileNetV3-Small). Badania przeprowadzono na zbiorze RP2K w zadaniu
klasyfikacji drobnoziarnistej produktów z półek sklepowych (SKU).

## Struktura repozytorium

```
repo/
├── dino_finetune.py      # Dostrajanie DINOv3 ViT-S (DINO + SIGReg/VICReg/ArcFace)
├── distill.py            # Destylacja wiedzy: nauczyciel (ViT) → uczeń (CNN)
├── knn_probe_eval.py     # Ewaluacja enkodera: k-NN + sonda liniowa
├── student_eval.py       # Ewaluacja ucznia: k-NN + sonda liniowa (backbone/proj)
├── utils/                # Pomocnicze moduły (losses, regularisations, models, data)
├── test_repo_scripts.py  # Testy weryfikacyjne (syntetyczne, bez GPU)
├── README.md             # Ten plik (PL + EN)
└── results/              # Wyniki eksperymentów + skrypty bash + linear_probe.py
    ├── eval_summary_best_hash.csv   # podsumowanie (mean/std/CI95 per konfiguracja)
    ├── eval_raw_best_hash.csv       # surowe wyniki per seed
    ├── dataset_report.txt           # raport zbioru RP2K
    ├── linear_probe.py              # sonda liniowa (głowy nauczyciela do KD)
    ├── eval_rp2k.sh                 # runner ewaluacji enkodera
    └── bash/                        # 33 skrypty bash: distill_*, eval_*, run_ablation
```

## Zbiór danych

**RP2K** (Retail Product Recognition Dataset) — drobnoziarnista klasyfikacja produktów
detalicznych. Wersja oczyszczona z duplikatów:

| Podzbiór | Liczba klas | Obrazy | Min/Max na klasę |
|----------|-------------|--------|-------------------|
| train    | 1076        | 101 915 | 46 / 109        |
| val      | 1076        | 5 423   | 2 / 6           |
| test     | 1076        | 5 423   | 2 / 6           |
| **Razem**| **1076**    | **112 761** | —            |

Ścieżka do danych (maszyna GPU): `/data/rp2k_no_duplicates_N_50_M_120`

## Architektury modeli

### Nauczyciel: DINOv3 ViT-S
- 12 bloków transformera, wymiar reprezentacji: **384**
- Głowa projekcyjna: 384 → 2048 → 2048 → **256**
- Dostrajane: ostatnie **4 bloki** (pierwsze 8 zamrożone)
- Trening: samonadzorowany mechanizm DINO (EMA nauczyciel–uczeń)

### Uczenie: ResNet50 / MobileNetV3-Small
- ResNet50: wymiar cech backbone **2048**, projekcja 2048 → 4096 → **384**
- MobileNetV3-Small: wymiar cech backbone **576**, projekcja 576 → 1152 → **384**
- Trening: nadzorowany (entropia krzyżowa) + destylacja (RSD / Hinton KD)

## Kluczowe konfiguracje eksperymentów

### Dostrajanie nauczyciela (dino_finetune.py)

| Parametr | Wartość |
|----------|---------|
| Optymalizator | AdamW, lr = 5·10⁻⁵, weight_decay = 10⁻⁵ |
| Maks. epok | 50 (early stopping, cierpliwość 10) |
| Batch | 256 |
| Widoki globalne | N_g = 2 (224×224) |
| Widoki lokalne | N_l = 6 (96×96) |
| τ_t (nauczyciel DINO) | 0.04 |
| τ_s (uczeń DINO) | 0.1 |
| m_center | 0.9 |
| m_EMA | 0.996 |
| λ_reg (SIGReg/VICReg) | ∈ {10⁻⁴, 10⁻³, 10⁻², **10⁻¹**, 1} — najlepsze: 0.1 |
| ArcFace: s / m | 30 / 0.5 |
| Augmentacja | rp2k (bez silnej modyfikacji kolorów) |

**Regularyzacje osadzeń badane podczas dostrajania:**
- **SIGReg** (SIGnature Regularization) — niewymaga etykiet, dąży do izotropii
- **VICReg** (Variance-Invariance-Covariance) — niewymaga etykiet; γ=1.0, μ=25.0, ν=1.0
- **ArcFace** — nadzorowana, margines kątowy m=0.5, skala s=30

### Destylacja wiedzy (distill.py)

| Parametr | Wartość |
|----------|---------|
| Optymalizator | AdamW, lr = 5·10⁻⁵, weight_decay = 10⁻⁵ |
| Scheduler | CosineAnnealingLR (η_min = 10⁻⁶) |
| Maks. epok | 50 (early stopping, cierpliwość 10) |
| Batch | 256 |
| Podział train/val | 80/20 (seed=42, stratified) z folderu train/ |
| Class fraction | 0.7 (753 z 1076 klas; 323 klas OOD) |
| RSD: κ (kappa) | ∈ {1, 2, 4} |
| Hinton KD: T | 4 |
| λ_reg ucznia | ∈ {10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1} |
| Warmup λ | 10 epok (liniowy) |
| Augmentacja | RandomResizedCrop(224, 0.5–1.0), Affine(±10°, translate 5%) |
| Normalizacja | ImageNet (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) |

**Metody destylacji:**
- **RSD** (Redundancy Suppression Loss) — destylacja cech (korelacja krzyżowa)
- **Hinton KD** — destylacja logitów (softmax z temperaturą T=4)

### Ewaluacja (knn_probe_eval.py, student_eval.py)

| Parametr | Wartość |
|----------|---------|
| k-NN | k ∈ {1, 3, 5, 11, 21}, cosine similarity |
| Sonda liniowa | Adam, lr = 10⁻⁴, 100 epok, batch 256 |
| PCA-99% | liczba składowych dla 99% wariancji / wymiar × 100% |
| Podział testowy | val + test → 60/40 support/query (seed=42) |
| Tryb OOD | --ood 0.7 → ewaluacja na 323 klasach niewidzianych |
| Tryb unseen | --unseen → klasy znane/nieznane 60/40 |

## Najważniejsze wyniki

### Dostrajanie nauczyciela (Tabela 2 — wszystkie klasy, λ_reg = 0.1)

| Metryka | Pretrained | Bez reg. | SIGReg | VICReg | ArcFace |
|---------|-----------|----------|--------|--------|---------|
| k-NN k=1 | 77.99% | 60.36% | **84.04%** | 71.62% | **97.10%** |
| Top-1 | 85.35% | 24.29% | 92.91% | 89.92% | **97.46%** |
| Top-5 | 96.68% | 44.62% | 98.52% | 97.89% | **99.37%** |
| PCA-99% | 83.1% | 18.2% | 86.5% | 84.9% | **90.6%** |

**Wnioski:** Dostrajanie bez regularyzacji prowadzi do degradacji (Top-1 spada
z 85.35% do 24.29%). SIGReg jest najlepszą metodą niewymagającą etykiet; ArcFace
osiąga najwyższą skuteczność dzięki wykorzystaniu etykiet klas.

### Dostrajanie nauczyciela (Tabela 4 — klasy niewidziane, 30% klas)

| Metryka | Pretrained | Bez reg. | SIGReg | VICReg | ArcFace |
|---------|-----------|----------|--------|--------|---------|
| k-NN k=1 | 71.29% | 51.17% | **83.46%** | 71.14% | **88.92%** |
| Top-1 | 48.52% | 6.08% | 76.76% | 66.61% | **82.53%** |
| Top-5 | 76.44% | 15.13% | 90.48% | 86.43% | **95.32%** |
| Top-20 | 88.30% | 29.17% | 96.57% | 91.11% | **97.82%** |

**Wnioski:** Degeneracja reprezentacji szczególnie ogranicza generalizację na nowe
klasy. SIGReg i ArcFace skutecznie przeciwdziałają temu zjawisku.

### Destylacja — ResNet50, wszystkie klasy (Tabela 5, wybrane warianty)

| Wariant | k-NN k=1 | Top-1 | PCA-99% |
|---------|----------|-------|---------|
| Nadzorowany CNN (odniesienie) | 88.33% | 79.21% | 67.8% |
| RSD + SIGReg (backbone), λ=0.001 | 88.56% | 84.29% | 75.6% |
| RSD + VICReg (proj), λ=0.001 | 89.06% | **86.24%** | 89.6% |
| RSD z nauczycielem ArcFace (proj), α=1 | **93.47%** | **92.82%** | **94.3%** |
| KD baseline (backbone), α=1 | 89.94% | 83.57% | 79.2% |

### Destylacja — MobileNetV3-Small, wszystkie klasy (Tabela 6, wybrane warianty)

| Wariant | k-NN k=1 | Top-1 | PCA-99% |
|---------|----------|-------|---------|
| Nadzorowany CNN (odniesienie) | 81.94% | 74.04% | 82.6% |
| RSD + VICReg (proj), λ=0.001 | 80.56% | **77.74%** | 86.7% |
| RSD z nauczycielem ArcFace (proj), α=1 | **82.08%** | 76.27% | 88.3% |

### Destylacja — klasy niewidziane (Tabele 7–8, ResNet50)

| Wariant | k-NN k=1 | Top-1 |
|---------|----------|-------|
| Nadzorowany CNN (odniesienie) | 77.38% | 47.89% |
| RSD + SIGReg (proj), λ=0.001 | 75.20% | **55.85%** |
| RSD z nauczycielem ArcFace (proj), α=1 | **93.47%** | 92.82%* |

*— wartości dla wszystkich klas; dla klas niewidzianych ArcFace również dominuje.

## Kluczowe wnioski pracy

1. **Regularyzacja osadzeń podczas dostrajania nauczyciela** jest konieczna — bez niej
   przestrzeń reprezentacji ulega degeneracji (PCA-99% spada z 83.1% do 18.2%).

2. **SIGReg** jest najlepszą metodą niewymagającą etykiet podczas dostrajania
   nauczyciela (Top-1: 92.91% vs VICReg 89.92%).

3. **ArcFace** osiąga najwyższą skuteczność dzięki wykorzystaniu etykiet klas
   (Top-1: 97.46%), ale nie stanowi bezpośrednio równoważnego porównania
   z metodami unsupervised.

4. **Regularyzacja po stronie ucznia** (VICReg) jest bardziej stabilna niż SIGReg
   podczas destylacji — odmiennie niż przy dostrajaniu nauczyciela.

5. **RSD** osiąga korzystniejsze wyniki od destylacji hintonowskiej w większości
   scenariuszy, szczególnie dla klas niewidzianych.

6. **Nauczyciel ArcFace** stanowi najkorzystniejsze źródło wiedzy dla obu architektur
   ucznia (ResNet50 Top-1: 92.82%, MobileNetV3 Top-1: 76.27%).

7. **Miejsce zastosowania regularyzacji** ma kluczowe znaczenie: poprawa reprezentacji
   nauczyciela (SIGReg/VICReg) nie przekłada się bezpośrednio na poprawę ucznia —
   korzystniejsze jest regulowanie reprezentacji ucznia podczas destylacji.

## Ograniczenia metodologiczne

- Eksperymenty nie były wielokrotnie powtarzane dla różnych inicjalizacji —
  brak oszacowania wariancji i formalnej istotności statystycznej.
- Ziarno losowe nie było ustalone globalnie dla procesu treningu (podziały danych
  i klas mają stałe ziarno 42, ale kolejność batchy i augmentacje są losowe).
- t-SNE i mapy uwagi są narzędziami jakościowymi, nie stanowią samodzielnej
  podstawy oceny jakości reprezentacji.

## Uruchomienie

Skrypty wymagają: PyTorch, torchvision, scikit-learn, mapminer (DINOv3),
CUDA GPU. Przykładowe uruchomienie:

```bash
# Dostrajanie DINOv3 z SIGReg
python dino_finetune.py --reg_type sigreg --lambda_reg 0.1 --epochs 50

# Destylacja RSD z nauczycielem ArcFace
python distill.py --teacher_model ../modele/best/encoder/best_encoder_arcface.pt \
    --student_arch resnet50 --class_fraction 0.7 --distill_weight 1

# Ewaluacja enkodera (k-NN + sonda)
python knn_probe_eval.py -m ../modele/best/encoder/best_encoder_arcface.pt

# Ewaluacja ucznia (wszystkie klasy)
python student_eval.py --model ../modele/best/distill/best_resnet_arcface.pt \
    --arch resnet50 --n_classes 753

# Ewaluacja ucznia (klasy OOD)
python student_eval.py --model ../modele/best/distill/best_resnet_arcface.pt \
    --arch resnet50 --n_classes 753 --ood 0.7
```

## Testy weryfikacyjne

```bash
python test_repo_scripts.py          # pełny zbiór testów syntetycznych
python test_repo_scripts.py -k distill  # tylko testy destylacji
```

Testy nie wymagają mapminer ani prawdziwych danych — używają FakeEncoder
i FakeFolder imitujących interfejsy mapminer/torchvision.

## Poprawione błędy i niespójności

W trakcie przygotowywania repozytorium naprawiono następujące błędy:

1. **distill.py — podwójna normalizacja wejścia nauczyciela:** obrazy z
   `train_transform` (już po normalizacji ImageNet) były rzucane na uint8 i
   ponownie normalizowane przez `encoder.normalize()`, co kwantyzowało i
   dwukrotnie normalizowało cechę. Naprawione: cechy podawane bezpośrednio.

2. **student_eval.py — wyciek danych w trybie domyślnym:** podział train/ 80/20
   z seed=42 nakładał się z wewnętrznym podziałem distill.py, przez co zbiór
   ewaluacyjny zawierał dane treningowe ucznia. Naprawione: ewaluacja na
   folderach val/ + test/ (których uczeń nie widział).

3. **student_eval.py — hardcoded 753 klas:** tryb --ood ignorował --n_classes
   i używał sztywnej wartości 753. Naprawione: --n_classes jest wymagane w
   trybie --ood, z jasnym komunikatem błędu.

4. **knn_probe_eval.py — niespójny lr sondy liniowej:** domyślne probe_lr = 10⁻²
   różniło się od wartości 10⁻⁴ użytej w linear_probe.py (skrypt generujący
   głowy liniowe nauczyciela). Naprawione: spójne 10⁻⁴.

5. **dino_finetune.py — brak seedowania:** nie obsługiwano --seed dla
   kolejności batchy i inicjalizacji wag. Naprawione: dodano --seed (domyślnie 42).

6. **Brak guardów stratyfikacji:** train_test_split z stratify=... wywraca się
   przy klasach z <2 próbkami. Naprawione: automatyczny fallback do braku
   stratyfikacji w student_eval.py (tryby OOD, unseen, domyślny).

7. **distill.py — walidacja kształtu głowy nauczyciela:** brak kontrolowania,
   czy --teacher_head ma zgodny kształt z pełnym zbiorem klas. Naprawione:
   czytelny komunikat błędu przy niezgodności wymiarów.

## Licencja i cytowanie

Praca magisterska, Warsaw University of Technology, 2026.
Promotor: dr inż. Grzegorz Sarwas.

---

<a name="english"></a>
# English

This repository contains the key experimental scripts and results of the master's thesis
by M.Sc. Krzysztof Budzyński (supervisor: Dr. Eng. Grzegorz Sarwas, Warsaw University of
Technology, 2026).

The thesis investigates the use of embedding regularization methods in the knowledge
distillation process between a vision-transformer teacher model (DINOv3 ViT-S) and
CNN student models (ResNet50, MobileNetV3-Small). Experiments were conducted on the RP2K
dataset in the fine-grained classification task of retail shelf products (SKU).

## Repository structure

```
repo/
├── dino_finetune.py      # DINOv3 ViT-S fine-tuning (DINO + SIGReg/VICReg/ArcFace)
├── distill.py            # Knowledge distillation: teacher (ViT) → student (CNN)
├── knn_probe_eval.py     # Encoder evaluation: k-NN + linear probe
├── student_eval.py       # Student evaluation: k-NN + linear probe (backbone/proj)
├── utils/                # Helper modules (losses, regularisations, models, data)
├── test_repo_scripts.py  # Verification tests (synthetic, no GPU needed)
├── README.md             # This file (PL + EN)
└── results/              # Experiment results + bash scripts + linear_probe.py
    ├── eval_summary_best_hash.csv   # summary (mean/std/CI95 per configuration)
    ├── eval_raw_best_hash.csv       # raw per-seed results
    ├── dataset_report.txt           # RP2K dataset report
    ├── linear_probe.py              # linear probe (teacher heads for KD)
    ├── eval_rp2k.sh                 # encoder evaluation runner
    └── bash/                        # 33 bash scripts: distill_*, eval_*, run_ablation
```

## Dataset

**RP2K** (Retail Product Recognition Dataset) — fine-grained retail product
classification. Deduplicated version:

| Split | Classes | Images | Min/Max per class |
|-------|---------|--------|-------------------|
| train | 1076    | 101,915 | 46 / 109        |
| val   | 1076    | 5,423   | 2 / 6           |
| test  | 1076    | 5,423   | 2 / 6           |
| **Total** | **1076** | **112,761** | —          |

Data path (GPU machine): `/data/rp2k_no_duplicates_N_50_M_120`

## Model architectures

### Teacher: DINOv3 ViT-S
- 12 transformer blocks, representation dimension: **384**
- Projection head: 384 → 2048 → 2048 → **256**
- Fine-tuned: last **4 blocks** (first 8 frozen)
- Training: self-supervised DINO mechanism (EMA teacher–student)

### Students: ResNet50 / MobileNetV3-Small
- ResNet50: backbone feature dimension **2048**, projection 2048 → 4096 → **384**
- MobileNetV3-Small: backbone feature dimension **576**, projection 576 → 1152 → **384**
- Training: supervised (cross-entropy) + distillation (RSD / Hinton KD)

## Key experiment configurations

### Teacher fine-tuning (dino_finetune.py)

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW, lr = 5·10⁻⁵, weight_decay = 10⁻⁵ |
| Max epochs | 50 (early stopping, patience 10) |
| Batch | 256 |
| Global views | N_g = 2 (224×224) |
| Local views | N_l = 6 (96×96) |
| τ_t (DINO teacher) | 0.04 |
| τ_s (DINO student) | 0.1 |
| m_center | 0.9 |
| m_EMA | 0.996 |
| λ_reg (SIGReg/VICReg) | ∈ {10⁻⁴, 10⁻³, 10⁻², **10⁻¹**, 1} — best: 0.1 |
| ArcFace: s / m | 30 / 0.5 |
| Augmentation | rp2k (no strong color modification) |

**Embedding regularizations studied during fine-tuning:**
- **SIGReg** (SIGnature Regularization) — label-free, promotes isotropy
- **VICReg** (Variance-Invariance-Covariance) — label-free; γ=1.0, μ=25.0, ν=1.0
- **ArcFace** — supervised, angular margin m=0.5, scale s=30

### Knowledge distillation (distill.py)

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW, lr = 5·10⁻⁵, weight_decay = 10⁻⁵ |
| Scheduler | CosineAnnealingLR (η_min = 10⁻⁶) |
| Max epochs | 50 (early stopping, patience 10) |
| Batch | 256 |
| Train/val split | 80/20 (seed=42, stratified) from train/ folder |
| Class fraction | 0.7 (753 of 1076 classes; 323 OOD classes) |
| RSD: κ (kappa) | ∈ {1, 2, 4} |
| Hinton KD: T | 4 |
| Student λ_reg | ∈ {10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1} |
| λ warmup | 10 epochs (linear) |
| Augmentation | RandomResizedCrop(224, 0.5–1.0), Affine(±10°, translate 5%) |
| Normalization | ImageNet (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) |

**Distillation methods:**
- **RSD** (Redundancy Suppression Loss) — feature distillation (cross-correlation)
- **Hinton KD** — logit distillation (softmax with temperature T=4)

### Evaluation (knn_probe_eval.py, student_eval.py)

| Parameter | Value |
|-----------|-------|
| k-NN | k ∈ {1, 3, 5, 11, 21}, cosine similarity |
| Linear probe | Adam, lr = 10⁻⁴, 100 epochs, batch 256 |
| PCA-99% | components for 99% variance / dimension × 100% |
| Test split | val + test → 60/40 support/query (seed=42) |
| OOD mode | --ood 0.7 → evaluation on 323 unseen classes |
| Unseen mode | --unseen → known/unknown classes 60/40 |

## Key results

### Teacher fine-tuning (Table 2 — all classes, λ_reg = 0.1)

| Metric | Pretrained | No reg. | SIGReg | VICReg | ArcFace |
|--------|-----------|---------|--------|--------|---------|
| k-NN k=1 | 77.99% | 60.36% | **84.04%** | 71.62% | **97.10%** |
| Top-1 | 85.35% | 24.29% | 92.91% | 89.92% | **97.46%** |
| Top-5 | 96.68% | 44.62% | 98.52% | 97.89% | **99.37%** |
| PCA-99% | 83.1% | 18.2% | 86.5% | 84.9% | **90.6%** |

**Findings:** Fine-tuning without regularization leads to degradation (Top-1 drops
from 85.35% to 24.29%). SIGReg is the best label-free method; ArcFace achieves the
highest effectiveness by leveraging class labels.

### Teacher fine-tuning (Table 4 — unseen classes, 30% of classes)

| Metric | Pretrained | No reg. | SIGReg | VICReg | ArcFace |
|--------|-----------|---------|--------|--------|---------|
| k-NN k=1 | 71.29% | 51.17% | **83.46%** | 71.14% | **88.92%** |
| Top-1 | 48.52% | 6.08% | 76.76% | 66.61% | **82.53%** |
| Top-5 | 76.44% | 15.13% | 90.48% | 86.43% | **95.32%** |
| Top-20 | 88.30% | 29.17% | 96.57% | 91.11% | **97.82%** |

**Findings:** Representation degeneracy particularly limits generalization to new
classes. SIGReg and ArcFace effectively counteract this phenomenon.

### Distillation — ResNet50, all classes (Table 5, selected variants)

| Variant | k-NN k=1 | Top-1 | PCA-99% |
|---------|----------|-------|---------|
| Supervised CNN (reference) | 88.33% | 79.21% | 67.8% |
| RSD + SIGReg (backbone), λ=0.001 | 88.56% | 84.29% | 75.6% |
| RSD + VICReg (proj), λ=0.001 | 89.06% | **86.24%** | 89.6% |
| RSD with ArcFace teacher (proj), α=1 | **93.47%** | **92.82%** | **94.3%** |
| KD baseline (backbone), α=1 | 89.94% | 83.57% | 79.2% |

### Distillation — MobileNetV3-Small, all classes (Table 6, selected variants)

| Variant | k-NN k=1 | Top-1 | PCA-99% |
|---------|----------|-------|---------|
| Supervised CNN (reference) | 81.94% | 74.04% | 82.6% |
| RSD + VICReg (proj), λ=0.001 | 80.56% | **77.74%** | 86.7% |
| RSD with ArcFace teacher (proj), α=1 | **82.08%** | 76.27% | 88.3% |

### Distillation — unseen classes (Tables 7–8, ResNet50)

| Variant | k-NN k=1 | Top-1 |
|---------|----------|-------|
| Supervised CNN (reference) | 77.38% | 47.89% |
| RSD + SIGReg (proj), λ=0.001 | 75.20% | **55.85%** |
| RSD with ArcFace teacher (proj), α=1 | **93.47%** | 92.82%* |

*— values for all classes; for unseen classes ArcFace also dominates.

## Key thesis findings

1. **Embedding regularization during teacher fine-tuning** is essential — without it
   the representation space degenerates (PCA-99% drops from 83.1% to 18.2%).

2. **SIGReg** is the best label-free method during teacher fine-tuning
   (Top-1: 92.91% vs VICReg 89.92%).

3. **ArcFace** achieves the highest effectiveness by leveraging class labels
   (Top-1: 97.46%), but is not a directly equivalent comparison to unsupervised
   methods.

4. **Student-side regularization** (VICReg) is more stable than SIGReg during
   distillation — the opposite of the teacher fine-tuning case.

5. **RSD** outperforms Hinton-style distillation in most scenarios, especially
   for unseen classes.

6. **The ArcFace teacher** is the most favorable knowledge source for both student
   architectures (ResNet50 Top-1: 92.82%, MobileNetV3 Top-1: 76.27%).

7. **Where regularization is applied** is crucial: improving the teacher's
   representation (SIGReg/VICReg) does not directly translate into student gains —
   regularizing the student's representation during distillation is more beneficial.

## Methodological limitations

- Experiments were not repeated across multiple initializations — no variance
  estimates or formal statistical significance testing.
- The random seed was not fixed globally for the training process (data and class
  splits use fixed seed 42, but batch order and augmentations are random).
- t-SNE and attention maps are qualitative tools and are not a standalone basis
  for assessing representation quality.

## Running the scripts

Scripts require: PyTorch, torchvision, scikit-learn, mapminer (DINOv3),
CUDA GPU. Example usage:

```bash
# Fine-tune DINOv3 with SIGReg
python dino_finetune.py --reg_type sigreg --lambda_reg 0.1 --epochs 50

# RSD distillation with ArcFace teacher
python distill.py --teacher_model ../modele/best/encoder/best_encoder_arcface.pt \
    --student_arch resnet50 --class_fraction 0.7 --distill_weight 1

# Encoder evaluation (k-NN + probe)
python knn_probe_eval.py -m ../modele/best/encoder/best_encoder_arcface.pt

# Student evaluation (all classes)
python student_eval.py --model ../modele/best/distill/best_resnet_arcface.pt \
    --arch resnet50 --n_classes 753

# Student evaluation (OOD classes)
python student_eval.py --model ../modele/best/distill/best_resnet_arcface.pt \
    --arch resnet50 --n_classes 753 --ood 0.7
```

## Verification tests

```bash
python test_repo_scripts.py          # full synthetic test suite
python test_repo_scripts.py -k distill  # distillation tests only
```

Tests do not require mapminer or real data — they use FakeEncoder and FakeFolder
mocking the mapminer/torchvision interfaces.

## Fixed bugs and inconsistencies

During repository preparation the following bugs were fixed:

1. **distill.py — double normalization of teacher input:** images from
   `train_transform` (already ImageNet-normalized) were cast to uint8 and
   re-normalized via `encoder.normalize()`, quantizing and double-normalizing
   the teacher features. Fixed: features are fed directly.

2. **student_eval.py — data leakage in default mode:** the train/ 80/20 split
   with seed=42 overlapped distill.py's internal split, so the evaluation set
   contained the student's training data. Fixed: evaluation now runs on the
   val/ + test/ folders (which the student never saw).

3. **student_eval.py — hardcoded 753 classes:** the --ood mode ignored
   --n_classes and used a rigid value of 753. Fixed: --n_classes is required
   in --ood mode, with a clear error message.

4. **knn_probe_eval.py — inconsistent probe learning rate:** default probe_lr = 10⁻²
   differed from the 10⁻⁴ used in linear_probe.py (the script generating the
   teacher linear heads). Fixed: consistent 10⁻⁴.

5. **dino_finetune.py — missing seeding:** --seed was not supported for batch
   order and weight initialization. Fixed: --seed added (default 42).

6. **Missing stratification guards:** train_test_split with stratify=... crashes
   on classes with <2 samples. Fixed: automatic fallback to unstratified split
   in student_eval.py (OOD, unseen, default modes).

7. **distill.py — teacher head shape validation:** no check whether --teacher_head
   matches the full class set shape. Fixed: clear error message on dimension
   mismatch.

## License and citation

Master's thesis, Warsaw University of Technology, 2026.
Supervisor: Dr. Eng. Grzegorz Sarwas.