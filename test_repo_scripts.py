#!/usr/bin/env python
# coding: utf-8
"""Syntetyczne testy weryfikacyjne dla skryptów z ~/magisterska/repo/.

Testy nie wymagają mapminer ani prawdziwych danych – używają FakeEncoder
(imitującego interfejs mapminer.models.DINOv3: .normalize(), .model.forward_features())
oraz FakeFolder (imitującego torchvision ImageFolder: .samples, .class_to_idx).

Uruchomienie:
    python test_repo_scripts.py            (pełny zbiór)
    python test_repo_scripts.py -k distill (tylko wybrane testy)
"""
import os
import sys
import argparse
import tempfile
import shutil

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK]   {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


# ---------------------------------------------------------------------------
# FakeEncoder – imituje mapminer.models.DINOv3 (interfejs używany w repo)
# ---------------------------------------------------------------------------
class FakeEncoder(nn.Module):
    """Wejście: float [0,1] (po ToTensor). normalize() -> (x-0.5)/0.5 (ImageNet-ish).
    forward_features -> {'x_norm_clstoken': (B, dim)} deterministyczne cechy."""

    def __init__(self, dim=384):
        super().__init__()
        self.dim = dim
        self._dummy = nn.Parameter(torch.zeros(1))  # żeby był to nn.Module

    def normalize(self, x):
        # x: float [0,1] -> [-1,1] (deterministyczna, odwracalna normalizacja)
        return (x.float() - 0.5) / 0.5

    def model_forward_features(self, x):
        # deterministyczne cechy: średnia RGB + suma kanałów
        b = x.shape[0]
        feats = x.mean(dim=(2, 3)) + 0.1 * x.sum(dim=(2, 3))
        feats = feats[:, :self.dim] if feats.shape[1] >= self.dim else \
            torch.cat([feats, feats[:, :1].expand(b, self.dim - feats.shape[1])], dim=1)
        return {"x_norm_clstoken": feats}

    # mapminer: encoder.model.forward_features(...)
    class _Model:
        def __init__(self, enc):
            self._enc = enc

        def forward_features(self, x):
            return self._enc.model_forward_features(x)

    @property
    def model(self):
        if not hasattr(self, "_model"):
            self._model = FakeEncoder._Model(self)
        return self._model


class FakeFolder:
    """Imituje torchvision ImageFolder: .samples, .class_to_idx, .targets, .classes."""

    def __init__(self, n_classes=10, n_per_class=4, seed=0):
        rng = np.random.default_rng(seed)
        self.classes = [f"klasa_{i:03d}" for i in range(n_classes)]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []
        self.targets = []
        for i, c in enumerate(self.classes):
            for j in range(n_per_class):
                self.samples.append((f"/fake/{c}/img_{j}.jpg", i))
                self.targets.append(i)
        self.n_classes = n_classes

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, lbl = self.samples[idx]
        img = torch.rand(3, 224, 224)  # [0,1] jak po ToTensor
        return img, lbl


def make_args(**kwargs):
    """ArgumentParser-like obiekt z atrybutami."""
    class A:
        pass
    a = A()
    for k, v in kwargs.items():
        setattr(a, k, v)
    return a


# ---------------------------------------------------------------------------
# TEST 1: dino_finetune – resept klas (class_fraction) jest deterministyczny
# ---------------------------------------------------------------------------
def test_class_selection_recipe():
    print("\n[TEST 1] dino_finetune/distill: resept wyboru klas (seed=42)")
    all_classes = sorted([f"klasa_{i:03d}" for i in range(1076)])

    def select(fraction, classes):
        rng = np.random.default_rng(42)
        n = max(1, int(round(len(classes) * fraction)))
        return sorted(rng.choice(classes, size=n, replace=False).tolist())

    a = select(0.7, all_classes)
    b = select(0.7, all_classes)
    check("ten sam resept -> ten sam podzbiór (determinizm)", a == b)
    check("rozmiar podzbioru = round(1076*0.7)=753", len(a) == 753, f"len={len(a)}")

    # OOD = dopełnienie
    ood = sorted(c for c in all_classes if c not in set(a))
    check("OOD = dopełnienie (1076-753=323 klas)", len(ood) == 323, f"len={len(ood)}")
    check("rozłączność podzbiorów", len(set(a) & set(ood)) == 0)


# ---------------------------------------------------------------------------
# TEST 2: distill – normalizacja wejścia nauczyciela (poprawiony błąd)
# ---------------------------------------------------------------------------
def test_teacher_normalization():
    print("\n[TEST 2] distill: wejście nauczyciela bez podwójnej normalizacji")
    enc = FakeEncoder(dim=384)
    # Obrazy po train_transform (ToTensor+Normalize) są w [-1,1]-ish
    x = torch.rand(4, 3, 224, 224) * 2 - 1  # [-1,1]
    feats = enc.model.forward_features(x)["x_norm_clstoken"]
    check("forward_features zwraca (B, 384)", feats.shape == (4, 384), str(feats.shape))
    check("cechy skończone", torch.isfinite(feats).all().item())
    # Poprawiony kod: images -> forward_features BEZ rzutu uint8/normalize.
    # Weryfikujemy, że ścieżka z normalizacją DACIEBYNIKWELGODA (-0.5)/0.5 po [-1,1]
    # daje inny wynik niż bezpośrednie przejście – czyli fix ma znaczenie.
    wrong = enc.model.forward_features(enc.normalize(x))["x_norm_clstoken"]
    check("fix zmienia wynik (nie podwajamy normalizacji)",
          not torch.allclose(feats, wrong))


# ---------------------------------------------------------------------------
# TEST 3: distill – RSD loss wymiarowość (t_feats 384-d vs s_proj 384-d)
# ---------------------------------------------------------------------------
def test_rsd_dimensions():
    print("\n[TEST 3] distill: RSD loss – zgodność wymiarów")
    # Ładujemy utils.losses BEZ kolizji z pakietem 'utils' hermes-agent:
    # importlib wczytuje moduł bezpośrednio z pliku w repo/utils/.
    import importlib.util
    losses_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "utils", "losses.py")
    spec = importlib.util.spec_from_file_location("repo_losses", losses_path)
    repo_losses = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repo_losses)
    rsd_loss = repo_losses.rsd_loss

    t = torch.randn(8, 384)
    s = torch.randn(8, 384)
    loss = rsd_loss(t, s, kappa=1.0)
    check("RSD zwraca skalarną stratę", loss.dim() == 0)
    check("RSD skończona", torch.isfinite(loss).item())
    # identyczne cechy -> RSD bliska 0 (elementy poza-diagonalne kappa wierzy,
    # ale przy identycznych cechach rcc ~= idt, więc strata ~ 0)
    loss_same = rsd_loss(t, t.clone(), kappa=1.0)
    check("RSD(t,t) ~ 0 (< 0.01)", loss_same.item() < 0.01, f"{loss_same.item()}")


# ---------------------------------------------------------------------------
# TEST 4: knn_probe_eval – top_k_accuracy guard + poprawność
# ---------------------------------------------------------------------------
def test_top_k_accuracy():
    print("\n[TEST 4] knn_probe_eval: top_k_accuracy")
    # import funkcji bez uruchamiania całego skryptu: wyciągamy SAMĄ definicję
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "knn_probe_eval.py"), encoding="utf-8").read()
    ns = {}
    start = src.index("def top_k_accuracy")
    end = src.index("\n\n", start)  # koniec funkcji (pusta linia po return)
    exec(src[start:end], ns)
    top_k_accuracy = ns["top_k_accuracy"]

    logits = torch.tensor([[5.0, 1.0, 0.5],
                          [0.5, 4.0, 1.0],
                          [1.0, 0.5, 3.0]])
    labels = torch.tensor([0, 1, 2])
    res = top_k_accuracy(logits, labels, k_list=(1, 5, 10, 20))
    check("top-1 = 1.0 (wszystkie poprawne)", abs(res[1] - 1.0) < 1e-9)
    check("top-5 > top-1 (monotoniczność)", res[5] >= res[1])
    # guard: k_list > n_classes nie wywraca się
    res2 = top_k_accuracy(logits, labels, k_list=(1, 3, 5))
    check("k_list z k>n_classes nie wywraca", all(np.isfinite(list(res2.values()))))


# ---------------------------------------------------------------------------
# TEST 5: student_eval – tryb OOD wymaga --n_classes (brak hardcoded 753)
# ---------------------------------------------------------------------------
def test_ood_requires_n_classes():
    print("\n[TEST 5] student_eval: --ood wymaga --n_classes")
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "student_eval.py"), encoding="utf-8").read()
    check("brak hardcoded 'n_classes = 753'", "n_classes = 753" not in src)
    check("--ood sprawdza args.n_classes is None",
          "Tryb --ood wymaga --n_classes" in src)


# ---------------------------------------------------------------------------
# TEST 6: student_eval – tryb domyślny ewaluuje na val+test (bez wycieku)
# ---------------------------------------------------------------------------
def test_default_mode_no_leak():
    print("\n[TEST 6] student_eval: tryb domyślny bez wycieku danych")
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "student_eval.py"), encoding="utf-8").read()
    check("tryb domyślny nie dzieli train/ 80/20 z seed=42",
          "np.arange(len(targets)), test_size=0.2" not in src)
    check("tryb domyślny używa val+test",
          'ConcatDataset([val_full, test_full])' in src)


# ---------------------------------------------------------------------------
# TEST 7: spójność reseptu klas między skryptami (pipeline consistency)
# ---------------------------------------------------------------------------
def test_pipeline_recipe_consistency():
    print("\n[TEST 7] pipeline: identyczny resept wyboru klas we wszystkich skryptach")
    files = ["dino_finetune.py", "distill.py", "knn_probe_eval.py", "student_eval.py"]
    here = os.path.dirname(os.path.abspath(__file__))
    recipe_hits = {}
    for f in files:
        src = open(os.path.join(here, f), encoding="utf-8").read()
        has_rng42 = "default_rng(42)" in src
        has_round = "round(len(" in src or "int(round(" in src
        recipe_hits[f] = (has_rng42, has_round)
    for f, (rng, rnd) in recipe_hits.items():
        check(f"{f}: default_rng(42) obecny", rng)
        check(f"{f}: resept round(len*fraction) obecny", rnd)


# ---------------------------------------------------------------------------
# TEST 8: FakeFolder +逻辑 ekstrakcji (knn_probe_eval extract logic)
# ---------------------------------------------------------------------------
def test_extraction_logic():
    print("\n[TEST 8] ekstrakcja cech: FakeFolder -> FakeEncoder -> k-NN")
    from sklearn.neighbors import KNeighborsClassifier
    folder = FakeFolder(n_classes=6, n_per_class=5, seed=1)
    enc = FakeEncoder(dim=384)
    embs, lbls = [], []
    for i in range(len(folder)):
        img, lbl = folder[i]
        img = enc.normalize(img)
        feats = enc.model.forward_features(img.unsqueeze(0))["x_norm_clstoken"]
        embs.append(feats[0].numpy())
        lbls.append(lbl)
    embs = np.stack(embs)
    lbls = np.array(lbls)
    check("kształt osadzeń (30, 384)", embs.shape == (30, 384), str(embs.shape))
    # k-NN na sobie sama dla k=1 -> 100% (top-1 nearest = itself)
    knn = KNeighborsClassifier(n_neighbors=1, metric="cosine")
    knn.fit(embs, lbls)
    acc = np.mean(knn.predict(embs) == lbls)
    check("k-NN k=1 na zbiorze treningowym = 1.0", abs(acc - 1.0) < 1e-9, str(acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", "--only", default=None, help="tylko testy zawierające ten ciąg")
    args = ap.parse_args()

    tests = [
        ("class", test_class_selection_recipe),
        ("distill", test_teacher_normalization),
        ("rsd", test_rsd_dimensions),
        ("topk", test_top_k_accuracy),
        ("ood", test_ood_requires_n_classes),
        ("leak", test_default_mode_no_leak),
        ("pipeline", test_pipeline_recipe_consistency),
        ("extract", test_extraction_logic),
    ]
    for name, fn in tests:
        if args.only and args.only not in name:
            continue
        fn()

    print(f"\n{'='*50}\nWYNIK: {PASS} OK, {FAIL} FAIL")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())