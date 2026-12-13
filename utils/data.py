import torch
from torchvision import datasets, transforms
from torchvision.transforms import v2

generic_augment_global = v2.Compose([               # augmentacje imagenet domyślne
    v2.RandomResizedCrop(224, scale=(0.4, 1.0)),
    v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
    v2.RandomGrayscale(p=0.2),
    v2.RandomApply([v2.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.5),
    v2.RandomHorizontalFlip(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

generic_augment_local = v2.Compose([
    v2.RandomResizedCrop(96, scale=(0.05, 0.4)),
    v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
    v2.RandomGrayscale(p=0.2),
    v2.RandomApply([v2.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.5),
    v2.RandomHorizontalFlip(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

rp2k_augment_global = v2.Compose([              # augmentacje rp2k bez zmian kolorów
    v2.RandomResizedCrop(224, scale=(0.5, 1.0)),
    v2.RandomHorizontalFlip(),
    v2.RandomApply([v2.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.3),
    v2.RandomApply([v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1))], p=0.5),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

rp2k_augment_local = v2.Compose([
    v2.RandomResizedCrop(96, scale=(0.2, 0.5)),
    v2.RandomHorizontalFlip(),
    v2.RandomApply([v2.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.3),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class MultiViewDataset(datasets.ImageFolder):
    def __init__(self, root, n_global, n_local, dataset="imagenet",
                 allowed_classes=None):
        super().__init__(root)
        self.n_global = n_global
        self.n_local  = n_local

        if dataset == "rp2k":
            self.aug_global = rp2k_augment_global
            self.aug_local  = rp2k_augment_local
            print("Zbiór danych rp2k, zmiana augmentacji")
        else:
            self.aug_global = generic_augment_global
            self.aug_local  = generic_augment_local

        if allowed_classes is not None:
            allowed_set = set(allowed_classes)
            kept_class_idx = {idx for cls, idx in self.class_to_idx.items()
                              if cls in allowed_set}
            self.samples = [(p, l) for p, l in self.samples
                            if l in kept_class_idx]
            self.imgs = self.samples  
            sorted_kept = sorted(kept_class_idx)
            remap = {old: new for new, old in enumerate(sorted_kept)}
            self.samples = [(p, remap[l]) for p, l in self.samples]
            self.imgs    = self.samples

            self.classes        = [c for c, i in sorted(self.class_to_idx.items(),
                                                         key=lambda x: x[1])
                                    if i in kept_class_idx]
            self.class_to_idx   = {c: remap[self.class_to_idx[c]]
                                   for c in self.classes}
            self.targets        = [l for _, l in self.samples]

            print(f"MultiViewDataset: używam {len(self.classes)} / "
                  f"{len(allowed_set)} wybranych klas "
                  f"({len(self.samples)} próbek).")
            
    
class MultiViewDatasetWithLabels(MultiViewDataset):
    def __getitem__(self, index):
        image, label = super(datasets.ImageFolder, self).__getitem__(index)
        globals_ = torch.stack([self.aug_global(image) for _ in range(self.n_global)])
        locals_  = torch.stack([self.aug_local(image)  for _ in range(self.n_local)])
        return {"global": globals_, "local": locals_, "label": label}
    
class RemappedSubset(torch.utils.data.Dataset):
    def __init__(self, original_dataset, selected_orig_class_indices, class_to_new_idx):
        self.dataset = original_dataset
        self.indices = []
        self.targets = []
        selected_set = set(selected_orig_class_indices)
        for i, target in enumerate(original_dataset.targets):
            if target in selected_set:
                self.indices.append(i)
                self.targets.append(class_to_new_idx[target])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, _ = self.dataset[self.indices[idx]]
        label = self.targets[idx]
        return img, label