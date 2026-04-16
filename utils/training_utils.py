import numpy as np
import torch
import os
import random
import timm
import argparse
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import f1_score
import albumentations as a
from albumentations.pytorch.transforms import ToTensorV2
from torch.utils.data import Dataset, DataLoader, sampler
from skimage import io as skio
from pathlib import Path
import pandas as pd
import torch.nn.functional as F

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class HDProSunDataset(Dataset):
    """
    here we use 2x re-scaled images and some random cropping for a square crop.
    """
    def __init__(self, data_path: Path, split_folder: str, mode: str, transforms):
        self.data_path = Path(data_path)
        self.transforms = transforms
        split_path = self.data_path / split_folder
        if mode == "train":
            data = pd.read_csv(split_path / f"patches_train_multiplier.csv")
        elif mode == "valid":
            data = pd.read_csv(split_path / f"patches_valid_multiplier.csv")
        elif mode == "test":
            data = pd.read_csv(split_path / f"patches_test.csv")
        else:
            raise ValueError(f"No such mode: {mode}. Please use: 'train', 'valid', 'test'")
        self.img_list = list(data["file_name"])
        self.labels = list(data["score"]-1)  # -1, as we need to bring the labels in the range starting from 0

        return

    def _load_image(self, image_file: str):
        img = skio.imread(str(self.data_path / "patches" / image_file))
        return img

    def get_class_distribution(self):
        count_dict = {k: 0 for k in range(0,9)}
        for label in self.labels:
            count_dict[label] += 1
        return count_dict

    def calculate_label_weights(self):
        count_dict = self.get_class_distribution()
        # label_weights as reciprocal of the count
        label_weights = [1 / count_dict[label] for label in self.labels]
        # label weights need to be of the same size as self.labels
        assert len(self.labels) == len(
            label_weights), f"length of label_weights not the same to weights"
        return label_weights

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, item):
        img_path = self.img_list[item]
        label_id = self.labels[item]
        img = self._load_image(img_path)
        if self.transforms:
            img = self.transforms(image=img)["image"]
        return img, label_id, img_path[:-4]

def get_HDdataloaders(data_path, split_folder, batch_size, n_workers):
    means = (0.6236, 0.6237, 0.6235)
    stds = (0.2296, 0.2296, 0.2296)
    train_transform = a.Compose([
        a.SquareSymmetry(),
        a.RandomBrightnessContrast(),
        a.RandomGamma(),
        a.ToGray(p=1),
        a.CLAHE(p=1),
        a.Normalize(mean=means, std=stds, max_pixel_value=255.0),
        ToTensorV2()
    ])

    valid_transform = a.Compose([
        a.ToGray(p=1),
        a.CLAHE(p=1),
        a.Normalize(mean=means, std=stds, max_pixel_value=255.0),
        ToTensorV2()
    ])

    train_ds = HDProSunDataset(data_path=data_path, split_folder=split_folder, mode = "train", transforms=train_transform)
    val_ds = HDProSunDataset(data_path=data_path, split_folder=split_folder, mode = "valid", transforms=valid_transform)
    sample_weights = train_ds.calculate_label_weights()
    weighted_random_sampler = sampler.WeightedRandomSampler(
        weights=sample_weights, num_samples=len(train_ds), replacement=True)
    t_loader = DataLoader(train_ds, sampler=weighted_random_sampler, batch_size=batch_size, num_workers=n_workers)
    v_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=n_workers)
    return t_loader, v_loader

def get_HDtestloader(data_path, split_folder, batch_size,generator, n_workers):
    means = (0.6236, 0.6237, 0.6235)
    stds = (0.2296, 0.2296, 0.2296)

    valid_transform = a.Compose([
        a.ToGray(p=1),
        a.CLAHE(p=1,clip_limit=(3, 3)),
        a.Normalize(mean=means, std=stds, max_pixel_value=255.0),
        ToTensorV2()
    ])

    val_ds = HDProSunDataset(data_path=data_path, split_folder=split_folder, mode = "test", transforms=valid_transform)
    v_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=n_workers, generator=generator, worker_init_fn=seed_worker)
    return v_loader


def save_model(model, encoder, epoch, lr, lr_factor, freeze_n_layers, save_path, fname):
    save_dict = {"model_state_dict": model.cpu().state_dict(),
                 "encoder": encoder,
                 "epoch": epoch,
                 "lr": lr,
                 "lr_scheduler_factor": lr_factor,
                 "freeze_n_layers": freeze_n_layers,}
    torch.save(save_dict, save_path/f"{fname}.pth")
    return

class EarlyStopping:
    """Stops the training if the validation score doesn't improve for a given patience.
    Works with scores that need to be maximized"""
    def __init__(self, patience=10, delta=1e-4):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.do_stop = False

    def __call__(self, val_score):
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score - self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.do_stop = True
        else:
            self.best_score = val_score
            self.counter = 0


def validate_batch(loader, model, device):
    model = model.to(device)
    model.eval()
    gts = []
    preds = []
    with torch.no_grad():
        with tqdm(loader, unit="batch", leave=True) as tepoch:
            with torch.autocast("cuda", dtype=torch.float16):
                for inputs, targets, _ in tepoch:
                    inputs = inputs.float().to(device)
                    targets = targets.long().to(device)
                    outputs = model(inputs)
                    predictions = torch.argmax(outputs, dim=1)
                    preds.extend(predictions.cpu().numpy())
                    gts.extend(targets.cpu().numpy())
    f1_s = f1_score(np.array(gts), np.array(preds), average="weighted")
    return f1_s, gts, preds

def train_epoch(train_loader, model, optimizer, criterion, scaler, epoch):
    running_loss = 0.0
    train_l = tqdm(train_loader, total=len(train_loader))
    for imgs, lbls, _ in train_l:
        imgs = imgs.to("cuda")
        lbls = lbls.to("cuda")
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        running_loss += loss.item()
        train_l.set_postfix_str(f'[{epoch + 1}] loss: {running_loss:.3f}')
    return

def create_train_parser():
    my_parser = argparse.ArgumentParser(
        description='Trains deep learning model for ProSun')
    my_parser.add_argument('--data_path',
                           type=str,
                           help='Path to data folder', default="./data")

    my_parser.add_argument('--n_workers',
                           type=int,
                           help='Number of workers', default=6)

    my_parser.add_argument('--run_number',
                           type=int,
                           help='Number of the current run', default=0)

    my_parser.add_argument('--encoder',
                           type=str,
                           help='String of an encoder to use')

    my_parser.add_argument('--es_patience',
                           type=int,
                           help='Patience for Early Stopping', default=10)

    my_parser.add_argument('--batch_size',
                           type=int,
                           help='Number patches per batch', default=2)

    my_parser.add_argument('--lr_scheduler_patience',
                           type=int,
                           help='Patience for lr scheduler', default=5)

    my_parser.add_argument('--lr_scheduler_factor',
                           type=float,
                           help='Factor to reduce the lr scheduler', default=0.8)

    my_parser.add_argument('--lr',
                           type=float,
                           help='Learning rate', default=4e-3)

    my_parser.add_argument('--max_epochs',
                           type=int,
                           help='Maximal number of epochs to train for', default=1000)

    my_parser.add_argument('--validate_every_n_epochs',
                           type=int,
                           help='Will validate every n epoch', default=1)

    my_parser.add_argument('--freeze_n_layers',
                           type=int,
                           help='Freezes up to n layer (including)', default=6)

    my_parser.add_argument('--unfreeze_epoch',
                           type=int,
                           help='Epochs when to unfreeze layers', default=3)

    my_parser.add_argument('--criterion',
                           type=str,
                           help='Criterion to use. Implemented: CE and FocalLoss', default="CE")
    args = my_parser.parse_args()
    return args

class FocalLoss(nn.Module):
    def __init__(self, gamma=2, alpha=None, reduction='mean', num_classes=None):
        """
        Unified Focal Loss class for binary, multi-class, and multi-label classification tasks.
        :param gamma: Focusing parameter, controls the strength of the modulating factor (1 - p_t)^gamma
        :param alpha: Balancing factor, can be a scalar or a tensor for class-wise weights. If None, no class balancing is used.
        :param reduction: Specifies the reduction method: 'none' | 'mean' | 'sum'
        :param task_type: Specifies the type of task: 'binary', 'multi-class', or 'multi-label'
        :param num_classes: Number of classes (only required for multi-class classification)
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.num_classes = num_classes

        # Handle alpha for class balancing in multi-class tasks
        if alpha is not None and isinstance(alpha, (list, torch.Tensor)):
            assert num_classes is not None, "num_classes must be specified for multi-class classification"
            if isinstance(alpha, list):
                self.alpha = torch.Tensor(alpha)
            else:
                self.alpha = alpha

    def forward(self, inputs, targets):
        """
        Forward pass to compute the Focal Loss based on the specified task type.
        """

        return self.multi_class_focal_loss(inputs, targets)

    def multi_class_focal_loss(self, inputs, targets):
        """ Focal loss for multi-class classification. """
        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)

        # Convert logits to probabilities with softmax
        probs = F.softmax(inputs, dim=1)

        # One-hot encode the targets
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()

        # Compute cross-entropy for each class
        ce_loss = -targets_one_hot * torch.log(probs)

        # Compute focal weight
        p_t = torch.sum(probs * targets_one_hot, dim=1)  # p_t for each sample
        focal_weight = (1 - p_t) ** self.gamma

        # Apply alpha if provided (per-class weighting)
        if self.alpha is not None:
            alpha_t = alpha.gather(0, targets)
            ce_loss = alpha_t.unsqueeze(1) * ce_loss

        # Apply focal loss weight
        loss = focal_weight.unsqueeze(1) * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

def seed_all(seed):
    """
    sets the initial seed for numpy and pytorch to get reproducible results.
    One still need to restart the kernel to get reproducible results, as discussed in:
    https://stackoverflow.com/questions/32172054/how-can-i-retrieve-the-current-seed-of-numpys-random-number-generator
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Seeding everything to seed {seed}")
    return

def freeze_layers(model, layers_to_freeze, freeze_first_conv):
    block_names = [f"blocks.{layer_idx}" for layer_idx in range(layers_to_freeze+1)]
    for name, param in model.named_parameters():
        for block_name in block_names:
            if block_name in name:
                param.requires_grad = False

    if freeze_first_conv:
        model.conv_stem.weight.requires_grad = False
        model.bn1.weight.requires_grad = False
        model.bn1.bias.requires_grad = False
    return

def get_model(encoder_name, pretrained):
    model = timm.create_model(encoder_name, pretrained=pretrained, num_classes=9)
    return model

def load_model(model_path):
    loaded_model = torch.load(model_path, map_location=torch.device("cpu"))
    encoder = loaded_model["encoder"]
    model = get_model(encoder, pretrained=False)
    model.load_state_dict(loaded_model["model_state_dict"])
    return model