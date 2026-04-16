from tqdm import tqdm
import torch
import numpy as np
import re
import os
import pandas as pd

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def predict(model, loader, device):
    model = model.to(device)
    model.eval()
    gts = []
    preds = []
    outs = []
    paths = []
    with torch.no_grad():
        with tqdm(loader, unit="batch", leave=True) as tepoch:
            for inputs, targets, img_paths in tepoch:
                inputs = inputs.float().to(device)
                targets = targets.long().to(device)
                outputs = model(inputs)
                outs.extend(outputs.cpu())
                predictions = torch.argmax(outputs, dim=1)
                preds.extend(predictions.cpu().numpy())
                gts.extend(targets.cpu().numpy())
                paths.extend(img_paths)
    df = pd.DataFrame(zip(paths, gts, preds, outs), columns=['fname','gt', 'pred', 'outputs'])
    pattern = re.compile(r'[_]\d{1,4}[-]\d{1,4}')
    df["file_name"]= df["fname"].str.replace(pattern, '', regex=True)
    a = df.groupby(by="file_name")["pred"].mean().round(0).astype(int)
    b = df.groupby(by="file_name")["gt"].mean()
    res = pd.merge(left=a, right=b, on="file_name", how="left")
    res["delta"] = res["gt"] - res["pred"]
    res["delta"] = res["delta"].abs()
    return df, res, gts, outs, paths

def accuracy_at_k(y_true, y_pred, k=1):
    """Accuracy with tolerance: |true - pred| <= k"""
    return np.mean(np.abs(y_true - y_pred) <= k)