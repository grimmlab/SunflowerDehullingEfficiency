from utils.training_utils import load_model, seed_all, get_HDtestloader
from utils.inference_utils import predict, accuracy_at_k
from pathlib import Path
import torch
import os
import numpy as np
from statistics import mode
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import f1_score

class MyArgs:
    def __init__(self):
        self.data_path = './data'
        self.model_path = "./models/model.pth"
        self.n_workers = 0
        self.batch_size = 20

if __name__ == "__main__":
    args = MyArgs()
    model_path = Path(args.model_path)
    data_path = Path(args.data_path)
    device = "cuda"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    seed_all(seed=52)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    g = torch.Generator()
    g.manual_seed(52)
    test_loader = get_HDtestloader(data_path=args.data_path, split_folder="splits", batch_size=args.batch_size, generator=g, n_workers=args.n_workers)
    model = load_model(model_path)
    df, res, gts, outputs, img_paths = predict(model, test_loader, device)

    df["majority_vote"] = df[["file_name","pred"]].groupby('file_name').transform(mode)
    maj_vote_df = df.groupby("file_name").first()
    maj_vote_df.to_csv("test_results_majority_vote.csv", index=True)
    maj_vote = np.array(maj_vote_df["majority_vote"])
    gt = np.array(maj_vote_df["gt"])

    print(f"Accuracy with tolerance = 1: {accuracy_at_k(gt, maj_vote, k=1)}")
    print(f"F1-Score: {f1_score(gt, maj_vote, average='macro')}")
    print(f"MAE: {mean_absolute_error(gt, maj_vote)}")
    print(f"Cohen's Quadratic Kappa: {cohen_kappa_score(gt, maj_vote, weights='quadratic')}")
