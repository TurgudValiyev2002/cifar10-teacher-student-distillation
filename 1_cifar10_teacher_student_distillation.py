from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.append(str(ROOT.parent))
from experiment_utils import SEED, load_cifar10


class MLP(nn.Module):
    def __init__(self, hidden: list[int]):
        super().__init__()
        layers = []
        prev = 128
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CifarCNN(nn.Module):
    def __init__(self, channels: tuple[int, int]):
        super().__init__()
        c1, c2 = channels
        self.net = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(c2 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)


def train_hard(model, loader, epochs=8):
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        labels, preds, losses = [], [], []
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            losses.append(loss.item() * len(xb))
            labels.extend(yb.numpy())
            preds.extend(logits.argmax(1).detach().numpy())
        history.append({"epoch": epoch, "loss": sum(losses) / len(loader.dataset), "train_accuracy": accuracy_score(labels, preds)})
    return pd.DataFrame(history)


def train_distilled(student, teacher, loader, temperature: float, alpha: float, epochs=8):
    opt = torch.optim.Adam(student.parameters(), lr=0.001)
    hard_loss = nn.CrossEntropyLoss()
    soft_loss = nn.KLDivLoss(reduction="batchmean")
    history = []
    teacher.eval()
    for epoch in range(1, epochs + 1):
        labels, preds, losses = [], [], []
        for xb, yb in loader:
            opt.zero_grad()
            with torch.no_grad():
                teacher_probs = torch.softmax(teacher(xb) / temperature, dim=1)
            logits = student(xb)
            loss = alpha * hard_loss(logits, yb) + (1 - alpha) * (temperature**2) * soft_loss(
                torch.log_softmax(logits / temperature, dim=1), teacher_probs
            )
            loss.backward()
            opt.step()
            losses.append(loss.item() * len(xb))
            labels.extend(yb.numpy())
            preds.extend(logits.argmax(1).detach().numpy())
        history.append({"epoch": epoch, "loss": sum(losses) / len(loader.dataset), "train_accuracy": accuracy_score(labels, preds)})
    return pd.DataFrame(history)


def evaluate(model, x_test, y_test):
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(x_test, dtype=torch.float32)).argmax(1).numpy()
    return accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def make_cnn_arrays(x_train_img, x_test_img):
    x_train = x_train_img.astype(np.float32) / 255.0
    x_test = x_test_img.astype(np.float32) / 255.0
    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
    x_train = ((x_train - mean) / std).transpose(0, 3, 1, 2)
    x_test = ((x_test - mean) / std).transpose(0, 3, 1, 2)
    return x_train, x_test


def run_pca_mlp(x_train_img, y_train, x_test_img, y_test):
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_img.reshape(len(x_train_img), -1).astype(np.float32) / 255.0)
    x_test = scaler.transform(x_test_img.reshape(len(x_test_img), -1).astype(np.float32) / 255.0)
    pca = PCA(n_components=128, random_state=SEED)
    x_train = pca.fit_transform(x_train)
    x_test = pca.transform(x_test)
    loader = DataLoader(TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=128, shuffle=True)

    teacher = MLP([256, 128])
    train_hard(teacher, loader, epochs=10).to_csv(RESULTS / "pca_teacher_training_history.csv", index=False)
    student = MLP([64])
    train_hard(student, loader, epochs=10).to_csv(RESULTS / "pca_student_hard_training_history.csv", index=False)
    distilled = MLP([64])
    train_distilled(distilled, teacher, loader, temperature=4.0, alpha=0.5, epochs=10).to_csv(RESULTS / "pca_student_distilled_history.csv", index=False)

    teacher_params = count_params(teacher)
    rows = []
    for name, model, temp, alpha in [
        ("pca_teacher_mlp", teacher, None, None),
        ("pca_student_hard_mlp", student, None, None),
        ("pca_student_distilled_mlp", distilled, 4.0, 0.5),
    ]:
        acc, f1 = evaluate(model, x_test, y_test)
        rows.append({
            "family": "pca_mlp",
            "model": name,
            "temperature": temp,
            "alpha": alpha,
            "accuracy": acc,
            "macro_f1": f1,
            "parameters": count_params(model),
            "compression_vs_family_teacher": teacher_params / count_params(model),
        })
    return rows


def run_cnn(x_train_img, y_train, x_test_img, y_test):
    x_train, x_test = make_cnn_arrays(x_train_img, x_test_img)
    loader = DataLoader(TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=128, shuffle=True)
    teacher = CifarCNN((32, 64))
    train_hard(teacher, loader, epochs=6).to_csv(RESULTS / "cnn_teacher_training_history.csv", index=False)
    student = CifarCNN((12, 24))
    train_hard(student, loader, epochs=6).to_csv(RESULTS / "cnn_student_hard_training_history.csv", index=False)
    distilled = CifarCNN((12, 24))
    train_distilled(distilled, teacher, loader, temperature=4.0, alpha=0.5, epochs=6).to_csv(RESULTS / "cnn_student_distilled_history.csv", index=False)

    teacher_params = count_params(teacher)
    rows = []
    for name, model, temp, alpha in [
        ("cnn_teacher", teacher, None, None),
        ("cnn_student_hard", student, None, None),
        ("cnn_student_distilled", distilled, 4.0, 0.5),
    ]:
        acc, f1 = evaluate(model, x_test, y_test)
        rows.append({
            "family": "cnn",
            "model": name,
            "temperature": temp,
            "alpha": alpha,
            "accuracy": acc,
            "macro_f1": f1,
            "parameters": count_params(model),
            "compression_vs_family_teacher": teacher_params / count_params(model),
        })
    return rows


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    x_train_img, y_train, x_test_img, y_test = load_cifar10(train_per_class=400, test_per_class=120)
    rows = run_pca_mlp(x_train_img, y_train, x_test_img, y_test)
    rows.extend(run_cnn(x_train_img, y_train, x_test_img, y_test))
    metrics = pd.DataFrame(rows).sort_values(["family", "accuracy"], ascending=[True, False])
    metrics.to_csv(RESULTS / "distillation_metrics.csv", index=False)

    plt.figure(figsize=(9, 4.8))
    ordered = metrics.sort_values("accuracy", ascending=False)
    plt.bar(ordered["model"], ordered["accuracy"], color=["#4c78a8" if f == "pca_mlp" else "#59a14f" for f in ordered["family"]])
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("CIFAR-10 distillation: PCA-MLP vs CNN")
    plt.tight_layout()
    plt.savefig(RESULTS / "distillation_accuracy_comparison.png", dpi=180)
    plt.close()

    pivot = metrics.pivot_table(index="family", columns="model", values="accuracy", aggfunc="first")
    pivot.to_csv(RESULTS / "family_accuracy_pivot.csv")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
