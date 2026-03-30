import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import json
import time
import matplotlib.pyplot as plt


class HousingModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.relu(self.layer1(x))
        return self.layer2(x)


def run_experiment(config, X_tensor, y_tensor):
    start_time = time.time()

    # Train/Test Split (fixed seed)
    torch.manual_seed(42)
    indices = torch.randperm(len(X_tensor))
    X = X_tensor[indices]
    y = y_tensor[indices]

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Model
    model = HousingModel(
        input_size=X.shape[1],
        hidden_size=config["hidden_size"]
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn = nn.MSELoss()

    # Training
    for epoch in range(config["epochs"]):
        model.train()

        preds = model(X_train)
        loss = loss_fn(preds, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Evaluation
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test).numpy().flatten()

    test_actual = y_test.numpy().flatten()

    mae = np.mean(np.abs(test_actual - test_preds))

    ss_res = np.sum((test_actual - test_preds) ** 2)
    ss_tot = np.sum((test_actual - np.mean(test_actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    end_time = time.time()

    return {
        "learning_rate": config["lr"],
        "hidden_size": config["hidden_size"],
        "epochs": config["epochs"],
        "test_mae": float(mae),
        "test_r2": float(r2),
        "time_sec": round(end_time - start_time, 2)
    }


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    # 1. Load Data
    df = pd.read_csv("data/housing.csv")

    feature_cols = [
        'area_sqm',
        'bedrooms',
        'floor',
        'age_years',
        'distance_to_center_km'
    ]

    X = df[feature_cols]
    y = df[['price_jod']]

    # 2. Standardize
    X_scaled = (X - X.mean()) / X.std()

    # 3. Convert to tensors
    X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32)

    # ── 4. Hyperparameter Grid (36 runs) ──
    learning_rates = [0.0001, 0.001, 0.01]
    hidden_sizes = [16, 32, 64, 128]
    epochs_list = [50, 100, 200]

    configs = []
    for lr in learning_rates:
        for h in hidden_sizes:
            for e in epochs_list:
                configs.append({
                    "lr": lr,
                    "hidden_size": h,
                    "epochs": e
                })

    print(f"Total experiments: {len(configs)}\n")

    # ── 5. Run Experiments ──
    results = []

    for i, config in enumerate(configs):
        print(f"Running {i+1}/{len(configs)} → {config}")
        result = run_experiment(config, X_tensor, y_tensor)
        results.append(result)

    # ── 6. Save JSON ──
    with open("experiments.json", "w") as f:
        json.dump(results, f, indent=4)

    print("\nSaved experiments.json")

    # ── 7. Leaderboard ──
    results_sorted = sorted(results, key=lambda x: x["test_mae"])

    print("\nTop 10 Models:\n")
    print("Rank | LR | Hidden | Epochs | MAE | R2 | Time")

    for i, r in enumerate(results_sorted[:10]):
        print(f"{i+1:>4} | {r['learning_rate']} | {r['hidden_size']} | "
            f"{r['epochs']} | {r['test_mae']:.2f} | "
            f"{r['test_r2']:.3f} | {r['time_sec']}")

    # ── 8. Visualization ──
    lrs = [r["learning_rate"] for r in results]
    maes = [r["test_mae"] for r in results]

    plt.figure()
    plt.scatter(lrs, maes)
    plt.xscale("log")
    plt.xlabel("Learning Rate")
    plt.ylabel("Test MAE")
    plt.title("MAE vs Learning Rate")

    plt.savefig("experiment_summary.png")
    print("Saved experiment_summary.png")


if __name__ == "__main__":
    main()