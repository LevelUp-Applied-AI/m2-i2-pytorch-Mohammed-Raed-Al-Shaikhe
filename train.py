import pandas as pd
import numpy as np
import torch
import torch.nn as nn


# ─── Model Definition ─────────────────────────────────────────────────────────

class HousingModel(nn.Module):
    """Neural network for predicting housing prices from property features."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    # ── 1. Load Data ──────────────────────────────────────────────────────────
    df = pd.read_csv('data/housing.csv')
    print("Data shape:", df.shape)

    # ── 2. Features & Target ──────────────────────────────────────────────────
    feature_cols = [
        'area_sqm',
        'bedrooms',
        'floor',
        'age_years',
        'distance_to_center_km'
    ]

    X = df[feature_cols]
    y = df[['price_jod']]

    # ── 3. Standardization ────────────────────────────────────────────────────
    X_mean = X.mean()
    X_std = X.std()

    X_scaled = (X - X_mean) / X_std

    # ── 4. Convert to Tensors ─────────────────────────────────────────────────
    X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32)

    print("X shape:", X_tensor.shape)
    print("y shape:", y_tensor.shape)

    # ── 5. Train/Test Split ───────────────────────────────────────────────────
    torch.manual_seed(42)

    indices = torch.randperm(len(X_tensor))
    X_shuffled = X_tensor[indices]
    y_shuffled = y_tensor[indices]

    split = int(0.8 * len(X_tensor))

    X_train = X_shuffled[:split]
    y_train = y_shuffled[:split]

    X_test = X_shuffled[split:]
    y_test = y_shuffled[split:]

    # ── 6. Model, Loss, Optimizer ─────────────────────────────────────────────
    model = HousingModel(
        input_size=X_tensor.shape[1],
        hidden_size=32  # fixed for now
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # ── 7. Training Loop ──────────────────────────────────────────────────────
    num_epochs = 100

    for epoch in range(num_epochs):
        model.train()

        predictions = model(X_train)
        loss = criterion(predictions, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}: Loss = {loss.item():.4f}")

    # ── 8. Evaluation ─────────────────────────────────────────────────────────
    model.eval()

    with torch.no_grad():
        test_preds = model(X_test).numpy().flatten()
        test_actual = y_test.numpy().flatten()

    # MAE
    mae = np.mean(np.abs(test_actual - test_preds))

    # R²
    ss_res = np.sum((test_actual - test_preds) ** 2)
    ss_tot = np.sum((test_actual - np.mean(test_actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    print("\n--- Evaluation ---")
    print(f"Test MAE: {mae:.2f}")
    print(f"Test R²: {r2:.3f}")

    # ── 9. Save Predictions ───────────────────────────────────────────────────
    results_df = pd.DataFrame({
        'actual': test_actual,
        'predicted': test_preds
    })

    results_df.to_csv('predictions.csv', index=False)
    print("Saved predictions.csv")


if __name__ == "__main__":
    main()