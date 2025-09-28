import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
import os, joblib, argparse

# --------------------------
# Arguments
# --------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True)
parser.add_argument("--out", default="artifacts")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--bs", type=int, default=32)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--val_split", type=float, default=0.2)
args = parser.parse_args()

# --------------------------
# Device
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# --------------------------
# Load dataset
# --------------------------
df = pd.read_csv(args.csv)

features = [
    "plot_area_ha","num_planted","num_survived","survival_rate",
    "sapling_age_years","tree_density_per_ha","avg_tree_height_m"
]
X = df[features].values.astype(np.float32)
y = df["carbon_absorption_tCO2e_per_year"].values.astype(np.float32).reshape(-1,1)

# Standardize features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)

# --------------------------
# Dataset class
# --------------------------
class CarbonDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

dataset = CarbonDataset(X, y)

# Train / validation split
val_size = int(len(dataset) * args.val_split)
train_size = len(dataset) - val_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=args.bs)

# --------------------------
# Model
# --------------------------
class CarbonModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32,1)
        )
    def forward(self, x): return self.net(x)

model = CarbonModel(X.shape[1]).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
criterion = nn.MSELoss()

# --------------------------
# Training loop with validation
# --------------------------
best_val_loss = float('inf')
patience = 5
trigger_times = 0

for epoch in range(args.epochs):
    # Training
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * xb.size(0)
    train_loss /= len(train_loader.dataset)

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            val_loss += loss.item() * xb.size(0)
    val_loss /= len(val_loader.dataset)

    print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        trigger_times = 0
        # Save best model
        os.makedirs(args.out, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(args.out, "carbon_model.pth"))
        joblib.dump(scaler, os.path.join(args.out, "scaler.pkl"))
        joblib.dump(features, os.path.join(args.out, "feature_cols.pkl"))
    else:
        trigger_times += 1
        if trigger_times >= patience:
            print("Early stopping triggered!")
            break

print("Training complete. Best model saved in", args.out)
