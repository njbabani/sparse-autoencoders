"""
STAT 185 Final Project: Sparse Autoencoder Experiments
Author: Nikhil J. Babani
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

SEED = 1
np.random.seed(SEED)
torch.manual_seed(SEED)

# Hyperparameters
INPUT_DIM, HIDDEN_DIM, LATENT_DIM = 13, 20, 32
LR, EPOCHS, BATCH_SIZE = 1e-3, 500, 32
LAMBDAS = [0.0, 0.0001, 0.001, 0.01, 0.1, 0.3, 0.5, 0.75, 0.9]

class SparseAutoencoder(nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d, h), nn.ReLU(), nn.Linear(h, k), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.Linear(k, h), nn.ReLU(), nn.Linear(h, d))
    
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

def train_sae(model, train_loader, val_loader, lam):
    optimizer = optim.Adam(model.parameters(), lr=LR)
    history = {'train': [], 'val': []}
    for epoch in range(EPOCHS):
        model.train()
        loss_sum = 0
        for (batch,) in train_loader:
            optimizer.zero_grad()
            x_hat, z = model(batch)
            loss = nn.functional.mse_loss(x_hat, batch)
            loss += lam * z.abs().mean()  # L1 sparsity
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        history['train'].append(loss_sum / len(train_loader))
        model.eval()
        with torch.no_grad():
            val_loss = sum(nn.functional.mse_loss(model(b)[0], b).item()
                           for (b,) in val_loader) / len(val_loader)
        history['val'].append(val_loss)
    return history

def evaluate(model, X):
    model.eval()
    with torch.no_grad():
        x_hat, z = model(torch.FloatTensor(X))
        mse = nn.functional.mse_loss(x_hat, torch.FloatTensor(X)).item()
        sparsity = (z.abs() < 1e-2).float().mean().item()
    return mse, sparsity

def generate_synthetic_data(n=3000, d=13, dict_size=40, k_active=5):
    rng = np.random.default_rng(SEED)
    D = rng.normal(size=(d, dict_size))
    D /= np.linalg.norm(D, axis=0)
    S = np.zeros((n, dict_size))
    for i in range(n):
        idx = rng.choice(dict_size, k_active, replace=False)
        S[i, idx] = rng.normal(size=k_active)
    X = S @ D.T + 0.05 * rng.normal(size=(n, d))
    return StandardScaler().fit_transform(X)

def run_experiments(X, name):
    X_tr, X_val = train_test_split(X, test_size=0.2, random_state=SEED)
    train_ld = DataLoader(TensorDataset(torch.FloatTensor(X_tr)),
                          batch_size=BATCH_SIZE, shuffle=True)
    val_ld = DataLoader(TensorDataset(torch.FloatTensor(X_val)),
                        batch_size=BATCH_SIZE)
    results = {}
    for lam in LAMBDAS:
        model = SparseAutoencoder(INPUT_DIM, HIDDEN_DIM, LATENT_DIM)
        history = train_sae(model, train_ld, val_ld, lam)
        mse, sparsity = evaluate(model, X_val)
        results[lam] = {'history': history, 'mse': mse, 'sparsity': sparsity}
        print(f"{name} lam={lam}: MSE={mse:.6f}, Sparsity={sparsity:.2%}")
    return results

if __name__ == "__main__":
    X_synth = generate_synthetic_data()
    synth_results = run_experiments(X_synth, "Synthetic")
    X_wine = StandardScaler().fit_transform(load_wine().data)
    wine_results = run_experiments(X_wine, "Wine")
