"""
STAT 185 Final Project: Sparse Autoencoder Experiments
Author: Nikhil J. Babani
Reproduces results for synthetic and UCI Wine datasets.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Reproducibility
SEED = 1
np.random.seed(SEED)
torch.manual_seed(SEED)

# Hyperparameters
INPUT_DIM = 13
HIDDEN_DIM = 20
LATENT_DIM = 32
LR = 1e-3
EPOCHS = 500
BATCH_SIZE = 32
LAMBDAS = [0.0, 0.0001, 0.001, 0.01, 0.1, 0.3, 0.5, 0.75, 0.9]
SPARSITY_THRESH = 1e-2


class SparseAutoencoder(nn.Module):
    """Shallow overcomplete autoencoder with L1 sparsity penalty."""
    
    def __init__(self, d, h, k):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d, h), nn.ReLU(), nn.Linear(h, k), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(k, h), nn.ReLU(), nn.Linear(h, d)
        )
    
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def train_sae(model, train_loader, val_loader, lam, epochs=500, lr=1e-3):
    """Train SAE with given lambda, return training history."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = {'train': [], 'val': []}
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for (batch,) in train_loader:
            optimizer.zero_grad()
            x_hat, z = model(batch)
            loss = nn.functional.mse_loss(x_hat, batch) + lam * z.abs().mean()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        history['train'].append(train_loss / len(train_loader))
        
        model.eval()
        with torch.no_grad():
            val_loss = sum(
                nn.functional.mse_loss(model(b)[0], b).item() 
                for (b,) in val_loader
            ) / len(val_loader)
        history['val'].append(val_loss)
    
    return history


def evaluate(model, X):
    """Compute validation MSE and sparsity level."""
    model.eval()
    with torch.no_grad():
        x_hat, z = model(torch.FloatTensor(X))
        mse = nn.functional.mse_loss(x_hat, torch.FloatTensor(X)).item()
        sparsity = (z.abs() < SPARSITY_THRESH).float().mean().item()
    return mse, sparsity, z.numpy()


def generate_synthetic_data(n=3000, d=13, dict_size=40, k_active=5):
    """Generate sparse dictionary data: x = Ds + noise."""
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
    """Run SAE experiments across all lambda values."""
    X_train, X_val = train_test_split(X, test_size=0.2, random_state=SEED)
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train)), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val)), batch_size=BATCH_SIZE
    )
    
    results = {}
    for lam in LAMBDAS:
        print(f"  Training {name} with λ={lam}...")
        model = SparseAutoencoder(INPUT_DIM, HIDDEN_DIM, LATENT_DIM)
        history = train_sae(model, train_loader, val_loader, lam, EPOCHS, LR)
        mse, sparsity, Z = evaluate(model, X_val)
        results[lam] = {'history': history, 'mse': mse, 'sparsity': sparsity, 'Z': Z}
        print(f"    Val MSE: {mse:.6f}, Sparsity: {sparsity*100:.2f}%")
    
    return results


def plot_results(synth_results, wine_results):
    """Generate summary plots for both datasets."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    
    for row, (results, title) in enumerate([
        (synth_results, 'Synthetic'), (wine_results, 'UCI Wine')
    ]):
        mses = [results[l]['mse'] for l in LAMBDAS]
        spars = [results[l]['sparsity'] * 100 for l in LAMBDAS]
        
        # Loss curves
        ax = axes[row, 0]
        for lam in LAMBDAS:
            ax.plot(results[lam]['history']['val'], label=f'λ={lam}', alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation MSE')
        ax.set_title(f'{title}: Training Curves')
        ax.set_yscale('log')
        ax.legend(fontsize=7)
        
        # MSE vs lambda
        ax = axes[row, 1]
        ax.bar(range(len(LAMBDAS)), mses, color='steelblue', alpha=0.8)
        ax.set_xticks(range(len(LAMBDAS)))
        ax.set_xticklabels([str(l) for l in LAMBDAS], rotation=45)
        ax.set_xlabel('λ')
        ax.set_ylabel('Validation MSE')
        ax.set_title(f'{title}: MSE vs λ')
        
        # Sparsity vs lambda
        ax = axes[row, 2]
        ax.bar(range(len(LAMBDAS)), spars, color='coral', alpha=0.8)
        ax.set_xticks(range(len(LAMBDAS)))
        ax.set_xticklabels([str(l) for l in LAMBDAS], rotation=45)
        ax.set_xlabel('λ')
        ax.set_ylabel('Sparsity (%)')
        ax.set_title(f'{title}: Sparsity vs λ')
    
    plt.tight_layout()
    plt.savefig('images/results_combined.png', dpi=150)
    plt.show()


def print_summary(synth_results, wine_results):
    """Print summary tables."""
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    for name, results in [('Synthetic', synth_results), ('Wine', wine_results)]:
        print(f"\n{name} Dataset:")
        print(f"{'λ':>8} | {'Val MSE':>12} | {'Sparsity':>10}")
        print("-"*35)
        for lam in LAMBDAS:
            r = results[lam]
            print(f"{lam:>8} | {r['mse']:>12.6f} | {r['sparsity']*100:>9.2f}%")


if __name__ == "__main__":
    print("STAT 185: Sparse Autoencoder Experiments")
    print(f"Architecture: {INPUT_DIM}→{HIDDEN_DIM}→{LATENT_DIM}→{HIDDEN_DIM}→{INPUT_DIM}\n")
    
    # Synthetic data
    print("Generating synthetic data...")
    X_synth = generate_synthetic_data()
    print("Running synthetic experiments...")
    synth_results = run_experiments(X_synth, "Synthetic")
    
    # Wine data
    print("\nLoading Wine dataset...")
    X_wine = StandardScaler().fit_transform(load_wine().data)
    print("Running Wine experiments...")
    wine_results = run_experiments(X_wine, "Wine")
    
    # Output
    print_summary(synth_results, wine_results)
    plot_results(synth_results, wine_results)
    print("\nDone.")

