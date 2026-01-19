# Sparse Autoencoders: Reconstruction-Sparsity Trade-off Analysis

**Course:** STAT 185 - Introduction to Unsupervised Learning  
**Institution:** Harvard University, John A. Paulson School of Engineering and Applied Sciences  
**Term:** Fall 2025  
**Author:** Nikhil J. Babani

---

## Overview

This project investigates the behavior of **overcomplete sparse autoencoders (SAEs)** with L1 sparsity penalties on latent activations. We explore how varying the sparsity penalty λ affects the trade-off between reconstruction fidelity and latent sparsity.

### Key Finding

Both synthetic and real-world datasets exhibit a **U-shaped relationship** between λ and validation MSE:
- Mild sparsity (λ = 0.001–0.01) acts as beneficial regularization, *improving* reconstruction compared to the vanilla autoencoder (λ = 0)
- Higher sparsity penalties degrade reconstruction quality

This demonstrates that the L1 penalty serves dual purposes: promoting interpretable sparse representations *and* acting as a regularizer that improves generalization.

---

## Project Structure

```
sparse-autoencoders/
├── stat185_final.ipynb          # Main experiment notebook
├── stat185_final_report.pdf     # Final report (compiled LaTeX)
├── stat185_final_report.tex     # LaTeX source for report
├── main.py                      # Standalone Python script
├── main_clean.py                # Clean version for report appendix
├── requirements.txt             # Python dependencies
├── docs/                        # Documentation and references
│   └── references.bib           # BibTeX references
└── images/                      # Generated figures for report
```

---

## Method

### Architecture

We use a fixed **overcomplete shallow autoencoder**:

```
Input (13) → Hidden (20) → Latent (32) → Hidden (20) → Output (13)
```

- **Overcomplete:** Latent dimension (32) > Input dimension (13)
- **Shallow:** Single hidden layer in encoder/decoder
- **Activation:** ReLU (naturally encourages non-negative, sparse codes)

### Loss Function

$$\mathcal{L} = \|X - \hat{X}\|_F^2 + \lambda \|Z\|_1$$

Where:
- First term: Reconstruction MSE
- Second term: L1 sparsity penalty on latent activations
- λ ∈ {0, 0.0001, 0.001, 0.01, 0.1, 0.3, 0.5, 0.75, 0.9}

### Datasets

1. **Synthetic Data:** 3000 samples generated from a sparse dictionary model (20 atoms, 5 active per sample)
2. **UCI Wine Dataset:** 178 samples with 13 chemical features

---

## Results Summary

| Dataset | Optimal λ | Best Val MSE | Baseline MSE (λ=0) | Improvement |
|---------|-----------|--------------|---------------------|-------------|
| Synthetic | 0.001 | 0.000457 | 0.000474 | 3.6% |
| Wine | 0.01 | 0.003984 | 0.021324 | **81.3%** |

---

## Requirements

- Python 3.8+
- PyTorch 1.9+
- scikit-learn 0.24+
- NumPy
- Matplotlib
- pandas

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Usage

### Run the Jupyter Notebook
```bash
jupyter notebook stat185_final.ipynb
```

### Run the Python Script
```bash
python main.py
```

### Compile the LaTeX Report
```bash
pdflatex stat185_final_report.tex
bibtex stat185_final_report
pdflatex stat185_final_report.tex
pdflatex stat185_final_report.tex
```

---

## References

- Ng, A. (2011). Sparse autoencoder. CS294A Lecture notes, Stanford University.
- Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. Science, 313(5786), 504-507.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. JRSS-B, 58(1), 267-288.
- Olshausen, B. A., & Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. Nature, 381(6583), 607-609.

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Acknowledgments

This project was completed as part of STAT 185 at Harvard University. Thanks to the course staff for their guidance on unsupervised learning methods.
