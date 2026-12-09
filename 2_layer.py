import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

# Sigmoid activation function
sig = lambda x: 1 / (1 + np.exp(-x))

# Downloads and caches mnist_784 automatically
print("Loading MNIST...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
X = mnist.data / 255.0
print("MNIST loaded. Training Layer 1...")

ndata = 10
nvisible = 28 * 28
nhidden1 = 100   # Layer 1 hidden units
nhidden2 = 50    # Layer 2 hidden units (new layer)
nepochs = 200
e = 0.01
noise = 0.05
ngibbs = 3
T = 1 / 4

# Select 10 specific digits
X = np.array([X[34,:], X[8,:], X[5,:], X[7,:], X[9,:], X[0,:], X[32,:], X[15,:], X[17,:], X[22,:]])

# Helper function to train a single RBM layer
def train_rbm(data, n_vis, n_hid, epochs, lr):
    w = 0.1 * np.random.randn(n_vis, n_hid)
    vbias = np.zeros(n_vis)
    hbias = np.zeros(n_hid)
    err = np.zeros(epochs)
    
    for epoch in range(epochs):
        epoch_err = 0
        for v in data:
            # Positive phase
            h = sig(v @ w + hbias)
            hsample = h > np.random.rand(n_hid)
            
            # Negative phase (reconstruction)
            vrecon = sig(w @ hsample + vbias)
            hrecon = sig(vrecon @ w + hbias)
            
            # Update weights and biases
            w += lr * (np.outer(v, h) - np.outer(vrecon, hrecon))
            hbias += lr * (h - hrecon)
            vbias += lr * (v - vrecon)
            epoch_err += ((v - vrecon) ** 2).sum()
        err[epoch] = epoch_err / len(data)
        
    return w, vbias, hbias, err

# --- 1. Train Layer 1 (784 -> 100) ---
w1, vbias1, hbias1, err1 = train_rbm(X, nvisible, nhidden1, nepochs, e)
print("Layer 1 done. Training Layer 2...")

# Transform input X into hidden representations to feed into Layer 2
H1_data = sig(X @ w1 + hbias1)

# --- 2. Train Layer 2 (100 -> 50) ---
w2, vbias2, hbias2, err2 = train_rbm(H1_data, nhidden1, nhidden2, nepochs, e)
print("Layer 2 done. Generating plots...")

# Plot training errors for both layers
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(err1, '.')
plt.title('Layer 1 Error (784 -> 100)')
plt.xlabel('epoch'); plt.ylabel('error')

plt.subplot(1, 2, 2)
plt.plot(err2, '.')
plt.title('Layer 2 Error (100 -> 50)')
plt.xlabel('epoch'); plt.ylabel('error')
plt.tight_layout()
plt.savefig('rbm_training_errors.png')
plt.close()
print("Saved rbm_training_errors.png")

# --- 3. Plot iterations of noisy patterns through both layers ---
r = np.random.rand(ndata, nvisible) < noise
flipped = (1 - r) * X + r * (1 - X)  # Flip random bits in input

plt.figure(figsize=(12, 4))
for g in range(ngibbs):
    for i in range(ndata):
        plt.subplot(ngibbs, ndata, g * ndata + i + 1)
        plt.axis('off')
        plt.imshow(flipped[i].reshape(28, 28), 'gray')
        
        # Pass UP through Layer 1 -> Layer 2
        h1 = sig(1. / T * (flipped[i] @ w1 + hbias1)) > np.random.rand(nhidden1)
        h2 = sig(1. / T * (h1 @ w2 + hbias2)) > np.random.rand(nhidden2)
        
        # Reconstruct DOWN through Layer 2 -> Layer 1 -> Visible
        h1_recon = sig(1. / T * (w2 @ h2 + vbias2)) > np.random.rand(nhidden1)
        flipped[i] = sig(1. / T * (w1 @ h1_recon + vbias1)) > np.random.rand(nvisible)

plt.suptitle('2-Layer DBN Denoising Across Gibbs Steps')
plt.savefig('rbm_denoising.png')
plt.close()
print("Saved rbm_denoising.png")

# Save weights so Ian can load them directly without retraining
np.savez('rbm_2layer.npz', X=X, w1=w1, vbias1=vbias1, hbias1=hbias1,
         w2=w2, vbias2=vbias2, hbias2=hbias2, err1=err1, err2=err2)
print("Saved rbm_2layer.npz")