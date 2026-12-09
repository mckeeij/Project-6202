import numpy as np
import matplotlib.pyplot as plt

sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -20, 20)))
weights = np.load('rbm_2layer.npz')

def make_static(density=0.5):
    """Generates a full 28x28 grid of pure random static."""
    return (np.random.rand(784) < density).astype(float)

def gibbs_step(v_in, w, T=1.0, sample_visible=True):
    # Upward pass: Visible -> H1 -> H2
    h1_prob = sig((1.0 / T) * (v_in @ w['w1'] + w['hbias1']))
    h1 = (h1_prob > np.random.rand(len(h1_prob))).astype(float)

    h2_prob = sig((1.0 / T) * (h1 @ w['w2'] + w['hbias2']))
    h2 = (h2_prob > np.random.rand(len(h2_prob))).astype(float)

    # Downward pass: H2 -> H1 -> Visible
    h1_down_prob = sig((1.0 / T) * (w['w2'] @ h2 + w['vbias2']))
    h1_down = (h1_down_prob > np.random.rand(len(h1_down_prob))).astype(float)

    v_out_prob = sig((1.0 / T) * (w['w1'] @ h1_down + w['vbias1']))
    v_out = (v_out_prob > np.random.rand(len(v_out_prob))).astype(float) if sample_visible else v_out_prob
    return v_out, h1, h2

def save_frame(img, step_num, active_h2=None):
    plt.figure(figsize=(3, 3))
    plt.axis('off')
    title = f"Step {step_num} (Pure Static)" if active_h2 is None else f"Step {step_num} | H2: {active_h2}/50"
    plt.title(title)
    plt.imshow(img.reshape(28, 28), cmap='gray', vmin=0, vmax=1)
    plt.tight_layout()
    plt.savefig('current_step.png')
    plt.close()

if __name__ == "__main__":
    # 1. Start with 100% full-frame 50/50 static (corners and edges included)
    state = make_static(density=0.5)
    history = [state.copy()]
    
    # Save Step 0 immediately so you see the raw static BEFORE any RBM pass!
    save_frame(state, step_num=0)
    print("Saved Step 0 (pure static) to current_step.png! Open it now before pressing Enter.")
    print("Press [Enter] for 1 step, type a number (e.g. '5'), or 'q' to quit.\n")

    step_num = 0
    while True:
        cmd = input(f"Step {step_num} > ").strip().lower()
        if cmd == 'q':
            break
        n_steps = int(cmd) if cmd.isdigit() else 1
        for _ in range(n_steps):
            state, h1, h2 = gibbs_step(state, weights, T=1.0, sample_visible=True)
            step_num += 1
            history.append(state.copy())

        save_frame(state, step_num=step_num, active_h2=int(h2.sum()))
        print(f"  -> Updated current_step.png (Active H1: {int(h1.sum())}/100, H2: {int(h2.sum())}/50)")

    # Save full filmstrip starting at t=0
    cols = min(len(history), 10)
    rows = int(np.ceil(len(history) / cols))
    plt.figure(figsize=(cols * 1.5, rows * 1.8))
    for idx, img in enumerate(history):
        plt.subplot(rows, cols, idx + 1)
        plt.axis('off')
        plt.title(f"t={idx}", fontsize=9)
        plt.imshow(img.reshape(28, 28), cmap='gray', vmin=0, vmax=1)
    plt.suptitle("Manual Gibbs Sampling Filmstrip (t=0 is Raw Static)")
    plt.tight_layout()
    plt.savefig('gibbs_filmstrip.png')
    plt.close()
    print("Saved gibbs_filmstrip.png")
