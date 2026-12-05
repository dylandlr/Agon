"""Behaviour cloning with a small neural net (30 -> 32 tanh -> 4), numpy + Adam. The linear model could not represent the
rules' distance-times-metabolism timing (drink recall 0.6 on brain-visited states). Writes {mu, sd, W1, b1, W2, b2, tau}."""
import json, glob, sys, numpy as np
X, Y = [], []
for f in sorted(glob.glob(sys.argv[1])):
    for o, x in json.load(open(f)): X.append(x); Y.append(o)
X, Y = np.array(X, float), np.array(Y, int); n, F = X.shape; K, H = max(4, int(Y.max()) + 1), 32  # 5 when the "both" label is present
mu, sd = X.mean(0), X.std(0); mu[0], sd[0] = 0, 1; sd[sd < 1e-6] = 1; Z = (X - mu) / sd
rng = np.random.default_rng(0); idx = rng.permutation(n); te, tr = idx[: n // 5], idx[n // 5:]
P = {'W1': rng.normal(0, 1 / np.sqrt(F), (H, F)), 'b1': np.zeros(H), 'W2': rng.normal(0, 1 / np.sqrt(H), (K, H)), 'b2': np.zeros(K)}
m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(v) for k, v in P.items()}; t = 0
def fwd(Zb):
    h = np.tanh(Zb @ P['W1'].T + P['b1']); z = h @ P['W2'].T + P['b2']; z -= z.max(1, keepdims=True); p = np.exp(z); return h, p / p.sum(1, keepdims=True)
for ep in range(12):
    rng.shuffle(tr)
    for i in range(0, len(tr), 512):
        b = tr[i:i + 512]; h, p = fwd(Z[b]); d = p.copy(); d[np.arange(len(b)), Y[b]] -= 1; d /= len(b)
        g = {'W2': d.T @ h, 'b2': d.sum(0)}; dh = (d @ P['W2']) * (1 - h * h); g['W1'] = dh.T @ Z[b]; g['b1'] = dh.sum(0); t += 1
        for k in P: m[k] = 0.9 * m[k] + 0.1 * g[k]; v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2; P[k] -= 3e-3 * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
    _, p = fwd(Z[te]); pt = p.argmax(1); print('epoch', ep, 'held-out acc', round((pt == Y[te]).mean(), 4), flush=True)
for k in range(K): mk = Y[te] == k; print(' class', k, 'recall', round((pt[mk] == k).mean(), 3))
json.dump({'mu': mu.round(5).tolist(), 'sd': sd.round(5).tolist(), **{k: v.round(5).tolist() for k, v in P.items()}, 'tau': 1.0}, open(sys.argv[2], 'w')); print('wrote', sys.argv[2])
