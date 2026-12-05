"""Behaviour cloning: multinomial logistic regression (numpy) from observation to the rules' option. Standardisation is folded
back into the weights so the game applies them to raw features. Writes brain_bc.json = {W, tau}."""
import json, glob, sys, numpy as np
X, Y = [], []
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else '/tmp/brains_*.json')):
    for o, x in json.load(open(f)): X.append(x); Y.append(o)
X, Y = np.array(X, float), np.array(Y, int); n, F = X.shape; K = 4
print('rows', n, 'class share', np.bincount(Y, minlength=K) / n)
mu, sd = X.mean(0), X.std(0); mu[0], sd[0] = 0, 1; sd[sd < 1e-6] = 1; Z = (X - mu) / sd
rng = np.random.default_rng(0); idx = rng.permutation(n); te = idx[: n // 5]; tr = idx[n // 5:]
W = np.zeros((K, F)); Yh = np.eye(K)[Y]; lr, lam = 0.5, 1e-4
for it in range(1500):
    zt = Z[tr] @ W.T; zt -= zt.max(1, keepdims=True); p = np.exp(zt); p /= p.sum(1, keepdims=True)
    g = (p - Yh[tr]).T @ Z[tr] / len(tr) + lam * W; W -= lr * g
    if it % 300 == 0: print(it, 'loss', -np.mean(np.log(p[np.arange(len(tr)), Y[tr]] + 1e-9)))
pt = np.argmax(Z[te] @ W.T, 1); print('held-out accuracy', (pt == Y[te]).mean())
for k in range(K): m = Y[te] == k; print(' class', k, 'recall', round((pt[m] == k).mean(), 3) if m.any() else None)
Wr = W / sd; Wr[:, 0] = W[:, 0] - (W[:, 1:] * mu[1:] / sd[1:]).sum(1)  # fold standardisation into raw-feature weights
json.dump({'W': Wr.round(5).tolist(), 'tau': 1.0}, open(sys.argv[2] if len(sys.argv) > 2 else 'brain_bc.json', 'w')); print('wrote', sys.argv[2] if len(sys.argv) > 2 else 'brain_bc.json')
