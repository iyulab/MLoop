import sys, numpy as np
# A compound Poisson-gamma label: a count of events from the features, each a gamma amount whose scale also follows them.
kind, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
icpt = {"z50": 0.0, "z70": -0.9, "z90": -2.4}[kind]
r = np.random.default_rng(seed*100 + {"z50": 1, "z70": 2, "z90": 3}[kind])
n = 10000
X = r.normal(size=(n, 8)).astype(np.float32)
lam = np.exp(icpt + 0.8*X[:,0] - 0.5*X[:,1] + 0.4*X[:,2]*X[:,3])
N = r.poisson(lam)
scale = np.exp(1.0 + 0.5*X[:,4])
y = np.array([r.gamma(2.0, s, size=k).sum() if k else 0.0 for k, s in zip(N, scale)], dtype=np.float32)
cols = [f"x{i}" for i in range(8)] + ["y"]
data = np.column_stack([X, y])
for part, rows in (("train", slice(0, 6000)), ("test", slice(6000, n))):
    np.savetxt(f"{out}-{part}.csv", data[rows], delimiter=",", header=",".join(cols), comments="", fmt="%.6g")
print(kind, seed, "zero share", round(float((y == 0).mean()), 3))
