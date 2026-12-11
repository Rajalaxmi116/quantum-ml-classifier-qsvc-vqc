# %% [markdown]
# # Quantum Machine Learning Classifier: QSVC + VQC (Handbook Project 20)
# Quantum Computing Virtual Internship – individual project.
# Tools: Python, Qiskit 2.x, Qiskit Aer, scikit-learn, NumPy, Matplotlib.
# Install on Colab: `!pip install qiskit qiskit-aer scikit-learn matplotlib`
# Reference: Qiskit Machine Learning tutorials and IBM Quantum "Quantum Kernel Training" (concepts); code below is written from scratch.

# %%
import time, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.datasets import make_moons, make_circles, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit.quantum_info import Statevector, Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
SEED = 42; np.random.seed(SEED); OUT = "figures/"; R = {}

# %% [markdown]
# ## 1. Data: moons, circles (2 qubits) and Wine (4 qubits after PCA)
# All features are rescaled to [0, pi] so they can be used as rotation angles.

# %%
def prep(X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    sc = MinMaxScaler((0, np.pi)).fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte
D = {}
D["Moons"]   = prep(*make_moons(n_samples=120, noise=0.15, random_state=SEED))
D["Circles"] = prep(*make_circles(n_samples=120, noise=0.10, factor=0.5, random_state=SEED))
w = load_wine(); m = w.target < 2                      # binary: class 0 vs 1
Xw = PCA(n_components=4, random_state=SEED).fit_transform(MinMaxScaler().fit_transform(w.data[m]))
D["Wine (4 qubits)"] = prep(Xw, w.target[m])

# %% [markdown]
# ## 2. Quantum feature map and exact kernel
# |phi(x)> = U(x)|0..0> with a ZZ feature map; kernel K(xi,xj) = |<phi(xi)|phi(xj)>|^2.

# %%
def fmap(n): return zz_feature_map(n, reps=2, entanglement="full")
SEL = {}   # selected bandwidth (feature scale) per dataset
def states(fm, X, s=1.0):
    return np.array([Statevector(fm.assign_parameters(list(s * x))).data for x in X])
def kernel_from_states(A, B): return np.abs(A.conj() @ B.T) ** 2

# %% [markdown]
# ## 3. QSVC = classical SVM on a precomputed quantum kernel; classical baselines

# %%
res = {}
for name, (Xtr, Xte, ytr, yte) in D.items():
    n = Xtr.shape[1]; fm = fmap(n)
    def kern(sc):
        A, B = states(fm, Xtr, sc), states(fm, Xte, sc); return kernel_from_states(A, A), kernel_from_states(B, A)
    # untuned kernel (scale 1.0) vs bandwidth chosen by 5-fold CV on the TRAINING set only
    K1, Kt1 = kern(1.0); untuned = float(SVC(kernel="precomputed", C=10).fit(K1, ytr).score(Kt1, yte))
    cv = {}
    for sc in [0.1, 0.2, 0.3, 0.5, 1.0]:
        K, _ = kern(sc); sc_acc = []
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=SEED).split(K, ytr):
            sc_acc.append(SVC(kernel="precomputed", C=10).fit(K[np.ix_(a_, a_)], ytr[a_]).score(K[np.ix_(b_, a_)], ytr[b_]))
        cv[sc] = np.mean(sc_acc)
    SEL[name] = max(cv, key=cv.get); t = time.time()
    Ktr, Kte = kern(SEL[name]); Str = states(fm, Xtr, SEL[name])
    qsvc = SVC(kernel="precomputed", C=10).fit(Ktr, ytr)
    t_q = time.time() - t
    r = {"QSVC": float(qsvc.score(Kte, yte)), "QSVC_untuned": untuned, "scale": SEL[name], "cv": {str(k): float(v) for k, v in cv.items()}, "t_qsvc": t_q}
    for nm, clf in [("Linear SVM", SVC(kernel="linear")), ("RBF SVM", SVC(kernel="rbf", gamma="scale"))]:
        t = time.time(); clf.fit(Xtr, ytr); r[nm] = float(clf.score(Xte, yte)); r["t_" + nm] = time.time() - t
    res[name] = r
    if name == "Moons": KT, Kmoons = Ktr, (Ktr, ytr, qsvc, Str)
R["accuracy"] = res
print({k: {a: round(b, 3) for a, b in v.items() if isinstance(b, float)} for k, v in res.items()})

# %% [markdown]
# ## 4. Compute-uncompute check on a shot-based simulator (AerSimulator)
# P("00..0") after U(xj)^dagger U(xi) equals K(xi, xj).

# %%
def cu_circuit(fm, xi, xj, sc=1.0):
    qc = fm.assign_parameters(list(sc * xi)).compose(fm.assign_parameters(list(sc * xj)).inverse())
    qc.measure_all(); return qc
Xtr, Xte, ytr, yte = D["Moons"]; fm2 = fmap(2); sim = AerSimulator(seed_simulator=SEED)
pairs = [(0, 1), (0, 5), (2, 7), (3, 3), (10, 40), (20, 60)]
chk = []
for i, j in pairs:
    c = sim.run(transpile(cu_circuit(fm2, Xtr[i], Xtr[j], SEL['Moons']), sim), shots=8192).result().get_counts()
    chk.append((i, j, c.get("00", 0) / 8192, float(KT[i, j])))
R["compute_uncompute_check"] = chk
print(chk)

# %% [markdown]
# ## 5. Variational Quantum Classifier (VQC)
# Feature map -> RealAmplitudes ansatz (trainable) -> class = parity of measured bitstring.
# Loss = cross-entropy on exact probabilities; optimiser = COBYLA.

# %%
def vqc_setup(n, reps=3):
    fm, an = fmap(n), real_amplitudes(n, reps=reps)
    par = np.array([bin(k).count("1") % 2 for k in range(2 ** n)])
    return fm, an, par
def vqc_probs(theta, S, an, par):
    U = Operator(an.assign_parameters(list(theta))).data
    p = np.abs(S @ U.T) ** 2; p1 = p[:, par == 1].sum(1)
    return np.clip(p1, 1e-9, 1 - 1e-9)
def train_vqc(name, maxiter=400):
    Xtr, Xte, ytr, yte = D[name]; n = Xtr.shape[1]; fm, an, par = vqc_setup(n); best = None; t = time.time()
    for sc in [0.1, 0.3, 0.5, 1.0, 1.5]:      # feature scale chosen by lowest TRAINING loss (no test data used)
        Str, Ste = states(fm, Xtr, sc), states(fm, Xte, sc)
        def loss(th):
            p = vqc_probs(th, Str, an, par); l = -np.mean(ytr * np.log(p) + (1 - ytr) * np.log(1 - p)); hist.append(l); return l
        for r_ in range(3):                  # 3 random restarts
            hist = []; th0 = np.random.RandomState(SEED + r_).uniform(0, 2 * np.pi, an.num_parameters)
            o = minimize(loss, th0, method="COBYLA", options={"maxiter": maxiter})
            if best is None or o.fun < best["fun"]: best = dict(fun=o.fun, x=o.x, hist=hist, sc=sc, Str=Str, Ste=Ste)
    o = best; acc = lambda S, y: float(np.mean((vqc_probs(o["x"], S, an, par) > .5) == y))
    return dict(theta=o["x"], hist=o["hist"], sc=o["sc"], train=acc(o["Str"], ytr), test=acc(o["Ste"], yte), time=time.time() - t, fm=fm, an=an, par=par)
V = {k: train_vqc(k) for k in D}
for k in D: R["accuracy"][k]["VQC"] = V[k]["test"]; R["accuracy"][k]["VQC_train"] = V[k]["train"]; R["accuracy"][k]["vqc_scale"] = V[k]["sc"]; R["accuracy"][k]["t_vqc"] = V[k]["time"]
print({k: (round(V[k]["train"], 3), round(V[k]["test"], 3)) for k in V})

# %% [markdown]
# ## 6. Figures: circuits, kernel matrix, loss curves, decision boundaries

# %%
import os; os.makedirs(OUT, exist_ok=True)
fmap(2).decompose().draw("mpl", style="iqp", filename=OUT + "fig_featuremap.png")
real_amplitudes(2, reps=3).decompose().draw("mpl", style="iqp", filename=OUT + "fig_ansatz.png")
cu_circuit(fmap(2), Xtr[0], Xtr[1], SEL['Moons']).decompose().draw("mpl", style="iqp", fold=-1, filename=OUT + "fig_cu.png")
Ktr, ytr_m, qsvc_m, Str_m = Kmoons
order = np.argsort(ytr_m)
plt.figure(figsize=(4.6, 4)); plt.imshow(Ktr[np.ix_(order, order)], cmap="viridis"); plt.colorbar(label="K(xi,xj)")
plt.title("Quantum kernel matrix (Moons, sorted by class)"); plt.tight_layout(); plt.savefig(OUT + "fig_kernel.png", dpi=160); plt.close()
plt.figure(figsize=(5.2, 3.4))
for k in V: plt.plot(V[k]["hist"], label=k)
plt.xlabel("COBYLA iteration"); plt.ylabel("cross-entropy loss"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(OUT + "fig_loss.png", dpi=160); plt.close()
# decision boundaries (Moons & Circles)
for name in ["Moons", "Circles"]:
    Xtr, Xte, ytr, yte = D[name]; fm2 = fmap(2)
    g = np.linspace(0, np.pi, 36); GX, GY = np.meshgrid(g, g); G = np.c_[GX.ravel(), GY.ravel()]
    sc = SEL[name]; Sg, Str2 = states(fm2, G, sc), states(fm2, Xtr, sc)
    q = SVC(kernel="precomputed", C=10).fit(kernel_from_states(Str2, Str2), ytr)
    Zq = q.predict(kernel_from_states(Sg, Str2)).reshape(GX.shape)
    v = V[name]; Zv = (vqc_probs(v["theta"], states(fm2, G, v["sc"]), v["an"], v["par"]) > .5).reshape(GX.shape)
    Zl = SVC(kernel="linear").fit(Xtr, ytr).predict(G).reshape(GX.shape)
    Zr = SVC(kernel="rbf").fit(Xtr, ytr).predict(G).reshape(GX.shape)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3))
    for a, Z, t in zip(ax, [Zq, Zv, Zr, Zl], [f"QSVC ({R['accuracy'][name]['QSVC']:.2f})", f"VQC ({v['test']:.2f})", f"RBF SVM ({R['accuracy'][name]['RBF SVM']:.2f})", f"Linear SVM ({R['accuracy'][name]['Linear SVM']:.2f})"]):
        a.contourf(GX, GY, Z, alpha=.3, cmap="coolwarm"); a.scatter(*Xtr.T, c=ytr, cmap="coolwarm", edgecolor="k", s=18)
        a.scatter(*Xte.T, c=yte, cmap="coolwarm", edgecolor="k", marker="s", s=22); a.set_title(t + " test acc", fontsize=10); a.set_xticks([]); a.set_yticks([])
    plt.suptitle(f"{name}: decision regions (circles = train, squares = test)", fontsize=11); plt.tight_layout(); plt.savefig(OUT + f"fig_boundary_{name.lower()}.png", dpi=160); plt.close()
# accuracy bars
names = list(D); mods = ["Linear SVM", "RBF SVM", "QSVC", "VQC"]; xs = np.arange(len(names))
plt.figure(figsize=(6.4, 3.6))
for i, md in enumerate(mods): plt.bar(xs + i * .2 - .3, [R["accuracy"][n][md] for n in names], .2, label=md)
plt.xticks(xs, names); plt.ylim(0, 1.05); plt.ylabel("test accuracy"); plt.legend(ncol=4, fontsize=8, loc="lower center"); plt.tight_layout(); plt.savefig(OUT + "fig_accuracy.png", dpi=160); plt.close()

# %% [markdown]
# ## 7. Hardware-noise study: shot-based kernel with depolarizing noise
# 2-qubit (CX) error rate p; 1-qubit error p/10; 1024 shots per kernel entry. Subset: 40 train / 30 test (Moons).

# %%
Xtr, Xte, ytr, yte = D["Moons"]; a, b = 40, 30; Xa, ya, Xb, yb = Xtr[:a], ytr[:a], Xte[:b], yte[:b]
fm2 = fmap(2); basis = ["u", "cx"]
circs = [cu_circuit(fm2, Xa[i], Xa[j], SEL['Moons']) for i in range(a) for j in range(i + 1, a)] + [cu_circuit(fm2, Xb[i], Xa[j], SEL['Moons']) for i in range(b) for j in range(a)]
t = time.time(); tc = transpile(circs, basis_gates=basis, optimization_level=1, seed_transpiler=SEED); print("transpiled", len(tc), round(time.time() - t, 1), "s")
def noisy_kernel(p):
    nm = NoiseModel(basis_gates=basis)
    if p > 0: nm.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cx"]); nm.add_all_qubit_quantum_error(depolarizing_error(p / 10, 1), ["u"])
    sm = AerSimulator(noise_model=nm, seed_simulator=SEED); cts = sm.run(tc, shots=1024).result().get_counts()
    v = np.array([c.get("00", 0) / 1024 for c in cts]); K = np.eye(a); k = 0
    for i in range(a):
        for j in range(i + 1, a): K[i, j] = K[j, i] = v[k]; k += 1
    Kt = v[k:].reshape(b, a); return K, Kt
noise = []
for p in [0, 0.005, 0.01, 0.02, 0.05]:
    K, Kt = noisy_kernel(p); clf = SVC(kernel="precomputed", C=10).fit(K, ya)
    noise.append((p, float(clf.score(Kt, yb)), float(np.mean(np.abs(K - kernel_from_states(states(fm2, Xa, SEL['Moons']), states(fm2, Xa, SEL['Moons'])))))))
R["noise"] = noise; print(noise)
plt.figure(figsize=(5.2, 3.4)); plt.plot([n[0] for n in noise], [n[1] for n in noise], "o-", label="test accuracy"); plt.plot([n[0] for n in noise], [n[2] for n in noise], "s--", label="mean |K_noisy - K_exact|")
plt.xlabel("CX depolarizing error p"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(OUT + "fig_noise.png", dpi=160); plt.close()
json.dump(R, open("results.json", "w"), indent=1)
