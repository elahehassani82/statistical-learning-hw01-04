# Pattern Recognition - HW04 : Feature Selection
import math
import numpy as np
import matplotlib.pyplot as plt

# ==================== Q1: Information Gain ====================
labels = ["S", "S", "S", "S", "D", "D", "D", "D"]
x1 = [0, 0, 0, 1, 0, 1, 1, 1]
x2 = [0, 0, 1, 1, 0, 0, 1, 1]


def entropy(counts):
    # counts = [number of S, number of D]
    total = sum(counts)
    h = 0.0
    for c in counts:
        if c > 0:                    # skip zero counts
            p = c / total
            h -= p * math.log2(p)
    return h


def class_counts(lab):
    return [lab.count("S"), lab.count("D")]


def information_gain(feature, lab, name):
    n = len(lab)
    h_total = entropy(class_counts(lab))
    h_cond = 0.0
    for v in [0, 1]:
        subset = [lab[i] for i in range(n) if feature[i] == v]
        counts = class_counts(subset)
        h_v = entropy(counts)
        h_cond += len(subset) / n * h_v
        print(f"{name}={v}: [S, D] = {counts}  N(v) = {len(subset)}  H = {h_v:.4f} bits")
    ig = h_total - h_cond
    print(f"H(C|{name}) = {h_cond:.4f} bits   IG({name}) = {ig:.4f} bits")
    return ig


print("===== Q1 =====")
print("total [S, D] =", class_counts(labels))
print(f"H(C) = {entropy(class_counts(labels)):.4f} bits")
ig1 = information_gain(x1, labels, "X1")
ig2 = information_gain(x2, labels, "X2")

plt.figure()
plt.bar(["X1 (temperature)", "X2 (vibration)"], [ig1, ig2])
plt.title("Information Gain of each feature")
plt.xlabel("Feature")
plt.ylabel("IG (bits)")
plt.tight_layout()
plt.savefig("PR_HW04_Q01_IG.png", dpi=200)
plt.show()

# ==================== Q2: Welch t-test and redundancy ====================
x1_S = np.array([1, 2, 3]); x1_D = np.array([3, 4, 5])
x2_S = np.array([2, 3, 4]); x2_D = np.array([6, 7, 8])
x2 = np.array([2, 3, 4, 6, 7, 8]); x3 = 2 * x2


def univariate_t_test(a, b, feature_name):
    n1, n2 = len(a), len(b)
    m1, m2 = np.mean(a), np.mean(b)
    v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)
    print(f"{feature_name} means(S,D): {m1:.4f} {m2:.4f} | variances(S,D): {v1:.4f} {v2:.4f}")
    se1, se2 = v1 / n1, v2 / n2
    t = (m1 - m2) / np.sqrt(se1 + se2)
    df = (se1 + se2) ** 2 / (se1 ** 2 / (n1 - 1) + se2 ** 2 / (n2 - 1))
    return t, df


print("\n===== Q2 =====")
t1, df1 = univariate_t_test(x1_S, x1_D, "X1")
t2, df2 = univariate_t_test(x2_S, x2_D, "X2")
r23 = np.corrcoef(x2, x3)[0, 1]
for name, t, df in [("X1", t1, df1), ("X2", t2, df2)]:
    decision = "reject H0" if abs(t) > 2.776 else "fail to reject H0"
    print(f"{name}: t = {t:.4f}  df = {df:.4f}  -> {decision}")
print(f"Pearson(X2, X3) = {r23:.4f}")

t_abs = [abs(t1), abs(t2)]
plt.figure()
plt.bar(["X1", "X2"], t_abs)
plt.axhline(2.776, linestyle="--", color="red", label="critical value = 2.776")
plt.title("Absolute t statistic")
plt.xlabel("Feature")
plt.ylabel("|t|")
plt.legend()
plt.tight_layout()
plt.savefig("PR_HW04_Q02_Ttest.png", dpi=200)
plt.show()

plt.figure()
plt.scatter(x2[:3], x3[:3], marker="o", label="S")
plt.scatter(x2[3:], x3[3:], marker="s", label="D")
plt.title("X2 versus X3")
plt.xlabel("X2")
plt.ylabel("X3")
plt.legend()
plt.tight_layout()
plt.savefig("PR_HW04_Q02_Pearson.png", dpi=200)
plt.show()

# ==================== Q3 (optional): XOR ====================
X1 = [0, 1, 1, 0]
X2 = [0, 1, 0, 1]
labels3 = ["B", "B", "A", "A"]


def ig_general(values, lab):
    # IG of any discrete feature (values may be tuples), classes A / B
    n = len(lab)
    h = entropy([lab.count("A"), lab.count("B")])
    for v in sorted(set(values)):
        sub = [lab[i] for i in range(n) if values[i] == v]
        h -= len(sub) / n * entropy([sub.count("A"), sub.count("B")])
    return h


def conflicts(values, lab):
    # pairs (1-based) with equal feature values but different labels
    return [(i + 1, j + 1)
            for i in range(len(lab)) for j in range(i + 1, len(lab))
            if values[i] == values[j] and lab[i] != lab[j]]


pair = list(zip(X1, X2))
print("\n===== Q3 =====")
print(f"IG(X1)    = {ig_general(X1, labels3):.4f} bits")
print(f"IG(X2)    = {ig_general(X2, labels3):.4f} bits")
print(f"IG(X1,X2) = {ig_general(pair, labels3):.4f} bits")
for name, vals in [("{X1}", X1), ("{X2}", X2), ("{X1,X2}", pair)]:
    c = conflicts(vals, labels3)
    print(f"{name:8s} consistent: {not c}   conflicting pairs: {c}")

predictions = [None] * len(labels3)
for i in range(len(labels3)):
    if X1[i] != X2[i]:
        predictions[i] = "A"
    else:
        predictions[i] = "B"

errors = 0
for i in range(len(labels3)):
    if predictions[i] != labels3[i]:
        errors += 1
print("Predictions:", predictions, "Errors:", errors)

plt.figure()
for cls, marker in [("A", "o"), ("B", "^")]:
    idx = [i for i in range(len(labels3)) if labels3[i] == cls]
    plt.scatter([X1[i] for i in idx], [X2[i] for i in idx],
                marker=marker, s=120, label=f"class {cls}")
plt.title("XOR pattern")
plt.xlabel("X1")
plt.ylabel("X2")
plt.legend()
plt.tight_layout()
plt.savefig("PR_HW04_Q03_XOR.png", dpi=200)
plt.show()
