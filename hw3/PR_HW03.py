# Pattern Recognition - HW03
import math
import numpy as np
import matplotlib.pyplot as plt

# ==================== Q1: PMF, CDF, Bayes ====================
healthy = [4, 3, 1]      # X = 0, 1, 2
defective = [0, 5, 7]    # X = 0, 1, 2

counts = []
for i in range(3):
    counts.append(healthy[i] + defective[i])
N = sum(counts)

# PMF and CDF (ascending order of X)
pmf = []
cdf = []
cumulative = 0                  # integer cumulative count (no rounding error)
for i in range(3):
    pmf.append(counts[i] / N)
    cumulative += counts[i]
    cdf.append(cumulative / N)

# Bayes rule
n_defective = sum(defective)
p_d = n_defective / N                       # prior
p_x2_given_d = defective[2] / n_defective   # likelihood
p_x2 = counts[2] / N                        # evidence
p_d_given_x2 = p_x2_given_d * p_d / p_x2    # posterior

print("===== Q1 =====")
print("counts =", counts, " N =", N)
for i in range(3):
    print(f"X={i}: PMF = {pmf[i]:.4f}   CDF = {cdf[i]:.4f}")
print(f"P(D)       = {p_d:.4f}")
print(f"P(X=2 | D) = {p_x2_given_d:.4f}")
print(f"P(X=2)     = {p_x2:.4f}")
print(f"P(D | X=2) = {p_d_given_x2:.4f}")

# ==================== Q2: covariance and correlation ====================
x = np.array([1, 2, 3, 4])
y = np.array([2, 4, 3, 5])

mean_x, mean_y = np.mean(x), np.mean(y)
var_x, var_y = np.var(x, ddof=1), np.var(y, ddof=1)
S = np.cov(x, y, ddof=1)        # order: X, then Y
r = np.corrcoef(x, y)[0, 1]

print("\n===== Q2 =====")
print(f"mean X = {mean_x:.4f}   mean Y = {mean_y:.4f}")
print(f"var X  = {var_x:.4f}   var Y  = {var_y:.4f}")
print("covariance matrix:")
print(np.array2string(S, formatter={"float_kind": lambda v: f"{v:.4f}"}))
print(f"cov(X,Y)  = {S[0, 1]:.4f}")
print(f"Pearson r = {r:.4f}")

# effect of rescaling X by 10
S10 = np.cov(10 * x, y, ddof=1)
r10 = np.corrcoef(10 * x, y)[0, 1]
print(f"after X*10: cov = {S10[0, 1]:.4f}   r = {r10:.4f}")

plt.figure()
plt.scatter(x, y)
plt.title("Scatter plot of X and Y")
plt.xlabel("X")
plt.ylabel("Y")
plt.tight_layout()
plt.savefig("PR_HW03_Q02_scatter.png", dpi=200)
plt.show()

# ==================== Q3 (optional): distance metrics ====================
Q = (0, 0)
A = (3, 3)
B = (0, 5)


def l1(p, q):
    return sum(abs(a - b) for a, b in zip(p, q))


def l2(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))


def linf(p, q):
    return max(abs(a - b) for a, b in zip(p, q))


print("\n===== Q3 =====")
for name, dist in [("L1", l1), ("L2", l2), ("L-inf", linf)]:
    da, db = dist(Q, A), dist(Q, B)
    if da < db:
        nearest = "A"
    elif db < da:
        nearest = "B"
    else:
        nearest = "tie"
    print(f"{name:5s}: d(Q,A) = {da:.4f}   d(Q,B) = {db:.4f}   nearest = {nearest}")
