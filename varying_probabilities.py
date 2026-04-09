import numpy as np
import itertools
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 13,
    "axes.labelsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13
})

def weighted_sum_distribution(weights, probs):
    support = {}
    for bits in itertools.product([0, 1], repeat=len(weights)):
        s = sum(w * b for w, b in zip(weights, bits))
        p = np.prod([prob if b else (1 - prob) for b, prob in zip(bits, probs)])
        support[s] = support.get(s, 0) + p

    xs = np.array(sorted(support.keys()))
    ps = np.array([support[x] for x in xs])
    return xs, ps


def compute_R_F(weights, p_list, q_list, tau_values):
    xs_R, pmf_R = weighted_sum_distribution(weights, p_list)
    xs_F, pmf_F = weighted_sum_distribution(weights, q_list)

    R = np.array([pmf_R[xs_R >= tau].sum() for tau in tau_values])
    F = np.array([pmf_F[xs_F >= tau].sum() for tau in tau_values])
    return R, F


def compute_auc(F, R):
    order = np.argsort(F)
    F_sorted = F[order]
    R_sorted = R[order]
    return np.trapezoid(R_sorted, F_sorted)


def plot_single_weight_multiple_probabilities(weights, scenarios, tau_values):

    colors = [plt.cm.viridis(i) for i in np.linspace(0, 1, len(scenarios))]

    plt.figure(figsize=(8, 8))

    print("----------------------------------")
    print("AUC, optimal τ, and max R statistics for each probability vector:")
    print("----------------------------------")

    for i, sc in enumerate(scenarios):

        p_list = sc["p"]
        q_list = sc["q"]
        label = sc["label"]

        # Compute ROC arrays
        R, F = compute_R_F(weights, p_list, q_list, tau_values)
        auc = compute_auc(F, R)

        # Compute optimal tau
        J = R - F
        idx_J = np.argmax(J)
        tau_opt = tau_values[idx_J]
        J_max = J[idx_J]

        # Compute R and F at tau*
        R_at_tau_opt = R[idx_J]
        F_at_tau_opt = F[idx_J]

        print(f"{label}:  AUC = {auc:.4f},  "
              f"Optimal τ = {tau_opt:.3f},  J = {J_max:.3f},  "
              f"R(τ*) = {R_at_tau_opt:.3f},  F(τ*) = {F_at_tau_opt:.3f}")

        # Plot ROC curve
        plt.plot(F, R, marker='o', color=colors[i], label=f"{label}")

    plt.title("ROC curves for the unbiased weight scheme")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False alarm probability  F(τ)")
    plt.ylabel("Retaliation probability  R(τ)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    weights = [1, 1, 1, 1]

    scenarios = [

        {"label": "HighSymmetric",   
         "p": [0.85, 0.85, 0.85, 0.85], "q": [0.05, 0.05, 0.05, 0.05]},
        {"label": "MediumSymmetric", 
         "p": [0.75, 0.75, 0.75, 0.75], "q": [0.10, 0.10, 0.10, 0.10]},
        {"label": "LowSymmetric",    
         "p": [0.60, 0.60, 0.60, 0.60], "q": [0.20, 0.20, 0.20, 0.20]},
        {"label": "CompetenceDecreasing",
         "p": [0.90, 0.80, 0.70, 0.60], "q": [0.05, 0.10, 0.15, 0.20]},
        {"label": "StrongDecreasing",
         "p": [0.85, 0.70, 0.55, 0.40], "q": [0.05, 0.10, 0.20, 0.30]},
        {"label": "IncreasingMild",
         "p": [0.60, 0.65, 0.70, 0.75], "q": [0.25, 0.20, 0.15, 0.10]},
        {"label": "IncreasingMedium",
         "p": [0.55, 0.65, 0.75, 0.85], "q": [0.35, 0.25, 0.15, 0.05]},
        {"label": "IncreasingStrong",
         "p": [0.50, 0.60, 0.75, 0.90], "q": [0.40, 0.30, 0.15, 0.05]},
        {"label": "QuasiRandom",
         "p": [0.55, 0.55, 0.55, 0.55], "q": [0.45, 0.45, 0.45, 0.45]},
        {"label": "AlternatingHL",
         "p": [0.85, 0.55, 0.80, 0.50], "q": [0.05, 0.25, 0.10, 0.30]},
        {"label": "HighHighLowLow",
         "p": [0.90, 0.88, 0.60, 0.50], "q": [0.05, 0.06, 0.25, 0.30]},
        {"label": "RandomMixed1",
         "p": [0.72, 0.58, 0.81, 0.63], "q": [0.11, 0.22, 0.07, 0.19]},
        {"label": "RandomMixed2_Outlier",
         "p": [0.78, 0.82, 0.79, 0.40], "q": [0.12, 0.10, 0.11, 0.35]},
        {"label": "HL_MH",
         "p": [0.88, 0.55, 0.70, 0.83], "q": [0.06, 0.28, 0.18, 0.10]},
    ]

    tau_values = np.linspace(0, sum(weights), 40)

    # Plot ROC curves for all scenarios for one weight scheme
    plot_single_weight_multiple_probabilities(weights, scenarios, tau_values)