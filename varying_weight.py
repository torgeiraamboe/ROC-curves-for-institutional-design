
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
    n = len(weights)

    for bits in itertools.product([0, 1], repeat=n):
        s = sum(w * b for w, b in zip(weights, bits))
        p = np.prod([prob if b else (1 - prob)
                     for b, prob in zip(bits, probs)])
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
    # Sort by false-alarm rate (x-axis)
    order = np.argsort(F)
    F_sorted = F[order]
    R_sorted = R[order]
    return np.trapezoid(R_sorted, F_sorted)





def plot_weighted_rule_comparison(weight_schemes, p_list, q_list, tau_values):

    colors = [plt.cm.viridis(i) for i in np.linspace(0, 1, len(weight_schemes))]

    plt.figure(figsize=(8, 8))

    # print("----------------------------------")
    # print("AUC values for each decision rule:")
    # print("----------------------------------")

    for i, scheme in enumerate(weight_schemes):
        weights = scheme["w"]
        base_label = scheme["label"]

        R, F = compute_R_F(weights, p_list, q_list, tau_values)
        auc = compute_auc(F, R)

        # Print to console
        # print(f"{base_label}: AUC = {auc:.4f}")

        # Label in plot
        w_string = ", ".join(str(w) for w in weights)
        label = f"{base_label}   w=[{w_string}]   (AUC={auc:.3f})"

        # Viridis colors and unbiased scheme in front
        z = 10 if base_label == "Unbiased" else 2
        plt.plot(F, R, marker='o', label=label, color=colors[i], zorder=z)

    p_string = ", ".join(f"{p:.2f}" for p in p_list)
    q_string = ", ".join(f"{q:.2f}" for q in q_list)
    title = (
        "ROC Curves for different weight schemes\n"
        f"p = [{p_string}]    q = [{q_string}]"
    )
    plt.title(title)

    plt.plot([0,1], [0,1], 'k--', alpha=0.5)
    plt.xlabel("False alarm probability  F(τ)")
    plt.ylabel("Retaliation probability  R(τ)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()






if __name__ == "__main__":

    probability_sets = [

        {
            "label": "HighSymmetric",
                "p": [0.85, 0.85, 0.85, 0.85],
                "q": [0.05, 0.05, 0.05, 0.05]
        },
        {
            "label": "MediumSymmetric",
            "p": [0.75, 0.75, 0.75, 0.75],
            "q": [0.10, 0.10, 0.10, 0.10]
        },
        {
            "label": "LowSymmetric",
            "p": [0.60, 0.60, 0.60, 0.60],
            "q": [0.20, 0.20, 0.20, 0.20]
        },
        {
            "label": "CompetenceDecreasing",
            "p": [0.90, 0.80, 0.70, 0.60],
            "q": [0.05, 0.10, 0.15, 0.20]
        },
        {
            "label": "StrongDecreasing",
            "p": [0.85, 0.70, 0.55, 0.40],
            "q": [0.05, 0.10, 0.20, 0.30]
        },
        {
            "label": "IncreasingMild",
            "p": [0.60, 0.65, 0.70, 0.75],
            "q": [0.25, 0.20, 0.15, 0.10]
        },
        {
            "label": "IncreasingMedium",
            "p": [0.55, 0.65, 0.75, 0.85],
            "q": [0.35, 0.25, 0.15, 0.05]
        },
        {
            "label": "IncreasingStrong",
            "p": [0.50, 0.60, 0.75, 0.90],
            "q": [0.40, 0.30, 0.15, 0.05]
        },
        {
            "label": "QuasiRandom",
            "p": [0.55, 0.55, 0.55, 0.55],
            "q": [0.45, 0.45, 0.45, 0.45]
        },
        {
            "label": "AlternatingHL",
            "p": [0.85, 0.55, 0.80, 0.50],
            "q": [0.05, 0.25, 0.10, 0.30]
        },
        {
            "label": "HighHighLowLow",
            "p": [0.90, 0.88, 0.60, 0.50],
            "q": [0.05, 0.06, 0.25, 0.30]
        },
        {
            "label": "RandomMixed1",
            "p": [0.72, 0.58, 0.81, 0.63],
            "q": [0.11, 0.22, 0.07, 0.19]
        },
        {
            "label": "RandomMixed2_Outlier",
            "p": [0.78, 0.82, 0.79, 0.40],
            "q": [0.12, 0.10, 0.11, 0.35]
        },
        {
            "label": "HL_MH",
            "p": [0.88, 0.55, 0.70, 0.83],
            "q": [0.06, 0.28, 0.18, 0.10]
        }

    ]

    weight_schemes = [
        {"w": [1,1,1,1],            "label": "Unbiased"},
        {"w": [4,0,0,0],            "label": "Dictator"},
        {"w": [2.5,0.5,0.5,0.5],    "label": "Veto"},
        {"w": [1.2,1.1,0.9,0.8],    "label": "Technology"},
        {"w": [1.6,0.8,0.8,0.8],    "label": "Frontline"},
        {"w": [1.6,1.2,0.8,0.4],    "label": "Geographical"},
        {"w": [1.3,1.3,0.7,0.7],    "label": "Two-bloc"},
    ]

    # Threshold sweep
    tau_values = np.linspace(0, sum(weight_schemes[0]["w"]), 50)

    for prob in probability_sets:
        p_list = prob["p"]
        q_list = prob["q"]
        p_label = prob["label"]

        plot_weighted_rule_comparison(weight_schemes, p_list, q_list, tau_values)

        filename = f"ROC_{p_label}.png".replace(" ", "_")
        plt.savefig(filename, dpi=300)
        plt.close()

        # print(f"Saved {filename}")