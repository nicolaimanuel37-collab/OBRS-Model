
import numpy as np
import matplotlib.pyplot as plt


class OBRSModel:
    def __init__(self):
        # SIMULATION SETTINGS
        self.dt = 0.02
        self.t_max = 150
        self.steps = int(self.t_max / self.dt)

        # PARAMETRI ALLINEATI AL PAPER
        self.p = {
            "a": 0.65,     # Stimolazione plasticità da E
            "b": 0.80,     # Inibizione plasticità da O
            "dp": 0.35,    # Decadimento naturale P
            "g": 0.60,     # Feedback epigenetico da P
            "mu": 0.50,    # Degradazione E da stress oncogenico
            "de": 0.15,    # Decadimento naturale E
            "D1": 0.12,    # Innesco mutazionale (P*E)
            "eta": 1.40,   # Crescita logistica / Effetto Allee O^2(1-O)
            "D2": 1.60,    # Efficacia sorveglianza immunitaria
            "e1": 0.80,    # Attivazione massima sorveglianza
            "e2": 0.40,    # Decadimento sorveglianza
            "Km": 0.45,    # Soglia di attivazione di Hill
            "phi": 0.80,   # Risposta fibrotica all'infiammazione
            "psi": 0.45,   # Inibizione fibrosi da P
            "df": 0.25     # Rimodellamento/decadimento fibrosi
        }

    # SYSTEM DYNAMICS (Equazioni 1-5 del PDF)
    def odes(self, v, I, k):
        P, E, O, S, F = v
        p = self.p

        # (1) Plasticità (P)
        dP = p["a"] * E * (1.0 - F) - p["b"] * O * P - p["dp"] * P

        # (2) Accessibilità Epigenetica (E)
        dE = p["g"] * P * (1.0 - E) - p["mu"] * O * E - p["de"] * E

        # (3) Oncogenesi (O)
        dO = p["D1"] * (P * E) + p["eta"] * (O**2) * (1.0 - O) - p["D2"] * S * O

        # (4) Sorveglianza Immunitaria (S) - Funzione di Hill con esponente k
        hill = (P**k) / (p["Km"]**k + P**k + 1e-12)
        dS = p["e1"] * hill - p["e2"] * S

        # (5) Fibrosi (F)
        dF = p["phi"] * I * (1.0 - F) - p["psi"] * P * F - p["df"] * F

        return np.array([dP, dE, dO, dS, dF])

    # RK4 PURO (senza congelare S_prev)
    def step(self, v, I, k):
        dt = self.dt
        k1 = self.odes(v, I, k)
        k2 = self.odes(v + 0.5 * dt * k1, I, k)
        k3 = self.odes(v + 0.5 * dt * k2, I, k)
        k4 = self.odes(v + dt * k3, I, k)

        v_next = v + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        return np.clip(v_next, 0.0, 1.0)

    def simulate(self, k_val, initial_state=None):
        v = np.zeros((self.steps, 5))
        if initial_state is None:
            # Condizione iniziale rigenerativa (basso carico oncogenico iniziale)
            v[0] = [0.25, 0.40, 0.02, 0.10, 0.10]
        else:
            v[0] = initial_state

        for i in range(self.steps - 1):
            t = i * self.dt
            # Trauma acuto iniziale che decade rapidamente (es. ferita)
            I_t = 1.5 * np.exp(-0.5 * ((t - 10.0) / 3.0)**2)
            v[i + 1] = self.step(v[i], I_t, k_val)

        return v

    def classify(self, data):
        tail = data[int(0.85 * len(data)):]
        o_mean = np.mean(tail[:, 2])
        p_mean = np.mean(tail[:, 0])

        if o_mean > 0.50:
            return "Malignant", "red"
        if p_mean > 0.30:
            return "Regenerative OBRS", "green"
        return "Fibrotic / Quiescent", "gray"


if __name__ == "__main__":
    model = OBRSModel()
    k_values = np.linspace(0.5, 3.0, 60)

    k_plot, P_final, O_final, colors = [], [], [], []

    for k in k_values:
        # 1. Traiettoria da bassa mutazione iniziale (può rigenerare se k > soglia)
        data_low = model.simulate(k, initial_state=[0.30, 0.45, 0.03, 0.15, 0.10])
        _, color1 = model.classify(data_low)
        k_plot.append(k)
        P_final.append(data_low[-1, 0])
        O_final.append(data_low[-1, 2])
        colors.append(color1)

        # 2. Traiettoria da alto danno oncogenico iniziale (attrattore maligno)
        data_high = model.simulate(k, initial_state=[0.30, 0.45, 0.55, 0.15, 0.10])
        _, color2 = model.classify(data_high)
        k_plot.append(k)
        P_final.append(data_high[-1, 0])
        O_final.append(data_high[-1, 2])
        colors.append(color2)

    # BIFURCATION PLOT
    plt.figure(figsize=(11, 5.5))
    plt.scatter(k_plot, P_final, c=colors, s=28, label="Plasticity (P)")
    plt.scatter(k_plot, O_final, c=colors, marker="x", s=28, label="Oncogenesis (O)")
    plt.axvline(1.5, linestyle="--", color="black", alpha=0.5, label="Critical Threshold (k ≈ 1.5)")
    plt.title("OBRS Bifurcation Diagram (Bistability Regime)")
    plt.xlabel("Hill Cooperativity Exponent (k)")
    plt.ylabel("Equilibrium State")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # PHASE SPACE
    plt.figure(figsize=(8, 6))
    for k in [0.8, 1.3, 2.2]:
        data = model.simulate(k, initial_state=[0.30, 0.45, 0.03, 0.15, 0.10])
        P, O = data[:, 0], data[:, 2]
        label, color = model.classify(data)
        plt.plot(P, O, color=color, lw=2, label=f"k={k} ({label})")
        plt.scatter(P[-1], O[-1], color=color, s=60, zorder=5)

    plt.title("Phase Space Dynamics (P vs O)")
    plt.xlabel("Cellular Plasticity (P)")
    plt.ylabel("Oncogenic Load (O)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()
