# Importation des bibliothèques nécessaires
# NumPy : calcul numérique et manipulation de tableaux
# Matplotlib : visualisation graphique
import numpy as np
import matplotlib.pyplot as plt


def nrtl_binary(x1, T, a12, a21, alpha):
    """
    Calcul des coefficients d'activité avec le modèle NRTL pour un système binaire

    Le modèle NRTL (Non-Random Two Liquids) permet de décrire
    le comportement non idéal des mélanges liquides
    en tenant compte des interactions moléculaires.

    Paramètres
    ----------
    x1 : float ou array
        Fraction molaire du constituant 1 (éthanol)
    T : float
        Température absolue (K)
    a12, a21 : float
        Paramètres d'interaction énergétique entre les composants (K)
        a12 : interaction de 1 vers 2
        a21 : interaction de 2 vers 1
    alpha : float
        Paramètre de non-randomness (0.2–0.47 en général)
        Plus alpha est grand, plus le mélange est non aléatoire

    Retour
    ------
    gamma1, gamma2 : float ou array
        Coefficients d’activité de l’éthanol (1) et de l’eau (2)
    """

    # Fraction molaire du constituant 2 (eau)
    x2 = 1 - x1

    # -------------------------------
    # Calcul des paramètres tau_ij
    # -------------------------------
    # tau_ij = a_ij / T
    # Ces paramètres traduisent l’énergie d’interaction
    # entre les molécules i et j
    tau12 = a12 / T
    tau21 = a21 / T

    # -------------------------------
    # Calcul des facteurs G_ij
    # -------------------------------
    # G_ij = exp(-alpha * tau_ij)
    # Ces termes prennent en compte
    # le caractère non aléatoire du mélange
    G12 = np.exp(-alpha * tau12)
    G21 = np.exp(-alpha * tau21)

    # -------------------------------
    # Calcul de ln(gamma1)
    # -------------------------------
    # Expression NRTL du coefficient d’activité
    # du constituant 1 (éthanol)
    term1_gamma1 = tau21 * (G21 / (x1 + x2 * G21))**2
    term2_gamma1 = tau12 * G12 / (x2 + x1 * G12)**2
    ln_gamma1 = x2**2 * (term1_gamma1 + term2_gamma1)

    # -------------------------------
    # Calcul de ln(gamma2)
    # -------------------------------
    # Expression NRTL du coefficient d’activité
    # du constituant 2 (eau)
    term1_gamma2 = tau12 * (G12 / (x2 + x1 * G12))**2
    term2_gamma2 = tau21 * G21 / (x1 + x2 * G21)**2
    ln_gamma2 = x1**2 * (term1_gamma2 + term2_gamma2)

    # Passage de ln(gamma) à gamma
    gamma1 = np.exp(ln_gamma1)
    gamma2 = np.exp(ln_gamma2)

    return gamma1, gamma2


# =====================================================
# Paramètres du système Éthanol (1) – Eau (2)
# =====================================================
T = 298.15        # Température en Kelvin (25 °C)
a12 = -0.8009     # Paramètre d'interaction éthanol → eau
a21 = 1239.5      # Paramètre d'interaction eau → éthanol
alpha = 0.3       # Paramètre de non-randomness


# Domaine de composition : fraction molaire de l’éthanol
x1_range = np.linspace(0.001, 0.999, 100)


# Calcul des coefficients d'activité
gamma1_vals, gamma2_vals = nrtl_binary(x1_range, T, a12, a21, alpha)


# =====================================================
# Affichage de quelques valeurs numériques
# =====================================================
print("Résultats NRTL pour Éthanol (1) - Eau (2) à T = 25 °C")
print("=" * 60)
print(f"{'x_ethanol':<12} {'gamma_ethanol':<18} {'gamma_eau':<18}")
print("-" * 60)

# Affichage de valeurs représentatives du domaine
for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<18.4f} {gamma2_vals[i]:<18.4f}")


# =====================================================
# Coefficients d'activité à dilution infinie
# =====================================================
# γ1∞ : éthanol dilué dans l’eau
gamma1_inf = nrtl_binary(0.001, T, a12, a21, alpha)[0]

# γ2∞ : eau diluée dans l’éthanol
gamma2_inf = nrtl_binary(0.999, T, a12, a21, alpha)[1]

print("\nCoefficients à dilution infinie :")
print(f"gamma1^inf (éthanol dans eau) = {gamma1_inf:.4f}")
print(f"gamma2^inf (eau dans éthanol) = {gamma2_inf:.4f}")


# =====================================================
# Tracé des coefficients d’activité
# =====================================================
plt.figure(figsize=(10, 6))

plt.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='γ éthanol')
plt.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='γ eau')

# Ligne de référence pour le comportement idéal (γ = 1)
plt.axhline(y=1, linestyle='--', alpha=0.4)

plt.xlabel("Fraction molaire d'éthanol, x₁", fontsize=12)
plt.ylabel("Coefficient d'activité γ", fontsize=12)
plt.title("Coefficients d'activité – Système Éthanol / Eau (NRTL, 25 °C)",
          fontsize=13, fontweight='bold')

plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, max(gamma1_inf, gamma2_inf) * 1.1)

plt.tight_layout()
plt.savefig("nrtl_ethanol_eau.png", dpi=300, bbox_inches='tight')
plt.show()
