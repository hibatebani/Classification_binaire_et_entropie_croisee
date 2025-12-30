

# ======================================================
# 1. Données d'entraînement
# ======================================================


x_train = [
    0.09291784, 0.46809093, 0.93089486, 0.67612654, 0.73441752,
    0.86847339, 0.49873225, 0.51083168, 0.18343972, 0.99380898,
    0.27840809, 0.38028817, 0.12055708, 0.56715537, 0.92005746,
    0.77072270, 0.85278176, 0.05315950, 0.87168699, 0.58858043
]

y_train = [
    0, 1, 1, 0, 0,
    1, 1, 0, 0, 1,
    0, 1, 0, 1, 1,
    0, 1, 0, 1, 1
]

# ======================================================
# 2. Paramètres du réseau de neurones (fixes)
# ======================================================

# ---- Couche cachée (3 neurones ReLU) ----
# Beta_0 : biais de la couche cachée
beta_0 = [0.3, -1.0, -0.5]

# Omega_0 : poids de la couche cachée
omega_0 = [-1.0, 1.8, 0.65]

# ---- Couche de sortie (linéaire) ----
# Beta_1 : biais de sortie (paramètre étudié dans le projet)
beta_1_initial = 2.6

# Omega_1 : poids de sortie
omega_1 = [-24.0, -8.0, 50.0]

# ======================================================
# 3. Paramètres d'analyse numérique
# ======================================================

# Intervalle de x pour la visualisation de f(x) et sigmoid(f(x))
x_min = 0.0
x_max = 1.0
x_step = 0.01

# Intervalle de variation de beta_1 (Question 4)
beta_1_min = -10.0
beta_1_max = 10.0
beta_1_points = 400

# Petite constante pour éviter les problèmes numériques (log(0))
epsilon = 1e-8

# ======================================================
# 4. Paramètres de visualisation (optionnels mais propres)
# ======================================================

figure_size = (8, 6)
figure_dpi = 100
figures_path = "figures/"
