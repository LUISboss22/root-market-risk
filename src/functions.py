# src/functions.py
import numpy as np
from scipy.stats import norm, shapiro

def calcular_var_parametrico(mu_h, sigma_h, nivel_confianza, capital):
    """Calcula el VaR Paramétrico (Varianza-Covarianza)."""
    z_score = norm.ppf(nivel_confianza)
    var_param_pct = -(mu_h - z_score * sigma_h)
    var_param_mon = capital * var_param_pct
    return z_score, var_param_pct, var_param_mon

def calcular_var_historico(rendimientos_portafolio, horizonte, nivel_confianza, capital):
    """Calcula el VaR Histórico (No paramétrico)."""
    if horizonte == 1:
        rendimientos_h = rendimientos_portafolio
    else:
        rendimientos_h = rendimientos_portafolio.rolling(window=horizonte).sum().dropna()

    alpha_perdida = (1 - nivel_confianza) * 100
    percentil_hist = np.percentile(rendimientos_h, alpha_perdida)
    var_hist_pct = -percentil_hist
    var_hist_mon = capital * var_hist_pct
    return rendimientos_h, alpha_perdida, percentil_hist, var_hist_pct, var_hist_mon

def calcular_var_monte_carlo(mu_diaria, sigma_diaria, horizonte, n_simulaciones, alpha_perdida, capital, seed=42):
    """Calcula el VaR mediante simulación de Monte Carlo."""
    np.random.seed(seed)
    sim_retornos_diarios = np.random.normal(mu_diaria, sigma_diaria, size=(horizonte, n_simulaciones))
    sim_retornos_acum = sim_retornos_diarios.sum(axis=0)

    percentil_mc = np.percentile(sim_retornos_acum, alpha_perdida)
    var_mc_pct = -percentil_mc
    var_mc_mon = capital * var_mc_pct
    return sim_retornos_acum, percentil_mc, var_mc_pct, var_mc_mon

def calcular_cvar(rendimientos_h, percentil_hist, var_hist_pct, capital):
    """Calcula el Expected Shortfall / CVaR."""
    peores_rendimientos = rendimientos_h[rendimientos_h <= percentil_hist]
    cvar_pct = -peores_rendimientos.mean() if len(peores_rendimientos) > 0 else var_hist_pct
    cvar_mon = capital * cvar_pct
    return cvar_pct, cvar_mon

def test_normality(rendimientos_portafolio):
    """Realiza la prueba de Shapiro-Wilk para comprobar la normalidad."""
    stat, p_val = shapiro(rendimientos_portafolio)
    return stat, p_val