# src/classes.py
import numpy as np
from src.functions import (
    calcular_var_parametrico,
    calcular_var_historico,
    calcular_var_monte_carlo,
    calcular_cvar,
    test_normality
)

class PortfolioRiskEngine:
    def __init__(self, rendimientos_portafolio, horizonte, nivel_confianza, capital, n_simulaciones=10000):
        self.rendimientos_portafolio = rendimientos_portafolio
        self.horizonte = horizonte
        self.nivel_confianza = nivel_confianza
        self.capital = capital
        self.n_simulaciones = n_simulaciones

        # Estadísticas base
        self.mu_diaria = rendimientos_portafolio.mean()
        self.sigma_diaria = rendimientos_portafolio.std()

        # Escalación
        self.mu_h = self.mu_diaria * horizonte
        self.sigma_h = self.sigma_diaria * np.sqrt(horizonte)

    def ejecutar_analisis_completo(self):
        # 1. Paramétrico
        z_score, var_param_pct, var_param_mon = calcular_var_parametrico(
            self.mu_h, self.sigma_h, self.nivel_confianza, self.capital
        )

        # 2. Histórico
        rendimientos_h, alpha_perdida, percentil_hist, var_hist_pct, var_hist_mon = calcular_var_historico(
            self.rendimientos_portafolio, self.horizonte, self.nivel_confianza, self.capital
        )

        # 3. Monte Carlo
        sim_retornos_acum, percentil_mc, var_mc_pct, var_mc_mon = calcular_var_monte_carlo(
            self.mu_diaria, self.sigma_diaria, self.horizonte, self.n_simulaciones, alpha_perdida, self.capital
        )

        # 4. CVaR
        cvar_pct, cvar_mon = calcular_cvar(rendimientos_h, percentil_hist, var_hist_pct, self.capital)

        # 5. Normalidad
        _, p_value = test_normality(self.rendimientos_portafolio)

        return {
            "mu_h": self.mu_h,
            "sigma_h": self.sigma_h,
            "mu_diaria": self.mu_diaria,
            "sigma_diaria": self.sigma_diaria,
            "z_score": z_score,
            "var_param_pct": var_param_pct,
            "var_param_mon": var_param_mon,
            "p_value_shapiro": p_value,
            "rendimientos_h": rendimientos_h,
            "alpha_perdida": alpha_perdida,
            "percentil_hist": percentil_hist,
            "var_hist_pct": var_hist_pct,
            "var_hist_mon": var_hist_mon,
            "sim_retornos_acum": sim_retornos_acum,
            "percentil_mc": percentil_mc,
            "var_mc_pct": var_mc_pct,
            "var_mc_mon": var_mc_mon,
            "cvar_pct": cvar_pct,
            "cvar_mon": cvar_mon
        }