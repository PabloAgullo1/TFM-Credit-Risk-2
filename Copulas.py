import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

class Copula:
    """
    Clase base para modelar cópulas y generar tiempos de default dependientes.
    Esta clase NO debe usarse directamente, sino a través de una subclase como GaussianCopula.
    """

    def __init__(self, dim, marginal_distributions, seed=None):
        """
        Parámetros:
        - dim: número de entidades (dimensión del vector de cópula)
        - marginal_distributions: lista de funciones inversas de supervivencia (una por entidad)
        - seed: semilla para control de aleatoriedad
        """
        self.dim = dim
        self.marginal_distributions = marginal_distributions
        self.rng = np.random.default_rng(seed)

        # Atributos de resultados
        self.u_samples = None  # Matriz de variables uniformes simuladas [n_samples x dim]
        self.default_times = None  # Matriz de tiempos de default simulados [n_samples x dim]
        self.kendall_tau = None  # Matriz de correlación de Kendall
        self.spearman_rho = None  # Matriz de correlación de Spearman

    def generate_uniforms(self, n_samples):
        """Método abstracto: será implementado en subclases específicas."""
        raise NotImplementedError("Este método debe implementarse en una subclase.")

    def generate_default_times(self, n_samples):
        """
        Genera tiempos de default dependientes usando las distribuciones marginales
        y las uniformes simuladas a través de la cópula.
        """
        self.u_samples = self.generate_uniforms(n_samples)
        self.default_times = np.column_stack([
            inv_cdf(self.u_samples[:, i]) for i, inv_cdf in enumerate(self.marginal_distributions)
        ])
        self.kendall_tau = pd.DataFrame(self.default_times).corr(method='kendall')
        self.spearman_rho = pd.DataFrame(self.default_times).corr(method='spearman')
        return self.default_times

    def plot_default_times(self):
        """
        Representa gráficamente los tiempos de default emparejados (solo si dim=2).
        """
        if self.default_times is None:
            raise ValueError("Primero debe generar los tiempos de default.")

        if self.dim != 2:
            raise ValueError("La visualización solo está disponible para dimensión 2.")

        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=self.default_times[:, 0], y=self.default_times[:, 1], alpha=0.5)
        plt.xlabel("Default Time 1")
        plt.ylabel("Default Time 2")
        plt.title("Dispersion de Tiempos de Default")
        plt.grid(True)
        plt.show()

    def summary_metrics(self):
        """
        Muestra por pantalla las correlaciones de Kendall y Spearman con una interpretación.
        """
        if self.kendall_tau is None or self.spearman_rho is None:
            raise ValueError("Primero debe generar los tiempos de default.")

        # Solo mostramos los valores fuera de la diagonal
        kendall_val = self.kendall_tau.values[0, 1]
        spearman_val = self.spearman_rho.values[0, 1]

        def interpret(val):
            if val < 0.2:
                return "Dependencia muy débil"
            elif val < 0.4:
                return "Dependencia moderada"
            elif val < 0.7:
                return "Dependencia fuerte"
            else:
                return "Dependencia muy fuerte"

        print(f"Correlación de Kendall: {kendall_val:.3f} → {interpret(kendall_val)}")
        print(f"Correlación de Spearman: {spearman_val:.3f} → {interpret(spearman_val)}")



class GaussianCopula(Copula):
    """
    Clase que implementa la cópula Gaussiana para la generación de tiempos de default.
    """

    def __init__(self, rho, dim, marginal_distributions, seed=None):
        """
        Parámetros:
        - rho: correlación lineal entre entidades (valor entre 0 y 1)
        """
        super().__init__(dim, marginal_distributions, seed)
        self.rho = rho
        self.cov_matrix = rho * np.ones((dim, dim)) + (1 - rho) * np.eye(dim)

    def generate_uniforms(self, n_samples):
        """
        Genera muestras uniformes dependientes usando una cópula gaussiana.
        """
        norm_samples = self.rng.multivariate_normal(np.zeros(self.dim), self.cov_matrix, size=n_samples)
        return stats.norm.cdf(norm_samples)


class StudentTCopula(Copula):
    """
    Clase que implementa la cópula t-Student para la generación de tiempos de default.
    """

    def __init__(self, rho, df, dim, marginal_distributions, seed=None):
        """
        Parámetros:
        - rho: correlación lineal entre entidades (valor entre 0 y 1)
        - df: grados de libertad de la distribución t
        """
        super().__init__(dim, marginal_distributions, seed)
        self.rho = rho
        self.df = df
        self.cov_matrix = rho * np.ones((dim, dim)) + (1 - rho) * np.eye(dim)

    def generate_uniforms(self, n_samples):
        """
        Genera muestras uniformes dependientes usando una cópula t-Student.
        """
        z = self.rng.multivariate_normal(np.zeros(self.dim), self.cov_matrix, size=n_samples)
        chi2 = self.rng.chisquare(self.df, size=n_samples).reshape(-1, 1)
        t_samples = z / np.sqrt(chi2 / self.df)
        return stats.t.cdf(t_samples, df=self.df)

class ClaytonCopula(Copula):
    """
    Clase que implementa la cópula de Clayton para la generación de tiempos de default.
    Se basa en la construcción de Marshall-Olkin (ver libro, sección 2.5.3).
    """

    def __init__(self, theta, dim, marginal_distributions, seed=None):
        """
        Parámetros:
        - theta: parámetro de dependencia (> 0); mayor implica mayor dependencia en la cola inferior
        """
        super().__init__(dim, marginal_distributions, seed)
        if theta <= 0:
            raise ValueError("El parámetro theta debe ser mayor que 0.")
        self.theta = theta

    def generate_uniforms(self, n_samples):
        """
        Genera muestras uniformes dependientes usando una cópula de Clayton.
        Usa la representación de variables latentes (Marshall-Olkin).
        """
        V = self.rng.gamma(shape=1 / self.theta, scale=1.0, size=n_samples).reshape(-1, 1)
        E = self.rng.exponential(scale=1.0, size=(n_samples, self.dim))
        uniforms = (1 + E / V) ** (-1 / self.theta)
        return uniforms




