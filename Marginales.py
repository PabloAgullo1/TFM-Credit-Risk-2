import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# En primer lugar creamos una clase para analizar las distribuciones marginales
class MarginalAnalysis:
    """
    Clase para analizar visual y estadísticamente una lista de distribuciones marginales
    antes de usarlas en una cópula.
    """

    def __init__(self, marginals, names=None):
        """
        marginals: lista de objetos InverseSurvival
        names: lista opcional de nombres para cada entidad
        """
        self.marginals = marginals
        self.names = names or [f"Entidad {i+1}" for i in range(len(marginals))]

    def analyze(self, u=np.linspace(0.001, 0.999, 1000)):
        """
        Calcula y representa las funciones inversas de supervivencia.
        También calcula métricas como media, mediana, desviación típica.
        """

        plt.figure(figsize=(10, 6))
        stats_summary = []

        for i, (f_inv, name) in enumerate(zip(self.marginals, self.names)):
            samples = f_inv(u)
            plt.plot(u, samples, label=name)
            stats_summary.append({
                "Entidad": name,
                "Media (estimada)": np.mean(samples),
                "Mediana": np.median(samples),
                "Desviación típica": np.std(samples),
                "Mínimo": np.min(samples),
                "Máximo": np.max(samples)
            })

        plt.title("Funciones inversas de supervivencia (F⁻¹(u))")
        plt.xlabel("u (cuantil)")
        plt.ylabel("Tiempo de Default simulado")
        plt.legend()
        plt.grid(True)
        plt.show()

        return pd.DataFrame(stats_summary)


# Clase para crear funciones inversas de la supervivencia a partir de scipy.stats
class InverseSurvival:
    """
    Clase para calcular la inversa de la función de supervivencia F^{-1}(u) = quantile(1 - u)
    para cualquier distribución incluida en scipy.stats.

    Parámetros:
    - dist_name: nombre de la distribución en scipy.stats (e.g. 'expon', 'gamma', 'weibull_min')
    - **params: parámetros de la distribución (e.g. scale=..., loc=..., a=...)
    """

    def __init__(self, dist_name, **params):
        self.dist_name = dist_name
        self.params = params
        self.dist = getattr(stats, dist_name)(**params)

    def __call__(self, u):
        """
        Devuelve F^{-1}(u) = PPF(1 - u), es decir, el tiempo de default asociado al percentil 1 - u.
        """
        return self.dist.ppf(1 - u)


# Función para generar una lista de distribuciones marginales
def create_marginals(specs):
    """
    Crea una lista de objetos InverseSurvival a partir de una lista de tuplas con nombre de distribución y parámetros.

    specs: lista de tuplas (nombre_distribución, dict_de_parametros)

    Ejemplo:
    specs = [
        ('expon', {'scale': 1/0.02}),
        ('weibull_min', {'c': 1.5, 'scale': 10})
    ]
    """
    return [InverseSurvival(name, **params) for name, params in specs]