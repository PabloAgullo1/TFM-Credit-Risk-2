import Copulas as cp
import Marginales as mg
# Prueba de la implementación de la cópula gaussiana con dos distribuciones marginales exponenciales inversas
# Con medias 0.02 y 0.05, y una correlación de 0.3. Generado 1000 simulaciones para 2 entidades.

specs = [
    ('expon', {'scale': 1/0.02}),         # Tasa lambda = 0.02
    ('weibull_min', {'c': 1.5, 'scale': 8})  # Weibull con forma=1.5 y escala=8
]

marginals_general = mg.create_marginals(specs)

# Análisis de las distribuciones marginales actuales
analisis = mg.MarginalAnalysis(marginals=marginals_general, names=["Exponencial (λ=0.02)", "Weibull (1.5, 8)"])
resumen_marginales = analisis.analyze()
print(resumen_marginales)


# Prueba con la misma estructura marginal
clayton = cp.ClaytonCopula(theta=2.0, dim=2, marginal_distributions=marginals_general, seed=123)
default_times_clayton = clayton.generate_default_times(n_samples=1000)
clayton.plot_default_times()
clayton.summary_metrics()

