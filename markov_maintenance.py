"""
Simulación del ciclo de mantenimiento de una máquina usando cadenas de Markov.
Estados (índices 0..3):
 0: Operativa
 1: Mantenimiento preventivo
 2: Reparación
 3: Fuera de servicio

Requerimientos:
 - Simular 10 días empezando desde v0 (por ejemplo [1,0,0,0])
 - Calcular v_{n+1} = v_n * P
 - Mostrar tabla con pandas
 - Calcular estado estacionario π tal que πP = π, sum(π)=1
 - Imprimir día 5 y día 10
 - Verificar πP ≈ π
 - Graficar la evolución

Este script incluye un ejemplo de matriz de transición P y vector inicial v0.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# --------------------------------------------------
# Matriz de transición P dada en el enunciado
# Estados: [Operativa, Preventivo, Reparación, Fuera de servicio]
P = np.array([
    [0.8, 0.1, 0.1, 0.0],  # Desde Operativa
    [0.6, 0.3, 0.1, 0.0],  # Desde Preventivo
    [0.2, 0.3, 0.4, 0.1],  # Desde Reparación
    [0.0, 0.1, 0.4, 0.5],  # Desde Fuera de servicio
])

# Verificación rápida: cada fila debe sumar 1 (por definicion de matriz de transición por filas)
row_sums = P.sum(axis=1)
assert np.allclose(row_sums, 1), "Las filas de P deben sumar 1"

# Vector inicial (día 0): empezamos operativa
v0 = np.array([1.0, 0.0, 0.0, 0.0])

# Número de días a simular
n_days = 10

# Almacenar la evolución: incluimos el día 0
evolution = [v0]

# Simulación día a día: v_{n+1} = v_n * P
v = v0.copy()
for day in range(1, n_days + 1):
    v = v @ P  # multiplicación de fila-vectores por la matriz de transición
    evolution.append(v.copy())

# Convertir a DataFrame para mostrar claramente
days = list(range(0, n_days + 1))  # 0..10
columns = ["Operativa", "Preventivo", "Reparación", "Fuera de servicio"]
rows = [list(vec) for vec in evolution]

df = pd.DataFrame(rows, index=days, columns=columns)
df.index.name = 'Día'

# Imprimir la tabla completa (puede ser truncada si hay muchas filas)
print("Evolución de las probabilidades por día (columnas = estados):")
print(df)
print()

# Imprimir resultados específicos: día 5 y día 10
day5 = df.loc[5]
day10 = df.loc[10]
print(f"Probabilidades - Día 5:\n{day5}\n")
print(f"Probabilidades - Día 10:\n{day10}\n")

# --------------------------------------------------
# Cálculo del estado estacionario π: πP = π, sum(π)=1
# Podemos obtener π como autovector izquierdo de P asociado al autovalor 1.
# Equivalente: autovector derecho de P^T.

eigvals, eigvecs = np.linalg.eig(P.T)

# Buscar índice del autovalor más cercano a 1
idx = np.argmin(np.abs(eigvals - 1.0))
# Tomar parte real por si hay pequeños errores numéricos (comentario en ASCII-safe)
pi = eigvecs[:, idx].real

# Normalizar para que sume 1
pi = pi / pi.sum()

# A veces la normalización puede dar negativos minúsculos por error numérico; corregimos
pi = np.where(pi < 0, 0, pi)
pi = pi / pi.sum()

# Mostrar π
pi_series = pd.Series(pi, index=columns)
print("Estado estacionario π (probabilidades a largo plazo):")
print(pi_series)
print()

# Interpretación sencilla en salida: prob. de estar operativa a largo plazo
print(f"Probabilidad de estar operativa a largo plazo (π[Operativa]) = {pi_series['Operativa']:.4f}")
print()

# Verificar πP ≈ π
piP = pi @ P
residual = piP - pi
max_abs_residual = np.max(np.abs(residual))
print("Verificación de πP ≈ π:")
print(f"πP: {np.round(piP, 6)}")
print(f"π : {np.round(pi, 6)}")
print(f"Residuo máximo |πP - π| = {max_abs_residual:.6e}")
print()

# --------------------------------------------------
# Graficar la evolución de las probabilidades de cada estado
plt.figure(figsize=(10, 6))
for i, col in enumerate(columns):
    plt.plot(days, df[col], marker='o', label=col)

plt.title('Evolución de probabilidades por estado (días)')
plt.xlabel('Día')
plt.ylabel('Probabilidad')
plt.xticks(days)
plt.ylim(-0.02, 1.02)
plt.grid(alpha=0.3)
plt.legend()

# Guardar figura en el mismo directorio del script
output_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(output_dir, 'evolucion_estados.png')
plt.savefig(output_path, bbox_inches='tight')
plt.close()
print(f"Gráfico guardado en: {output_path}")

# Fin del script
print("Simulación completada.")
