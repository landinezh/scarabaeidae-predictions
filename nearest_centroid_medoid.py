"""
nearest_centroid_medoid.py
============================

Clasificacion de moleculas (Scarabaeidae) por ruta biosintetica usando
un clasificador de "medoide mas cercano" (Nearest Medoid), una variante
del clasificador de centroide mas cercano (Nearest Centroid) que funciona
directamente sobre una matriz de distancias precomputada.

Contexto
--------
Este script hace parte de un trabajo desarrollado con el Grupo de Química
Teórica de la Universidad Nacional de Colombia (GQT - UNAL, 2026-1), cuyo
objetivo fue evaluar la capacidad de distintos metodos de clasificacion
(KNN y Nearest Centroid/Medoid) para predecir la ruta biosintetica de
moleculas a partir de una matriz de distancias entre ellas.

Por que "medoide" y no "centroide" clasico
-------------------------------------------
El clasificador de centroide clasico (sklearn.neighbors.NearestCentroid)
necesita coordenadas para poder promediarlas y calcular un centroide.
Aqui solo se cuenta con una matriz de distancias par-a-par entre
moleculas (no con coordenadas), asi que en vez de promediar se elige,
para cada clase, la molecula real que minimiza la suma de distancias a
las demas moleculas de su misma clase (su "medoide"). Cada muestra nueva
se asigna a la clase de su medoide mas cercano.

Entradas esperadas (carpeta ./data, ver data/README.md)
---------------------------------------------------------
- matriz_distanciasRTA.csv : matriz cuadrada de distancias entre todas las
  moleculas (mismo orden en filas y columnas).
- Moleculas_RTA.csv : tabla con columnas 'ID' y 'Ruta' (clase real o
  'Desconocida' para las moleculas a predecir).

Salidas
-------
- predicciones_medoid.csv : ruta predicha para cada molecula 'Desconocida'.
- probabilidades_medoid.csv : probabilidad (basada en similitud 1/(1+d))
  de pertenencia a cada clase.
- Graficos de matriz de confusion y reportes de clasificacion (modelo
  completo y particion de prueba 70/30).

Uso
---
    python nearest_centroid_medoid.py --data-dir ./data --out-dir ./resultados

Requisitos: ver requirements.txt (pandas, numpy, scikit-learn, matplotlib,
seaborn).
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


def cargar_datos(data_dir: str):
    """Carga la matriz de distancias y las etiquetas de ruta."""
    matriz_dist = pd.read_csv(
        os.path.join(data_dir, "matriz_distanciasRTA.csv"), decimal=","
    )
    matriz_dist = matriz_dist.iloc[:, 1:]  # se descarta la primera columna (indice)

    for columna in matriz_dist.columns:
        matriz_dist[columna] = matriz_dist[columna].astype(float)

    rutas = pd.read_csv(os.path.join(data_dir, "Moleculas_RTA.csv"), sep=";")

    return matriz_dist, rutas


def fit_nearest_medoid(dist_matrix_np: np.ndarray, y_np: np.ndarray) -> dict:
    """Calcula el medoide de cada clase.

    Para cada clase, el medoide es la muestra de esa clase cuya suma de
    distancias hacia las demas muestras de la misma clase es minima
    (equivalente a "el punto mas central" del grupo, pero usando solo
    distancias, sin necesidad de coordenadas para promediar).

    Devuelve un diccionario {clase: indice_posicional_del_medoide}.
    """
    classes = np.unique(y_np)
    medoids_indices_pos = {}

    for c in classes:
        # indices POSICIONALES (0..n-1) de las moleculas de la clase c
        indices_c_pos = np.where(y_np == c)[0]

        # sub-matriz de distancias solo entre moleculas de esta clase
        sub_dist_mat = dist_matrix_np[np.ix_(indices_c_pos, indices_c_pos)]

        # suma de distancias de cada molecula hacia las demas de su clase
        sum_distances = np.sum(sub_dist_mat, axis=1)

        # el medoide es quien minimiza esa suma
        best_local_idx_pos = np.argmin(sum_distances)
        medoids_indices_pos[c] = indices_c_pos[best_local_idx_pos]

    return medoids_indices_pos


def predict_nearest_medoid(
    dist_matrix_test_np: np.ndarray,
    medoids_indices_pos: dict,
    return_probabilities: bool = False,
):
    """Predice la clase de cada muestra nueva segun su medoide mas cercano.

    dist_matrix_test_np: matriz [muestras_nuevas x muestras_de_entrenamiento].
    Si return_probabilities=True, en vez de la clase devuelve una
    probabilidad por clase, obtenida al convertir distancia en similitud
    (1 / (1 + distancia)) y normalizar para que cada fila sume 1.
    """
    class_labels = sorted(medoids_indices_pos.keys())
    medoid_cols_pos = [medoids_indices_pos[c] for c in class_labels]

    # solo se necesitan las columnas correspondientes a los medoides
    distances_to_medoids = dist_matrix_test_np[:, medoid_cols_pos]

    if return_probabilities:
        similarities = 1 / (1 + distances_to_medoids)
        probabilities = similarities / np.sum(similarities, axis=1, keepdims=True)
        return probabilities

    pred_indices = np.argmin(distances_to_medoids, axis=1)
    return np.array([class_labels[i] for i in pred_indices])


def graficar_matriz_confusion(y_true, y_pred, labels, titulo, out_path=None):
    etiquetas_mostrar = [f"R{i+1}" for i in range(len(labels))]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=etiquetas_mostrar)
    disp.plot(cmap=plt.cm.Blues)
    plt.title(titulo)
    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Clasificacion Nearest Medoid de rutas biosinteticas")
    parser.add_argument("--data-dir", default="data", help="Carpeta con los CSV de entrada")
    parser.add_argument("--out-dir", default="resultados", help="Carpeta donde guardar resultados")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Cargar datos
    matriz_dist, rutas = cargar_datos(args.data_dir)

    # 2. Separar moleculas de ruta conocida vs. desconocida
    rutas_desconocidas = rutas[rutas["Ruta"] == "Desconocida"]
    rutas_conocidas = rutas[rutas["Ruta"] != "Desconocida"]
    indices_desconocidas = rutas_desconocidas.index
    indices_conocidas = rutas_conocidas.index
    y_known = rutas_conocidas["Ruta"]

    # y_train_np se reindexa a 0..n-1 para que np.where en fit_nearest_medoid
    # devuelva posiciones consistentes con la sub-matriz D_train_np
    y_train_np = y_known.reset_index(drop=True).values

    D_train_np = matriz_dist.iloc[indices_conocidas, indices_conocidas].values
    D_test_vs_train_np = matriz_dist.iloc[indices_desconocidas, indices_conocidas].values

    # 3. Ajustar medoides con las moleculas conocidas y predecir las
    #    'Desconocida'
    medoides_pos = fit_nearest_medoid(D_train_np, y_train_np)
    y_pred_medoid = predict_nearest_medoid(D_test_vs_train_np, medoides_pos)
    probabilidades_medoid = predict_nearest_medoid(
        D_test_vs_train_np, medoides_pos, return_probabilities=True
    )

    class_labels_sorted = sorted(medoides_pos.keys())

    predicciones_df = pd.DataFrame(
        {"ID": rutas_desconocidas["ID"].values, "Ruta_Predicha": y_pred_medoid}
    )
    probabilidades_df = pd.DataFrame(
        probabilidades_medoid, columns=[f"Prob_{label}" for label in class_labels_sorted]
    )
    probabilidades_df["ID"] = rutas_desconocidas["ID"].values

    predicciones_df.to_csv(os.path.join(args.out_dir, "predicciones_medoid.csv"), index=False)
    probabilidades_df.to_csv(os.path.join(args.out_dir, "probabilidades_medoid.csv"), index=False)

    print("Predicciones para las moleculas 'Desconocida' (Nearest Medoid):")
    print(predicciones_df)

    conteo = pd.Series(y_pred_medoid).value_counts()
    print("\nDistribucion de rutas predichas:")
    print(conteo)
    print("\nDistribucion porcentual:")
    print(conteo / len(y_pred_medoid) * 100)

    # 4. Evaluacion sobre las moleculas conocidas (autoconsistencia del
    #    modelo con los medoides calculados)
    y_pred_known = predict_nearest_medoid(D_train_np, medoides_pos)
    print("\nReporte de clasificacion (moleculas conocidas):")
    print(classification_report(y_train_np, y_pred_known, labels=class_labels_sorted, zero_division=0))
    graficar_matriz_confusion(
        y_train_np,
        y_pred_known,
        class_labels_sorted,
        "Matriz de confusion - rutas conocidas (Nearest Medoid)",
        os.path.join(args.out_dir, "matriz_confusion_medoid_completo.png"),
    )

    # 5. Evaluacion honesta con particion 70/30 (el modelo se reentrena
    #    solo con el 70% de entrenamiento y se prueba con el 30% restante)
    indices_train_split, indices_test_split, y_train_split, y_test_split = train_test_split(
        indices_conocidas, y_known, test_size=0.3, random_state=42, stratify=y_known
    )
    y_train_split_np = y_train_split.reset_index(drop=True).values
    y_test_split_np = y_test_split.reset_index(drop=True).values

    D_train_split_np = matriz_dist.iloc[indices_train_split, indices_train_split].values
    D_test_split_vs_train_split_np = matriz_dist.iloc[indices_test_split, indices_train_split].values

    medoides_pos_split = fit_nearest_medoid(D_train_split_np, y_train_split_np)
    y_pred_split = predict_nearest_medoid(D_test_split_vs_train_split_np, medoides_pos_split)

    print("\nReporte de clasificacion (conjunto de prueba 30%):")
    print(classification_report(y_test_split_np, y_pred_split, labels=class_labels_sorted, zero_division=0))
    graficar_matriz_confusion(
        y_test_split_np,
        y_pred_split,
        class_labels_sorted,
        "Matriz de confusion - conjunto de prueba (Nearest Medoid)",
        os.path.join(args.out_dir, "matriz_confusion_medoid_test.png"),
    )

    # 6. Grafico de barras con la distribucion de rutas predichas
    plt.figure(figsize=(8, 6))
    sns.barplot(x=conteo.index, y=conteo.values, hue=conteo.index, palette="viridis", legend=False)
    plt.title("Distribucion de rutas predichas para moleculas desconocidas (Nearest Medoid)")
    plt.xlabel("Ruta predicha")
    plt.ylabel("Numero de muestras")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.savefig(os.path.join(args.out_dir, "distribucion_predicciones_medoid.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nListo. Resultados guardados en: {args.out_dir}")


if __name__ == "__main__":
    main()
