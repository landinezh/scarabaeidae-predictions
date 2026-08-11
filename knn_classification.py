"""
knn_classification.py
======================

Clasificación de moleculas (Scarabaeidae) por ruta biosintetica usando
K-Nearest Neighbors (KNN) sobre una matriz de distancias precomputada.

Contexto
--------
Este script hace parte de un trabajo desarrollado con el Grupo de Química
Teórica de la Universidad Nacional de Colombia (GQT - UNAL, 2026-1), cuyo
objetivo fue evaluar la capacidad de distintos metodos de clasificacion
(KNN y Nearest Centroid/Medoid) para predecir la ruta biosintetica de
moleculas a partir de una matriz de distancias entre ellas.

Entradas esperadas (carpeta ./data, ver data/README.md)
---------------------------------------------------------
- matriz_distanciasRTA.csv : matriz cuadrada de distancias entre todas las
  moleculas (filas y columnas en el mismo orden). Se asume separador
  decimal ',' y primera columna como indice/etiqueta de fila (se descarta).
- Moleculas_RTA.csv : tabla con al menos las columnas 'ID' y 'Ruta'.
  'Ruta' contiene la clase real (p. ej. 'RutaA', 'RutaB', 'RutaC') o el
  valor 'Desconocida' para las moleculas que se quieren predecir.

Salidas
-------
- predicciones_knn.csv : ruta predicha para cada molecula 'Desconocida'.
- probabilidades_knn.csv : probabilidad de pertenencia a cada clase.
- Graficos de matriz de confusion y reportes de clasificacion impresos
  en consola (entrenamiento completo y particion de prueba 70/30).

Uso
---
    python knn_classification.py --data-dir ./data --out-dir ./resultados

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
from sklearn.neighbors import KNeighborsClassifier


def cargar_datos(data_dir: str):
    """Carga la matriz de distancias y las etiquetas de ruta.

    La matriz de distancias se guarda originalmente con decimales en
    formato coma (',') y con una primera columna de indices que no se usa
    como dato, por eso se descarta con iloc[:, 1:].
    """
    matriz_dist = pd.read_csv(
        os.path.join(data_dir, "matriz_distanciasRTA.csv"), decimal=","
    )
    matriz_dist = matriz_dist.iloc[:, 1:]  # se descarta la primera columna (indice)

    # Todas las columnas deben quedar como float para poder operarlas
    for columna in matriz_dist.columns:
        matriz_dist[columna] = matriz_dist[columna].astype(float)

    rutas = pd.read_csv(os.path.join(data_dir, "Moleculas_RTA.csv"), sep=";")

    return matriz_dist, rutas


def separar_conocidas_desconocidas(matriz_dist: pd.DataFrame, rutas: pd.DataFrame):
    """Separa las moleculas con ruta conocida (para entrenar/validar) de
    las moleculas 'Desconocida' (las que realmente se quieren predecir).
    """
    rutas_desconocidas = rutas[rutas["Ruta"] == "Desconocida"]
    rutas_conocidas = rutas[rutas["Ruta"] != "Desconocida"]

    indices_desconocidas = rutas_desconocidas.index
    indices_conocidas = rutas_conocidas.index

    y_known = rutas_conocidas["Ruta"]
    # Sub-matriz de distancias entre moleculas conocidas (para entrenar)
    X_known = matriz_dist.loc[indices_conocidas, matriz_dist.columns[indices_conocidas]]

    return rutas_desconocidas, indices_desconocidas, indices_conocidas, y_known, X_known


def entrenar_knn_final(X_known: pd.DataFrame, y_known: pd.Series, k: int = 1):
    """Entrena el modelo KNN definitivo (metric='precomputed' porque ya
    se le entrega una matriz de distancias, no coordenadas) usando el
    100% de las moleculas con ruta conocida.
    """
    modelo = KNeighborsClassifier(n_neighbors=k, metric="precomputed")
    modelo.fit(X_known.values, y_known)
    return modelo


def predecir_desconocidas(
    modelo: KNeighborsClassifier,
    matriz_dist: pd.DataFrame,
    indices_desconocidas,
    indices_conocidas,
    rutas_desconocidas: pd.DataFrame,
):
    """Predice la ruta de las moleculas 'Desconocida'.

    Para un modelo KNN con metric='precomputed', las filas nuevas a
    predecir deben ser un bloque de distancias [muestras_nuevas x
    muestras_de_entrenamiento].
    """
    X_desconocida_a_conocida = matriz_dist.loc[
        indices_desconocidas, matriz_dist.columns[indices_conocidas]
    ].values

    predicciones = modelo.predict(X_desconocida_a_conocida)
    probabilidades = modelo.predict_proba(X_desconocida_a_conocida)

    predicciones_df = pd.DataFrame(
        {"ID": rutas_desconocidas["ID"], "Ruta_Predicha": predicciones}
    )

    probabilidades_df = pd.DataFrame(
        probabilidades,
        columns=[f"Prob_{c}" for c in modelo.classes_],
        index=rutas_desconocidas["ID"],
    )

    return predicciones_df, probabilidades_df


def evaluar_barrido_de_k(X_train, y_train, X_test, y_test, k_values=range(1, 10)):
    """Compara el desempeno (accuracy) en train y test para varios
    valores de k, util para justificar por que se eligio k=1.
    """
    train_scores, test_scores = [], []
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k, metric="precomputed")
        knn.fit(X_train.values, y_train)
        train_scores.append(knn.score(X_train.values, y_train))
        test_scores.append(knn.score(X_test.values, y_test))
    return list(k_values), train_scores, test_scores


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
    parser = argparse.ArgumentParser(description="Clasificacion KNN de rutas biosinteticas")
    parser.add_argument("--data-dir", default="data", help="Carpeta con los CSV de entrada")
    parser.add_argument("--out-dir", default="resultados", help="Carpeta donde guardar resultados")
    parser.add_argument("--k", type=int, default=1, help="Numero de vecinos (por defecto 1)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Cargar datos
    matriz_dist, rutas = cargar_datos(args.data_dir)

    # 2. Separar moleculas de ruta conocida vs. desconocida
    (
        rutas_desconocidas,
        indices_desconocidas,
        indices_conocidas,
        y_known,
        X_known,
    ) = separar_conocidas_desconocidas(matriz_dist, rutas)

    # 3. Particion 70/30 de las moleculas conocidas, para poder validar el
    #    modelo con datos que no vio durante el entrenamiento
    indices_known_array = np.array(indices_conocidas)
    idx_train, idx_test, y_train, y_test = train_test_split(
        indices_known_array, y_known, test_size=0.3, random_state=42, stratify=y_known
    )
    X_train = matriz_dist.loc[idx_train, matriz_dist.columns[idx_train]]
    X_test = matriz_dist.loc[idx_test, matriz_dist.columns[idx_train]]

    # 4. Modelo final (k=1) entrenado con TODAS las moleculas conocidas,
    #    el que se usa para predecir las 'Desconocida'
    modelo_final = entrenar_knn_final(X_known, y_known, k=args.k)
    predicciones_df, probabilidades_df = predecir_desconocidas(
        modelo_final, matriz_dist, indices_desconocidas, indices_conocidas, rutas_desconocidas
    )

    predicciones_df.to_csv(os.path.join(args.out_dir, "predicciones_knn.csv"), index=False)
    probabilidades_df.to_csv(os.path.join(args.out_dir, "probabilidades_knn.csv"))

    print("Predicciones para las moleculas 'Desconocida':")
    print(predicciones_df)
    print("\nDistribucion de rutas predichas:")
    print(predicciones_df["Ruta_Predicha"].value_counts())

    # 5. Barrido de k para ver como cambia el accuracy en train/test
    k_values, train_scores, test_scores = evaluar_barrido_de_k(X_train, y_train, X_test, y_test)
    print("\nAccuracy por valor de k (train / test):")
    for k, tr, te in zip(k_values, train_scores, test_scores):
        print(f"  k={k}: train={tr:.3f}  test={te:.3f}")

    # 6. Evaluacion sobre TODAS las moleculas conocidas (autoconsistencia
    #    del modelo final, k=1)
    y_pred_full = modelo_final.predict(X_known.values)
    print("\nReporte de clasificacion (moleculas conocidas, modelo completo):")
    print(classification_report(y_known, y_pred_full, labels=y_known.unique(), zero_division=0))
    graficar_matriz_confusion(
        y_known,
        y_pred_full,
        sorted(y_known.unique()),
        "Matriz de confusion - rutas conocidas (k=1)",
        os.path.join(args.out_dir, "matriz_confusion_knn_completo.png"),
    )

    # 7. Evaluacion honesta sobre el 30% de prueba que el modelo no vio
    modelo_test = entrenar_knn_final(X_train, y_train, k=args.k)
    y_pred_test = modelo_test.predict(X_test.values)
    print("\nReporte de clasificacion (conjunto de prueba 30%):")
    print(classification_report(y_test, y_pred_test, labels=y_known.unique(), zero_division=0))
    graficar_matriz_confusion(
        y_test,
        y_pred_test,
        sorted(y_known.unique()),
        "Matriz de confusion - conjunto de prueba (k=1)",
        os.path.join(args.out_dir, "matriz_confusion_knn_test.png"),
    )

    # 8. Grafico de barras con la distribucion de rutas predichas
    plt.figure(figsize=(8, 6))
    conteo = predicciones_df["Ruta_Predicha"].value_counts()
    sns.barplot(x=conteo.index, y=conteo.values, hue=conteo.index, palette="viridis", legend=False)
    plt.title("Distribucion de rutas predichas para moleculas desconocidas (KNN)")
    plt.xlabel("Ruta predicha")
    plt.ylabel("Numero de muestras")
    plt.savefig(os.path.join(args.out_dir, "distribucion_predicciones_knn.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nListo. Resultados guardados en: {args.out_dir}")


if __name__ == "__main__":
    main()
