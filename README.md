# Código: clasificación de rutas biosintéticas (KNN y Nearest Medoid)

Este código hizo parte de un trabajo realizado con el **Grupo de Química
Teórica de la Universidad Nacional de Colombia (GQT - UNAL, 2026-1)**, en el
que se evaluó la capacidad de dos métodos de clasificación —
**K-Nearest Neighbors (KNN)** y **Nearest Centroid/Medoid**— para predecir
la ruta biosintética de un conjunto de moléculas, a partir de una matriz de
distancias precomputada entre ellas.

Los resultados y visualizaciones finales de este trabajo están publicados
en: <https://landinezh.github.io/scarabaeidae-predictions/>

Este código se comparte de forma abierta para que cualquier persona pueda
reutilizarlo, adaptarlo o reproducir la metodología con sus propios datos.

## ¿Qué hace cada método?

- **`knn_classification.py`** — K-Nearest Neighbors: clasifica cada
  molécula nueva según la clase mayoritaria entre sus *k* vecinos más
  cercanos (aquí se usa `metric='precomputed'` porque se parte de una
  matriz de distancias y no de coordenadas). Se evaluó un barrido de
  varios valores de *k* y se seleccionó *k=1* para el modelo final.

- **`nearest_centroid_medoid.py`** — Nearest Medoid: variante del
  clasificador de centroide más cercano que funciona con distancias en
  lugar de coordenadas. Para cada clase se identifica su *medoide* (la
  molécula real que minimiza la suma de distancias hacia las demás
  moléculas de su misma clase) y cada muestra nueva se asigna a la clase
  de su medoide más cercano.

Ambos scripts:

1. Cargan la matriz de distancias y las etiquetas de ruta.
2. Separan las moléculas de ruta conocida (para entrenar/validar) de las
   moléculas `Desconocida` (las que se quieren predecir).
3. Entrenan el modelo con las moléculas conocidas.
4. Predicen la ruta de las moléculas desconocidas y guardan las
   predicciones y probabilidades en CSV.
5. Evalúan el modelo con una matriz de confusión y un reporte de
   clasificación, tanto sobre todas las moléculas conocidas como sobre una
   partición de prueba (70 % entrenamiento / 30 % prueba).

## Cómo usarlo

1. Clona el repositorio e instala las dependencias:

   ```bash
   git clone https://github.com/landinezh/scarabaeidae-predictions.git
   cd scarabaeidae-predictions/code
   pip install -r requirements.txt
   ```

2. Coloca tus datos en la carpeta `data/` siguiendo el formato descrito en
   [`data/README.md`](data/README.md).

3. Ejecuta el algoritmo que quieras:

   ```bash
   python knn_classification.py --data-dir data --out-dir resultados
   python nearest_centroid_medoid.py --data-dir data --out-dir resultados
   ```

   Ambos scripts imprimen los reportes de clasificación en consola y
   guardan en `resultados/` las predicciones (CSV), las probabilidades
   (CSV) y las matrices de confusión (PNG).

## Notas

- Los datos originales de las moléculas del estudio no se incluyen en este
  repositorio (ver `data/README.md`).
- El código fue desarrollado inicialmente en cuadernos de Google Colab con
  apoyo de asistencia de IA, y luego reorganizado y comentado en scripts
  independientes para facilitar su reutilización.

## Licencia

Este código se publica bajo licencia MIT (ver [`LICENSE`](../LICENSE)):
cualquiera puede usarlo, copiarlo, modificarlo y redistribuirlo libremente.
