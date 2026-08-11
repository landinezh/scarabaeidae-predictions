# Datos de entrada

Los scripts de este repositorio esperan encontrar aquí dos archivos (no se
incluyen en el repositorio por defecto):

- **`matriz_distanciasRTA.csv`**: matriz cuadrada de distancias entre todas
  las moléculas del estudio (mismo orden de moléculas en filas y columnas).
  Se lee con separador decimal `,`; la primera columna se descarta porque
  corresponde a un índice/etiqueta de fila.

- **`Moleculas_RTA.csv`**: tabla con, como mínimo, las columnas:
  - `ID`: identificador de la molécula.
  - `Ruta`: clase real (p. ej. `RutaA`, `RutaB`, `RutaC`) o el valor
    `Desconocida` para las moléculas que se quieren predecir.

Ambos archivos deben usar el mismo orden y correspondencia de filas que la
matriz de distancias.

Por temas de privacidad de los datos del grupo de investigación, los
archivos originales no se publican aquí; el código se comparte para que
cualquiera pueda reproducir la metodología con su propia matriz de
distancias y su propio archivo de etiquetas.
