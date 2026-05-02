# Práctica de discretización · Wine Quality (red)

Trabajo de Ciencia de Datos del MUIIA (UIMP). Estudio del efecto de tres
métodos de discretización (equal-width, equal-frequency, MDLP de Fayyad-Irani)
sobre cinco clasificadores supervisados (1-NN, 3-NN, J48, Naive Bayes, MLP),
estimado mediante 5-fold CV estratificada con preprocesamiento dentro del
bucle.

## Estructura

```
practica-discretizacion/
├── data/                 # winequality-red.csv (descargado de UCI)
├── figures/              # imágenes que se incrustan en el PDF
├── results/              # results.csv, avg_bins.csv
├── src/
│   ├── eda.py            # análisis exploratorio (figuras EDA)
│   ├── mdlp.py           # discretizador supervisado Fayyad-Irani
│   ├── experiments.py    # 5-fold CV con todas las combinaciones
│   ├── plots.py          # gráficas de resultados
│   └── build_pdf.py      # generación del informe PDF
├── environment.yml       # entorno conda
├── requirements.txt      # dependencias pip
└── informe_discretizacion_wine_red.pdf
```

## Reproducir

```bash
conda env create -f environment.yml
conda activate muiia-discretizacion

python src/eda.py
python src/experiments.py
python src/plots.py
python src/build_pdf.py
```

El PDF de entrega queda en la raíz como `informe_discretizacion_wine_red.pdf`.

## Notas

- La semilla está fijada a 42 en todo el proceso para reproducibilidad.
- El MDLP está implementado a mano (`src/mdlp.py`) como `BaseEstimator +
  TransformerMixin` para integrarse con `Pipeline` y respetar la separación
  train/test dentro de cada fold.
- Naive Bayes se usa Gaussiano sobre datos continuos y Categórico sobre
  datos discretizados; la elección se justifica en el informe.
