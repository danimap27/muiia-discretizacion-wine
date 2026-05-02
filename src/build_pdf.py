"""
Genera el PDF de entrega del trabajo.

La idea no es producir un documento estilo notebook con cien celdas, sino un
informe corto y bien escrito que cubra los apartados que pide la consigna:
EDA, descripción de los algoritmos, tabla de resultados y análisis.

Uso reportlab por ser ligero y deja un PDF nativo (no escaneado de figuras).
Las imágenes que genera matplotlib se incrustan a tamaño legible.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG = ROOT / "figures"
OUT_PDF = ROOT / "informe_discretizacion_wine_red.pdf"


def styles():
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "body",
        parent=base["BodyText"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    )
    h1 = ParagraphStyle(
        "h1",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        spaceBefore=4,
        spaceAfter=10,
        textColor=colors.HexColor("#1f1f1f"),
    )
    h2 = ParagraphStyle(
        "h2",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=16,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#3a3a3a"),
    )
    caption = ParagraphStyle(
        "caption",
        parent=base["BodyText"],
        fontName="Helvetica-Oblique",
        fontSize=9,
        leading=11,
        alignment=1,
        textColor=colors.HexColor("#555555"),
        spaceAfter=12,
    )
    title = ParagraphStyle(
        "title",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        spaceAfter=6,
    )
    sub = ParagraphStyle(
        "sub",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=14,
        spaceAfter=3,
    )
    return body, h1, h2, caption, title, sub


def fig_block(path: Path, caption_text: str, body_style, caption_style, width=15.5):
    img = Image(str(path))
    iw, ih = img.imageWidth, img.imageHeight
    target_w = width * cm
    target_h = ih * (target_w / iw)
    img.drawWidth, img.drawHeight = target_w, target_h
    return [img, Paragraph(caption_text, caption_style)]


def results_table(df: pd.DataFrame):
    """Construye la tabla principal de resultados."""
    df = df.copy()
    df["Accuracy"] = df.apply(
        lambda r: f"{r.accuracy_mean:.3f} ± {r.accuracy_std:.3f}", axis=1
    )
    df["F1 macro"] = df.apply(lambda r: f"{r.f1_mean:.3f} ± {r.f1_std:.3f}", axis=1)
    df["Kappa"] = df.apply(lambda r: f"{r.kappa_mean:.3f} ± {r.kappa_std:.3f}", axis=1)
    table_df = df[
        ["preprocesamiento", "clasificador", "Accuracy", "F1 macro", "Kappa"]
    ].rename(columns={"preprocesamiento": "Preprocesamiento", "clasificador": "Clasificador"})

    data = [list(table_df.columns)] + table_df.values.tolist()
    tbl = Table(data, colWidths=[5.2 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm], repeatRows=1)
    style = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3a3a3a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
            ("TOPPADDING", (0, 0), (-1, 0), 6),
            ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ]
    )
    # Separador entre bloques de preprocesamiento.
    prev = None
    for i, row in enumerate(table_df.values, start=1):
        if prev is not None and row[0] != prev:
            style.add("LINEABOVE", (0, i), (-1, i), 0.6, colors.HexColor("#888888"))
        prev = row[0]
    tbl.setStyle(style)
    return tbl


def summary_table(stats: pd.DataFrame):
    df = stats.reset_index().rename(columns={"index": "Variable"})
    df = df.round(3)
    data = [list(df.columns)] + df.values.tolist()
    tbl = Table(data, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3a3a3a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
            ]
        )
    )
    return tbl


def build():
    body, h1, h2, caption, title, sub = styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="Efecto de la discretización en el dataset Wine Quality (red)",
    )

    story = []

    story.append(Paragraph("Efecto de la discretización en clasificadores supervisados", title))
    story.append(
        Paragraph(
            "Trabajo de Ciencia de Datos · MUIIA · UIMP · Daniel Martín Pérez · "
            f"{date.today().strftime('%d de %B de %Y')}",
            sub,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Planteamiento", h1))
    story.append(
        Paragraph(
            "El objetivo del trabajo es estudiar, sobre el dataset <i>Wine Quality (red)</i> "
            "del repositorio UCI, cómo afecta la discretización de las variables continuas al "
            "rendimiento de cinco clasificadores supervisados habituales: 1-NN, 3-NN, J48 (C4.5), "
            "Naive Bayes y un perceptrón multicapa. La estimación se hace siempre con validación "
            "cruzada estratificada de cinco particiones, y todo el preprocesamiento "
            "(incluida la discretización) se aplica dentro del bucle de CV para evitar fugas de "
            "información del conjunto de test al de entrenamiento.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Para que la comparación sea informativa se incluye una condición de referencia "
            "<b>sin discretización</b> y tres métodos de discretización: dos no supervisados "
            "(equal-width y equal-frequency, con cuatro intervalos cada uno) y uno supervisado "
            "(MDLP de Fayyad-Irani). El interés está en ver no sólo qué método funciona mejor "
            "en términos absolutos, sino qué <i>combinaciones</i> discretizador-clasificador se "
            "benefician o se ven perjudicadas, y por qué.",
            body,
        )
    )

    # 2. EDA
    story.append(Paragraph("2. Análisis exploratorio", h1))
    story.append(
        Paragraph(
            "El dataset contiene 1.599 muestras de vino tinto portugués (variedad Vinho Verde) "
            "descritas mediante 11 atributos fisicoquímicos continuos: acidez fija y volátil, "
            "ácido cítrico, azúcar residual, cloruros, dióxido de azufre libre y total, densidad, "
            "pH, sulfatos y porcentaje de alcohol. La variable objetivo, <i>quality</i>, es una "
            "puntuación entera entre 0 y 10 asignada por catadores; en la práctica sólo aparecen "
            "los valores 3 a 8.",
            body,
        )
    )
    story.append(
        Paragraph(
            "La distribución de la variable objetivo está claramente desequilibrada: las clases "
            "centrales (5 y 6) acumulan más del 80 % de las muestras, mientras que los extremos "
            "(3 y 8) apenas tienen unas decenas de ejemplos cada uno. Este desbalance condiciona "
            "todo el resto del análisis y justifica reportar, además de la accuracy, métricas "
            "como F1-macro y el coeficiente kappa de Cohen, que penalizan las predicciones triviales.",
            body,
        )
    )
    story.extend(
        fig_block(
            FIG / "target_distribution.png",
            "Figura 1. Distribución de la variable objetivo. La clase 5 es mayoritaria, los extremos están infrarrepresentados.",
            body,
            caption,
            width=12,
        )
    )
    story.append(
        Paragraph(
            "Las once variables predictoras presentan rangos y formas muy diferentes. Algunas "
            "como la <i>residual sugar</i>, los <i>chlorides</i> o los <i>sulphates</i> tienen "
            "asimetrías fuertes (skew &gt; 2) y colas largas con valores aislados que se "
            "comportan como atípicos. Otras, como el pH o la densidad, son razonablemente "
            "simétricas. Esta heterogeneidad es relevante para la discretización: los métodos "
            "no supervisados se ven especialmente afectados por las colas, mientras que los "
            "supervisados utilizan la etiqueta para ignorarlas si no aportan información.",
            body,
        )
    )
    story.extend(
        fig_block(
            FIG / "histograms.png",
            "Figura 2. Histogramas de las once variables predictoras. Varias variables exhiben colas largas y asimetría positiva.",
            body,
            caption,
            width=15.5,
        )
    )
    story.append(
        Paragraph(
            "El análisis de correlaciones (Figura 3) muestra dependencias intuitivas: "
            "<i>fixed acidity</i> está muy correlacionada con la densidad (r ≈ 0,67) y con el "
            "<i>citric acid</i>, mientras que el <i>alcohol</i> es la variable individual con "
            "mayor correlación lineal con la calidad (r ≈ 0,48). Ese papel del alcohol también "
            "se aprecia en los boxplots por nivel de calidad (Figura 4): los vinos mejor "
            "puntuados son sistemáticamente los de mayor graduación, mientras que la "
            "<i>volatile acidity</i> se mueve en sentido opuesto.",
            body,
        )
    )
    story.extend(
        fig_block(
            FIG / "correlation.png",
            "Figura 3. Matriz de correlación de Pearson. Destacan las relaciones alcohol-calidad y acidez-densidad.",
            body,
            caption,
            width=13.5,
        )
    )
    story.extend(
        fig_block(
            FIG / "boxplots_by_quality.png",
            "Figura 4. Distribución de cada variable en función del nivel de calidad. El alcohol y la acidez volátil son los predictores más discriminantes.",
            body,
            caption,
            width=15.5,
        )
    )

    story.append(PageBreak())

    # 3. Métodos
    story.append(Paragraph("3. Algoritmos de discretización", h1))
    story.append(
        Paragraph(
            "Se han elegido tres métodos representativos de las dos grandes familias de "
            "discretización: no supervisada y supervisada.",
            body,
        )
    )

    story.append(Paragraph("3.1 Equal-width (no supervisado)", h2))
    story.append(
        Paragraph(
            "Divide el rango de cada variable en <i>k</i> intervalos del mismo ancho. Es el "
            "método más simple y rápido, y no usa la etiqueta para nada. Su talón de Aquiles "
            "son las distribuciones asimétricas y los outliers: si una variable tiene una cola "
            "muy larga, los intervalos extremos quedan casi vacíos y los centrales acumulan "
            "casi todas las muestras, perdiendo capacidad discriminativa. En este trabajo se "
            "fija <i>k</i>=4, un valor habitual que ofrece un equilibrio entre granularidad y "
            "robustez.",
            body,
        )
    )

    story.append(Paragraph("3.2 Equal-frequency (no supervisado)", h2))
    story.append(
        Paragraph(
            "Divide cada variable en <i>k</i> intervalos con aproximadamente el mismo número "
            "de muestras (cuantiles). Al ser robusto frente a outliers tiende a comportarse "
            "mejor que equal-width en variables sesgadas, pero puede partir regiones densas "
            "de la distribución que en realidad serían homogéneas. También aquí <i>k</i>=4 "
            "(cuartiles).",
            body,
        )
    )

    story.append(Paragraph("3.3 MDLP de Fayyad-Irani (supervisado)", h2))
    story.append(
        Paragraph(
            "Para cada variable continua, ordena los valores y considera como cortes "
            "candidatos los puntos medios entre muestras consecutivas con etiquetas distintas. "
            "Selecciona el corte que maximiza la ganancia de información y aplica el principio "
            "de longitud mínima de descripción (MDL) para decidir si vale la pena introducir "
            "un nuevo corte o si la mejora cabe dentro del coste de codificar la partición. "
            "El proceso es recursivo en cada subintervalo, lo que produce un número variable "
            "de bins por variable. En nuestro caso, el algoritmo termina con una media de "
            "<b>2,18 intervalos por variable</b>: en la mayoría de los casos genera una sola "
            "partición binaria, lo que indica que para gran parte de las variables el dataset "
            "no aporta evidencia suficiente para justificar más de un corte.",
            body,
        )
    )
    story.append(
        Paragraph(
            "El MDLP es el único de los tres métodos que utiliza la etiqueta durante el "
            "ajuste, así que requiere especial cuidado para que se entrene exclusivamente "
            "sobre el conjunto de entrenamiento de cada fold. En la implementación se ha "
            "encapsulado como un <i>transformer</i> de scikit-learn dentro del Pipeline, "
            "garantizando que <code>fit</code> sólo ve datos de entrenamiento.",
            body,
        )
    )

    # 4. Diseño experimental
    story.append(Paragraph("4. Diseño experimental", h1))
    story.append(
        Paragraph(
            "Se evalúan cinco clasificadores: 1-NN y 3-NN (vecinos más próximos con distancia "
            "euclídea), J48 (en sklearn, <code>DecisionTreeClassifier</code> con criterio "
            "<i>entropy</i>, equivalente práctico a C4.5), Naive Bayes y un perceptrón "
            "multicapa con una capa oculta de 50 neuronas y máximo 500 épocas. "
            "El Naive Bayes se materializa como Gaussiano cuando trabaja con variables "
            "continuas y como Categórico cuando recibe la salida de un discretizador, ya que "
            "las dos versiones representan el modelo natural en cada caso; mantener un "
            "Naive Bayes Gaussiano sobre datos discretizados produce probabilidades "
            "degeneradas y resultados artificiosamente malos.",
            body,
        )
    )
    story.append(
        Paragraph(
            "En todos los casos se construye un <code>Pipeline</code> de la forma "
            "<code>discretizador → escalado → clasificador</code> (el escalado se aplica sólo "
            "a kNN y MLP, los clasificadores sensibles a la escala) y se evalúa con "
            "<code>StratifiedKFold(n_splits=5, shuffle=True, random_state=42)</code>. La "
            "estratificación es importante dado el fuerte desbalance de clases. Se reportan "
            "tres métricas: accuracy, F1 macro y kappa de Cohen, todas en formato "
            "media ± desviación estándar sobre los cinco folds.",
            body,
        )
    )

    story.append(PageBreak())

    # 5. Resultados
    story.append(Paragraph("5. Resultados", h1))
    df = pd.read_csv(RESULTS / "results.csv")
    story.append(results_table(df))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "Tabla 1. Rendimiento de los cinco clasificadores con cada esquema de "
            "preprocesamiento (media ± desviación estándar sobre 5 folds).",
            caption,
        )
    )

    story.extend(
        fig_block(
            FIG / "accuracy_bars.png",
            "Figura 5. Accuracy media por clasificador y método de discretización con barras de error (1 sd).",
            body,
            caption,
            width=15.5,
        )
    )
    story.extend(
        fig_block(
            FIG / "delta_heatmap.png",
            "Figura 6. Diferencia de accuracy respecto al baseline sin discretización. En azul, mejoras; en rojo, deterioros.",
            body,
            caption,
            width=14,
        )
    )
    story.extend(
        fig_block(
            FIG / "metric_panel.png",
            "Figura 7. Las tres métricas evaluadas. Las conclusiones cualitativas son las mismas en accuracy, F1 macro y kappa.",
            body,
            caption,
            width=15.5,
        )
    )

    # 6. Análisis
    story.append(Paragraph("6. Análisis del efecto de la discretización", h1))

    story.append(Paragraph("6.1 1-NN: muy sensible al detalle, salvo con equal-frequency", h2))
    story.append(
        Paragraph(
            "El 1-NN es el modelo que más pierde con la discretización. La razón es "
            "intuitiva: al colapsar las variables continuas en cuatro o menos categorías se "
            "produce una avalancha de empates en la distancia euclídea, y la regla del vecino "
            "más cercano deja de ser informativa. Con equal-width la accuracy baja de 0,640 a "
            "0,525 (–11,4 puntos) y con MDLP cae todavía más, hasta 0,506. La excepción es "
            "equal-frequency, que apenas pierde tres puntos (0,627). Ese comportamiento se "
            "explica porque, al usar cuantiles, los bins reflejan mejor la densidad real de "
            "los datos y mantienen información discriminativa allí donde se concentran las "
            "muestras.",
            body,
        )
    )

    story.append(Paragraph("6.2 3-NN: el problema del empate se agudiza", h2))
    story.append(
        Paragraph(
            "El 3-NN ya parte de un valor inferior al 1-NN sobre datos continuos (0,580) "
            "porque el promedio de tres vecinos en un dataset desbalanceado tiende a "
            "favorecer la clase mayoritaria. Tras discretizar, la pérdida es similar a la del "
            "1-NN en términos relativos. Es interesante notar que el 3-NN se queda casi al "
            "nivel del 1-NN una vez discretizado: las decisiones por vecindario pierden "
            "matices y la elección de <i>k</i> deja de ser determinante.",
            body,
        )
    )

    story.append(Paragraph("6.3 J48 (C4.5): la discretización casi no le afecta", h2))
    story.append(
        Paragraph(
            "El árbol de decisión es el modelo más estable frente al preprocesamiento, lo "
            "cual era esperable: J48 ya hace internamente una discretización supervisada de "
            "cada variable cuando elige el umbral de cada nodo. Las cuatro condiciones se "
            "mueven en una banda muy estrecha (0,574 – 0,604), con una ligera mejora con "
            "equal-frequency y un leve descenso con MDLP. La conclusión práctica es que "
            "<i>discretizar previamente para un árbol no aporta valor</i>: a lo sumo se "
            "pierde un poco de granularidad y, si se usa MDLP con un MDL agresivo, el árbol "
            "queda con menos información para construir splits finos.",
            body,
        )
    )

    story.append(Paragraph("6.4 Naive Bayes: el gran beneficiario", h2))
    story.append(
        Paragraph(
            "El Naive Bayes es el modelo que claramente mejora con la discretización. "
            "Pasa de 0,559 con la versión gaussiana a 0,569-0,570 con cualquiera de los tres "
            "esquemas, y la mejora es consistente en F1 macro y kappa. El motivo es teórico: "
            "el supuesto de normalidad por clase del NB Gaussiano no se cumple en variables "
            "muy asimétricas como cloruros o sulfatos, mientras que el NB Categórico estima "
            "directamente <i>P(X<sub>i</sub>=v|y)</i> sin imponer una forma paramétrica. "
            "Es, en este dataset, el caso de uso clásico que motiva la discretización.",
            body,
        )
    )

    story.append(Paragraph("6.5 MLP: comportamiento estable, ligera pérdida con MDLP", h2))
    story.append(
        Paragraph(
            "El perceptrón multicapa se sitúa en una banda intermedia: pierde un par de "
            "décimas con equal-frequency y MDLP y queda casi igual con equal-width. Las "
            "redes son capaces de modelar transformaciones no lineales internas, así que la "
            "discretización suele tener un impacto pequeño siempre que las variables "
            "discretizadas sigan llevando la suficiente información. La pérdida con MDLP es "
            "consistente con la reducción de bins (sólo 2,18 por variable de media): la red "
            "se queda con menos resolución de entrada y le cuesta separar las clases "
            "minoritarias.",
            body,
        )
    )

    story.append(Paragraph("6.6 Lectura conjunta", h2))
    story.append(
        Paragraph(
            "El cuadro general es claro: <b>la discretización no es ni buena ni mala en "
            "absoluto, sino que su utilidad depende del clasificador con el que se combine</b>. "
            "Para modelos basados en distancias (kNN) destruye información valiosa y conviene "
            "evitarla; para modelos probabilísticos paramétricos como Naive Bayes la mejora "
            "es real y se obtiene a coste cero; para árboles de decisión es prácticamente "
            "neutra, y para redes neuronales depende del número de bins resultantes. Entre "
            "los tres métodos analizados, equal-frequency es la opción menos dañina cuando se "
            "necesita una discretización que afecte a varios modelos a la vez, mientras que "
            "MDLP es la opción más interpretable y la que mejor casa con Naive Bayes, pero "
            "tiende a producir particiones demasiado gruesas en este dataset.",
            body,
        )
    )
    story.append(
        Paragraph(
            "También hay un mensaje metodológico importante: aplicar la discretización <i>fuera</i> "
            "del bucle de validación cruzada produce, especialmente con MDLP, una sobreestimación "
            "del rendimiento porque los puntos de corte estarían influidos por las muestras de "
            "test. Construir todo el preprocesamiento dentro del Pipeline es lo que permite "
            "obtener una estimación honesta del error de generalización.",
            body,
        )
    )

    story.append(Paragraph("7. Conclusiones", h1))
    story.append(
        Paragraph(
            "Sobre Wine Quality (red), el mejor clasificador en términos absolutos es el "
            "1-NN sin discretización (accuracy 0,640, kappa 0,40), seguido de cerca por el "
            "1-NN con equal-frequency. Sin embargo, la discretización es claramente "
            "beneficiosa cuando el clasificador es Naive Bayes y prácticamente irrelevante "
            "para árboles de decisión. La elección del método de discretización debe estar "
            "guiada por el modelo posterior y por las características de las variables: en "
            "este dataset, equal-frequency es robusto frente al fuerte sesgo de varios "
            "atributos, MDLP ofrece una representación interpretable orientada a "
            "clasificación, y equal-width es la opción menos recomendable salvo para "
            "exploración rápida.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Como trabajo futuro sería interesante repetir el experimento agrupando las "
            "clases en categorías más balanceadas (por ejemplo, calidad &lt; 6 vs ≥ 6) y "
            "estudiar si las conclusiones se mantienen, así como probar discretizadores "
            "supervisados alternativos (CAIM, ChiMerge) y métodos basados en codificación "
            "<i>one-hot</i> tras la discretización.",
            body,
        )
    )

    doc.build(story)
    print("PDF generado:", OUT_PDF)
    return OUT_PDF


if __name__ == "__main__":
    build()
