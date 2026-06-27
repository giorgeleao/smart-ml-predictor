import pandas as pd
import plotly.express as px


def grafico_importancia(modelo, colunas):
    """
    Cria o gráfico de importância das variáveis.
    """

    importancia = pd.DataFrame({
        "Variável": colunas,
        "Importância": modelo.feature_importances_
    })

    importancia = importancia.sort_values(
        by="Importância",
        ascending=False
    )

    fig = px.bar(
        importancia,
        x="Importância",
        y="Variável",
        orientation="h",
        title="Importância das Variáveis"
    )

    fig.update_layout(
        yaxis=dict(autorange="reversed")
    )

    return fig


def grafico_matriz_confusao(matriz):
    """
    Funciona para qualquer quantidade de classes.
    """

    quantidade_classes = len(matriz)

    nomes = [
        f"Classe {i}"
        for i in range(quantidade_classes)
    ]

    matriz_df = pd.DataFrame(
        matriz,
        index=nomes,
        columns=nomes
    )

    fig = px.imshow(
        matriz_df,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Matriz de Confusão"
    )

    return fig