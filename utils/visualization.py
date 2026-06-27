import pandas as pd
import plotly.express as px


def grafico_importancia(modelo, colunas):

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

    return fig


def grafico_matriz_confusao(matriz):

    matriz_df = pd.DataFrame(
        matriz,
        index=["Real 0", "Real 1"],
        columns=["Previsto 0", "Previsto 1"]
    )

    fig = px.imshow(
        matriz_df,
        text_auto=True,
        title="Matriz de Confusão"
    )

    return fig