import streamlit as st
import pandas as pd

from utils.preprocessing import preparar_dados
from utils.training import treinar_modelo
from utils.evaluation import avaliar_modelo
from utils.visualization import (
    grafico_importancia,
    grafico_matriz_confusao,
)

st.set_page_config(
    page_title="Smart ML Predictor",
    layout="wide",
)

st.title("Smart ML Predictor")
st.write(
    "Faça upload de um arquivo CSV, escolha uma variável alvo para classificação e treine automaticamente um modelo de Machine Learning."
)

arquivo = st.file_uploader(
    "Carregue um arquivo CSV",
    type=["csv"],
)

if arquivo is not None:

    df = pd.read_csv(arquivo)

    st.subheader("Pré-visualização dos Dados")
    st.dataframe(df)

    # Apenas colunas com poucas classes são permitidas
    colunas_alvo = []

    for coluna in df.columns:

        quantidade = df[coluna].nunique()

        if quantidade >= 2 and quantidade <= 10:
            colunas_alvo.append(coluna)

    if len(colunas_alvo) == 0:

        st.error(
            "Nenhuma coluna apropriada para classificação foi encontrada."
        )

        st.stop()

    coluna_alvo = st.selectbox(
        "Escolha a coluna alvo",
        colunas_alvo,
    )

    if st.button("Treinar Modelo"):

        with st.spinner("Treinando modelo..."):

            X_train, X_test, y_train, y_test = preparar_dados(
                df,
                coluna_alvo,
            )

            modelo = treinar_modelo(
                X_train,
                y_train,
            )

            accuracy, matriz = avaliar_modelo(
                modelo,
                X_test,
                y_test,
            )

        st.success("Modelo treinado com sucesso.")

        st.metric(
            "Accuracy",
            f"{accuracy:.2%}",
        )

        st.subheader("Importância das Variáveis")

        fig_importancia = grafico_importancia(
            modelo,
            X_train.columns,
        )

        st.plotly_chart(
            fig_importancia,
            use_container_width=True,
        )

        st.subheader("Matriz de Confusão")

        fig_matriz = grafico_matriz_confusao(
            matriz,
        )

        st.plotly_chart(
            fig_matriz,
            use_container_width=True,
        )

        previsoes = modelo.predict(X_test)

        resultado = X_test.copy()

        resultado["Previsão"] = previsoes

        csv = resultado.to_csv(
            index=False,
        ).encode("utf-8")

        st.download_button(
            "Baixar Previsões",
            csv,
            "previsoes.csv",
            "text/csv",
        )