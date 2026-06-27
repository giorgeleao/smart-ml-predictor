import streamlit as st
import pandas as pd

from utils.preprocessing import preparar_dados
from utils.training import treinar_modelo
from utils.evaluation import avaliar_modelo
from utils.visualization import (
    grafico_importancia,
    grafico_matriz_confusao
)

st.set_page_config(
    page_title="Smart ML Predictor",
    page_icon="🤖",
    layout="wide"
)

st.title("Smart ML Predictor")
st.write(
    "Faça upload de um arquivo CSV, escolha a variável alvo e treine um modelo de Machine Learning automaticamente."
)

arquivo = st.file_uploader(
    "Selecione um arquivo CSV",
    type=["csv"]
)

if arquivo is not None:

    df = pd.read_csv(arquivo)

    st.subheader("Pré-visualização dos Dados")
    st.dataframe(df)

    coluna_alvo = st.selectbox(
        "Escolha a coluna alvo",
        df.columns
    )

    if st.button("Treinar Modelo"):

        X_train, X_test, y_train, y_test = preparar_dados(
            df,
            coluna_alvo
        )

        modelo = treinar_modelo(
            X_train,
            y_train
        )

        accuracy, matriz = avaliar_modelo(
            modelo,
            X_test,
            y_test
        )

        st.success("Treinamento concluído.")

        st.metric(
            "Accuracy",
            f"{accuracy:.2%}"
        )

        st.subheader("Importância das Variáveis")

        fig_importancia = grafico_importancia(
            modelo,
            X_train.columns
        )

        st.plotly_chart(
            fig_importancia,
            use_container_width=True
        )

        st.subheader("Matriz de Confusão")

        fig_matriz = grafico_matriz_confusao(
            matriz
        )

        st.plotly_chart(
            fig_matriz,
            use_container_width=True
        )

        previsoes = modelo.predict(X_test)

        resultado = X_test.copy()
        resultado["Previsão"] = previsoes

        csv = resultado.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Baixar previsões",
            csv,
            "previsoes.csv",
            "text/csv"
        )