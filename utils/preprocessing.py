import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def preparar_dados(df, coluna_alvo):

    dados = df.copy()

    # Remove linhas vazias
    dados = dados.dropna()

    # Separa X e y
    X = dados.drop(columns=[coluna_alvo])
    y = dados[coluna_alvo]

    # Converte textos em números
    for coluna in X.select_dtypes(include="object").columns:
        encoder = LabelEncoder()
        X[coluna] = encoder.fit_transform(X[coluna])

    # Converte variável alvo
    if y.dtype == "object":
        encoder = LabelEncoder()
        y = encoder.fit_transform(y)

    # Divide treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test