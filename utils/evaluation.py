from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix


def avaliar_modelo(modelo, X_test, y_test):

    previsoes = modelo.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        previsoes
    )

    matriz = confusion_matrix(
        y_test,
        previsoes
    )

    return accuracy, matriz