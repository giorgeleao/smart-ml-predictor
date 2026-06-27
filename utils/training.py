from sklearn.ensemble import RandomForestClassifier


def treinar_modelo(X_train, y_train):

    modelo = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    modelo.fit(X_train, y_train)

    return modelo