# Arquivo: train.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import mlflow
import mlflow.sklearn
import numpy as np
import os

# Define o nome do experimento no MLflow
mlflow.set_experiment("Ice_Cream_Sales_Prediction")

# Define o nome do modelo que será registrado
REGISTERED_MODEL_NAME = "Vendas_Sorvete_Regressao"


def train_and_log_model(data_path):
    """Treina o modelo de regressão, avalia e registra tudo no MLflow."""

    # Iniciar um novo Run no MLflow para rastreamento
    with mlflow.start_run() as run:
        run_id = run.info.run_id

        print(f"Iniciando MLflow Run com ID: {run_id}")

        # 1. Carregar e Preparar Dados
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Arquivo de dados não encontrado: {data_path}")

        df = pd.read_csv(data_path)

        # O modelo espera X como matriz 2D.
        X = df[['Temperature']].values
        Y = df['Sales'].values

        test_size = 0.3  # Definindo o parâmetro de divisão
        random_state = 42  # Para garantir a reprodutibilidade da divisão

        X_train, X_test, Y_train, Y_test = train_test_split(
            X, Y, test_size=test_size, random_state=random_state
        )

        # 2. Treinar o Modelo
        model = LinearRegression()
        model.fit(X_train, Y_train)

        # 3. Avaliar o Modelo
        Y_pred = model.predict(X_test)

        mse = mean_squared_error(Y_test, Y_pred)
        r2 = r2_score(Y_test, Y_pred)

        # 4. Registrar Parâmetros e Métricas no MLflow
        mlflow.log_param("model_type", "LinearRegression")
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)

        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2_score", r2)

        print(f"Métricas:\n  - MSE: {mse:.2f}\n  - R2 Score: {r2:.2f}")

        # 5. Registrar o Modelo (Artifacts e Registered Model)
        # O artifact_path é o nome da pasta dentro do MLflow Run onde o modelo será salvo
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="ice_cream_model",
            # Cria ou atualiza o modelo registrado
            registered_model_name=REGISTERED_MODEL_NAME
        )

        print(
            f"\nModelo '{REGISTERED_MODEL_NAME}' treinado e registrado com sucesso!")

        # 6. Salvar o modelo em models/ (para referência local, opcional, mas útil)
        # import joblib
        # joblib.dump(model, 'models/model.joblib')


if __name__ == "__main__":
    DATA_PATH = "data/ice_cream_sales.csv"
    train_and_log_model(DATA_PATH)
