# Arquivo: app.py

from flask import Flask, request, jsonify
import mlflow.pyfunc
import numpy as np

app = Flask(__name__)

# Nome do modelo registrado no MLflow e o estágio que promovemos
MODEL_NAME = "Vendas_Sorvete_Regressao"
MODEL_STAGE = "Production"

# Define o caminho completo para carregar a versão em produção
logged_model = f'models:/{MODEL_NAME}/{MODEL_STAGE}'
loaded_model = None

try:
    # 1. Tentar carregar o modelo a partir do MLflow Registry
    print(f"Tentando carregar o modelo: {logged_model}")
    loaded_model = mlflow.pyfunc.load_model(logged_model)
    print("Modelo carregado com sucesso!")
except Exception as e:
    # Isso pode ocorrer se o MLflow UI não estiver rodando ou o estágio for incorreto
    print(f"ERRO CRÍTICO: Falha ao carregar o modelo do MLflow Registry: {e}")

# Rota de teste simples


@app.route('/', methods=['GET'])
def home():
    if loaded_model is not None:
        return "API de Previsão de Vendas de Sorvete está ONLINE e o Modelo está carregado.", 200
    else:
        return "API ONLINE, mas o Modelo NÃO está carregado. Verifique o MLflow UI.", 500

# Rota principal para previsão


@app.route('/predict', methods=['POST'])
def predict():
    if loaded_model is None:
        return jsonify({"error": "Modelo não carregado. Verifique o console da API."}), 500

    try:
        # Força a leitura do corpo da requisição como JSON
        data = request.get_json(force=True)
        # Espera a temperatura como entrada, ex: {"temperature": 25.5}
        temperature = data.get('temperature')

        if temperature is None:
            return jsonify({"error": "Parâmetro 'temperature' ausente na requisição JSON."}), 400

        # O modelo (Regressão Linear) espera uma matriz 2D: [[valor]]
        input_data = np.array([[temperature]])

        prediction = loaded_model.predict(input_data)

        # Formatar a resposta (arredondando para 2 casas decimais)
        response = {
            'temperature': temperature,
            'predicted_sales': round(prediction[0], 2)
        }
        return jsonify(response)

    except Exception as e:
        return jsonify({'error': f'Erro ao processar requisição: {str(e)}'}), 400


if __name__ == '__main__':
    # A API é executada em uma porta diferente do MLflow UI (que é 5000)
    # Certifique-se de que o MLflow UI está rodando para que o modelo seja carregado
    app.run(host='0.0.0.0', port=5001)
