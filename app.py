from flask import Flask, request, jsonify
from gradio_client import Client, handle_file
import os
import tempfile

app = Flask(__name__)

client = Client("susecos/Aplicativo")

@app.route('/detectar', methods=['POST'])
def detectar_objeto():
    if 'imagem' not in request.files:
        return jsonify({"erro": "Nenhuma imagem enviada"}), 400

    imagem = request.files['imagem']

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
            imagem.save(temp.name)
            caminho_imagem = temp.name

        resultado = client.predict(
            img=handle_file(caminho_imagem),
            api_name="/predict"
        )

        if not resultado:
            return jsonify({"resultado": "Nada detectado"})

        primeira_classe = resultado.split(",")[0].strip()

        return jsonify({"resultado": primeira_classe})

    except Exception as e:
        return jsonify({"erro": str(e)}), 500

    finally:
        if 'caminho_imagem' in locals() and os.path.exists(caminho_imagem):
            os.remove(caminho_imagem)


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
