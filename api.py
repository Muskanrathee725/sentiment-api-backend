from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

# Naya (halka) model load karo
try:
    model = joblib.load("sentiment_model_light.pkl")
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model is not loaded!'})
        
    try:
        data = request.json
        review_text = data['text']
        
        # Ab preprocessing ki zaroorat nahin,
        # model (pipeline) khud karega.
        # Hum text ko [review_text] list mein daal kar bhejenge
        
        # 3. Predict
        # [0] se pehla result mil jaayega
        prediction_int = model.predict([review_text])[0] 
        
        # 4. Format Output
        sentiment = 'Positive' if prediction_int == 1 else 'Negative'
        
        return jsonify({'sentiment': sentiment})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
