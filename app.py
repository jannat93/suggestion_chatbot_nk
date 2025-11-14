from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import scipy.sparse as sp

# ----------------- APP SETUP -----------------
app = Flask(__name__)
CORS(app)  # Allow all origins (mobile/web)

# ----------------- LOAD MODEL & ENCODERS -----------------
try:
    model = pickle.load(open("career_model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
    edu_encoder = pickle.load(open("edu_encoder.pkl", "rb"))
    print("✅ Model and encoders loaded successfully")
except Exception as e:
    print("❌ Failed to load model/encoders:", e)
    model = vectorizer = edu_encoder = None

# ----------------- ROUTES -----------------
@app.route("/")
def home():
    return "Career Recommendation API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    if model is None or vectorizer is None or edu_encoder is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        data = request.json
        skills = data.get("skills", "")
        education = data.get("education", "")
        experience = int(data.get("experience", 0))

        # Validate inputs
        if not skills:
            return jsonify({"error": "Skills field is required"}), 400
        if not education:
            return jsonify({"error": "Education field is required"}), 400

        # Transform input
        X_skills = vectorizer.transform([skills])
        edu_encoded = edu_encoder.transform([education])[0]

        X = sp.hstack([X_skills, [[edu_encoded]], [[experience]]])

        # Make prediction
        prediction = model.predict(X)[0]

        return jsonify({"recommended_career": prediction})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ----------------- RUN APP -----------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

