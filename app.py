from flask import Flask, request, jsonify
import pickle
import scipy.sparse as sp

app = Flask(__name__)

model = pickle.load(open("career_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
edu_encoder = pickle.load(open("edu_encoder.pkl", "rb"))

@app.route("/")
def home():
    return "Career Recommendation API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    skills = data["skills"]
    education = data["education"]
    experience = int(data["experience"])

    X_skills = vectorizer.transform([skills])
    edu_encoded = edu_encoder.transform([education])[0]

    X = sp.hstack([X_skills, [[edu_encoded]], [[experience]]])

    prediction = model.predict(X)[0]

    return jsonify({"recommended_career": prediction})

if __name__ == "__main__":
    app.run(debug=True)
