from flask import Flask, request, jsonify
import joblib
from transformers import pipeline

app = Flask(__name__)

# Load models once (backend startup)
classifier = joblib.load("doctor_notes_classifier.pkl")
summarizer = pipeline("summarization", model="t5-small")

@app.route("/analyze", methods=["POST"])
def analyze_note():
    data = request.get_json()
    note = data.get("note", "")

    if note.strip() == "":
        return jsonify({"error": "Empty note"}), 400

    label = classifier.predict([note])[0]
    summary = summarizer(note, max_new_tokens=30, do_sample=False)[0]["summary_text"]

    return jsonify({
        "category": label,
        "summary": summary
    })

if __name__ == "__main__":
    app.run(debug=True)
