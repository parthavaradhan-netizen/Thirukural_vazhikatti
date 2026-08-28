from flask import Flask, request, jsonify
from flask_cors import CORS
from rag_service import extract_intent, retrieve_kurals, generate_guidance

app = Flask(__name__)
# Enable CORS so Vue running on a separate port/origin can communicate
CORS(app)

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "Thirukkural RAG API"})

@app.route("/api/counsel", methods=["POST"])
def counsel():
    data = request.get_json()
    if not data or "situation" not in data or not data["situation"].strip():
        return jsonify({"error": "Please provide a valid 'situation' string."}), 400
    
    user_situation = data["situation"].strip()
    top_k = data.get("top_k", 2)
    
    try:
        # Pipeline execution
        intent = extract_intent(user_situation)
        matched_kurals = retrieve_kurals(intent, top_k=top_k)
        advice = generate_guidance(user_situation, matched_kurals)
        
        return jsonify({
            "status": "success",
            "extracted_intent": intent.model_dump(),
            "kurals": matched_kurals,
            "guidance": advice
        }), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
