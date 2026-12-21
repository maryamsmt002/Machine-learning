import os
import uuid
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_file
import support_engine as se
import voice_utils

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/services")
def api_services():
    df = se.services_df.copy()
    if df.empty:
        return jsonify({"categories": [], "count": 0})
    df["min_price_pkr"] = pd.to_numeric(df["min_price_pkr"], errors="coerce")
    df["max_price_pkr"] = pd.to_numeric(df["max_price_pkr"], errors="coerce")
    out = {}
    for _, r in df.iterrows():
        cat = str(r["category"])
        out.setdefault(cat, []).append({
            "service_id": str(r["service_id"]),
            "service_name": str(r["service_name"]),
            "min_price_pkr": int(r["min_price_pkr"]) if pd.notna(r["min_price_pkr"]) else None,
            "max_price_pkr": int(r["max_price_pkr"]) if pd.notna(r["max_price_pkr"]) else None,
        })
    return jsonify({"count": int(len(df)), "categories": out})

@app.route("/api/assistant", methods=["POST"])
def api_assistant():
    data = request.get_json(silent=True) or {}
    res = se.handle_request(
        transcript=data.get("message", ""),
        customer_name=data.get("customer_name") or None,
        booking_id=data.get("booking_id") or None,
        session_id="web_ui",
        create_ticket=True,
    )
    return jsonify({
        "reply": res["reply_text"],
        "triage": res["triage"],
        "booking": res["booking"],
        "ticket": res["ticket"],
        "review_analysis": res["review_analysis"],
    })

@app.route("/api/transcribe", methods=["POST"])
def api_transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file"}), 400
    f = request.files["audio"]
    os.makedirs("audio_output", exist_ok=True)
    path = os.path.join("audio_output", f"upload_{uuid.uuid4().hex[:8]}.webm")
    f.save(path)
    res = voice_utils.transcribe_audio(path, model_size="base")
    return jsonify({"text": res.get("text", ""), "error": res.get("error")})

@app.route("/api/speak", methods=["POST"])
def api_speak():
    data = request.get_json(silent=True) or {}
    out_path, err = voice_utils.text_to_speech(data.get("text", ""), lang=data.get("lang", "en"))
    if err or not out_path:
        return jsonify({"error": err or "TTS failed"}), 500
    return send_file(out_path, mimetype="audio/mpeg")

@app.route("/api/providers/search")
def api_providers_search():
    sid = request.args.get("service_id", "").strip()
    area = request.args.get("area", "").strip()
    if se.providers_df.empty:
        return jsonify({"count": 0, "providers": []})
    df = se.providers_df.copy()
    if sid:
        df = df[df["service_id"] == sid]
    if area:
        df = df[df["areas_list"].apply(lambda xs: area in xs)]
    df = df.sort_values("rating_avg", ascending=False).head(10)
    rows = []
    for r in df.itertuples(index=False):
        pid = str(r.provider_id)
        rows.append({
            "provider_id": pid,
            "provider_name": r.provider_name,
            "service_id": r.service_id,
            "service_name": getattr(r, "service_name", None) or se.SERVICE_NAME.get(str(r.service_id)),
            "rating_avg": float(r.rating_avg) if pd.notna(r.rating_avg) else None,
            "verified": bool(r.verified),
        })
    return jsonify({"count": len(rows), "providers": rows})

@app.route("/api/tickets")
def api_tickets():
    return jsonify({"tickets": se.get_tickets(100)})

@app.route("/api/history")
def api_history():
    return jsonify({"history": se.get_conversation_history(100)})

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "counts": {
            "providers": len(se.providers_df),
            "bookings": len(se.bookings_df),
            "payments": len(se.payments_df),
            "reviews": len(se.reviews_df),
        },
        "model_loaded": se.FRAUD_BUNDLE is not None,
    })

@app.route("/lookup/<booking_id>")
def lookup(booking_id):
    b = se.get_booking_details(booking_id)
    if not b:
        return jsonify({"found": False}), 404
    return jsonify({
        "found": True,
        "booking": b,
        "refund_guidance": se.get_refund_guidance(booking_id, ""),
        "fraud_check": se.predict_fraud_for_booking(booking_id),
    })

@app.route("/predict_fraud", methods=["POST"])
def predict_fraud():
    payload = request.get_json(silent=True) or {}
    bid = str(payload.get("booking_id", "")).strip()
    if not bid:
        return jsonify({"error": "booking_id required"}), 400
    res = se.predict_fraud_for_booking(bid)
    if res is None:
        return jsonify({"error": "Model not trained or booking not found"}), 503
    return jsonify(res)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
