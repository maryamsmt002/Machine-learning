import pandas as pd
from flask import Flask, request, jsonify, render_template
import support_engine as se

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
    text = data.get("message", "")
    booking_id = data.get("booking_id") or None
    customer_name = data.get("customer_name") or None
    res = se.handle_request(
        transcript=text,
        customer_name=customer_name,
        booking_id=booking_id,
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

@app.route("/api/providers/search")
def api_providers_search():
    sid = request.args.get("service_id", "").strip()
    area = request.args.get("area", "").strip()
    verified_only = request.args.get("verified", "").lower() in ("1", "true", "yes")
    if se.providers_df.empty:
        return jsonify({"count": 0, "providers": []})
    df = se.providers_df.copy()
    if sid:
        df = df[df["service_id"] == sid]
    if area:
        df = df[df["areas_list"].apply(lambda xs: area in xs)]
    if verified_only:
        df = df[df["verified"]]
    df = df.sort_values("rating_avg", ascending=False).head(10)
    rows = []
    for r in df.itertuples(index=False):
        pid = str(r.provider_id)
        rows.append({
            "provider_id": pid,
            "provider_name": r.provider_name,
            "service_id": r.service_id,
            "service_name": getattr(r, "service_name", None) or se.SERVICE_NAME.get(str(r.service_id)),
            "category": r.category,
            "areas_served": r.areas_list,
            "rating_avg": float(r.rating_avg) if pd.notna(r.rating_avg) else None,
            "years_experience": int(r.years_experience) if pd.notna(r.years_experience) else None,
            "verified": bool(r.verified),
            "slots": se.AVAILABILITY_MAP.get(pid, [])[:5],
        })
    return jsonify({"count": len(rows), "providers": rows})

@app.route("/api/tickets")
def api_tickets():
    return jsonify({"tickets": se.get_tickets(100)})

@app.route("/api/history")
def api_history():
    return jsonify({"history": se.get_conversation_history(100)})

@app.route("/api/faq")
def api_faq():
    q = request.args.get("q", "").strip()
    return jsonify({"query": q, "matches": se.search_faq(q)})

# Keep earlier endpoints
@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "counts": {
            "providers": len(se.providers_df),
            "bookings": len(se.bookings_df),
            "payments": len(se.payments_df),
            "reviews": len(se.reviews_df),
            "lookup_rows": len(se.lookup_df),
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

@app.route("/requests")
def requests_list():
    req = se.DATA.get("customer_requests.xlsx", pd.DataFrame())
    if req.empty:
        return jsonify({"count": 0, "requests": []})
    out = []
    for _, r in req.iterrows():
        res = se.handle_request(
            transcript=r.get("Message", ""),
            customer_name=r.get("Customer Name"),
            booking_id=r.get("Booking ID"),
            session_id="rest_triage",
            create_ticket=False,
        )
        out.append(res["triage"])
    return jsonify({"count": len(out), "requests": out})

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
    app.run(host="0.0.0.0", port=5000, debug=True)