import os
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

import support_engine as se

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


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
            "availability_slots": len(se.availability_df),
        },
        "model_loaded": se.FRAUD_BUNDLE is not None,
    })


@app.route("/lookup/<booking_id>")
def lookup(booking_id):
    b = se.get_booking_details(booking_id)
    if not b:
        return jsonify({"found": False, "booking_id": booking_id}), 404
    return jsonify({
        "found": True,
        "booking": b,
        "refund_guidance": se.get_refund_guidance(booking_id, ""),
        "fraud_check": se.predict_fraud_for_booking(booking_id),
    })


@app.route("/customers/<customer_id>")
def customer(customer_id):
    cid = str(customer_id).strip()
    c = se.CUSTOMERS_MAP.get(cid)
    if not c:
        return jsonify({"found": False, "customer_id": cid}), 404
    email = str(c.get("email", ""))
    out = {
        "customer_id": cid,
        "full_name": c.get("full_name"),
        "gender": c.get("gender"),
        "area": c.get("area"),
        "city": c.get("city"),
        "preferred_language": c.get("preferred_language"),
        "signup_date": se.iso(c.get("signup_date")),
        "email_masked": f"{email[:2]}***@{email.split('@')[-1]}" if "@" in email else None,
    }
    return jsonify({"found": True, "customer": out})


@app.route("/providers/suggest")
def suggest_providers():
    sid = request.args.get("service_id", "").strip()
    area = request.args.get("area", "").strip()
    if not sid or not area:
        return jsonify({"error": "service_id and area required"}), 400
    df = se.providers_df.copy()
    df = df[df["service_id"] == sid]
    df = df[df["areas_list"].apply(lambda xs: area in xs)]
    df = df.sort_values(["verified", "rating_avg"], ascending=[False, False]).head(5)
    return jsonify({
        "count": len(df),
        "suggestions": df[["provider_id", "provider_name", "rating_avg", "verified"]].to_dict(orient="records"),
    })


@app.route("/availability/<provider_id>")
def availability(provider_id):
    pid = str(provider_id).strip().upper()
    slots = se.AVAILABILITY_MAP.get(pid, [])
    return jsonify({"provider_id": pid, "count": len(slots), "slots": slots})


@app.route("/reviews/<booking_id>")
def reviews_booking(booking_id):
    return jsonify(se.analyze_reviews(booking_id=booking_id))


@app.route("/providers/<provider_id>/ratings")
def provider_ratings(provider_id):
    df = se.calculate_provider_ratings(provider_id=provider_id)
    return jsonify({"provider_id": provider_id, "ratings": df.to_dict(orient="records")})


@app.route("/faq")
def faq():
    q = request.args.get("q", "").strip()
    return jsonify({"query": q, "matches": se.search_faq(q)})


@app.route("/requests", methods=["GET"])
def list_requests():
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


@app.route("/tickets", methods=["GET"])
def tickets():
    return jsonify({"tickets": se.get_tickets(100)})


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