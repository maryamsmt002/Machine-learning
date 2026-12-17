import os
import re
import json
import datetime as dt
import numpy as np
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_DIR = os.path.join(BASE_DIR, "clean")
STORE_DIR = os.path.join(BASE_DIR, "data_store")
MODEL_PATH = os.path.join(BASE_DIR, "sahulat_model.joblib")
TICKETS_FILE = os.path.join(STORE_DIR, "tickets.json")
HISTORY_FILE = os.path.join(STORE_DIR, "conversation_history.json")

os.makedirs(STORE_DIR, exist_ok=True)


def iso(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    if isinstance(v, (pd.Timestamp, dt.datetime)):
        if getattr(v, "hour", 0) == 0 and getattr(v, "minute", 0) == 0:
            return v.strftime("%Y-%m-%d")
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, dt.date):
        return v.isoformat()
    return str(v)


def load_clean_data():
    data = {}
    csvs = [
        "bookings.csv", "payments.csv", "services.csv", "customers.csv",
        "reviews.csv", "provider_availability.csv",
    ]
    for f in csvs:
        p = os.path.join(CLEAN_DIR, f)
        data[f] = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

    # Providers: prefer providers.json (pre-joined with services), fallback providers.csv
    pjson = os.path.join(CLEAN_DIR, "providers.json")
    pcsv = os.path.join(CLEAN_DIR, "providers.csv")
    if os.path.exists(pjson):
        with open(pjson, "r", encoding="utf-8") as fh:
            data["providers.csv"] = pd.DataFrame(json.load(fh))
    elif os.path.exists(pcsv):
        data["providers.csv"] = pd.read_csv(pcsv)
    else:
        data["providers.csv"] = pd.DataFrame()

    for xf in ["bookings_lookup.xlsx", "customer_requests.xlsx"]:
        p = os.path.join(CLEAN_DIR, xf)
        data[xf] = pd.read_excel(p) if os.path.exists(p) else pd.DataFrame()

    faq_path = os.path.join(CLEAN_DIR, "sahulat_policies_faq.md")
    data["faq_text"] = open(faq_path, encoding="utf-8").read() if os.path.exists(faq_path) else ""
    return data


DATA = load_clean_data()

# ---------------- Services ----------------
services_df = DATA["services.csv"]
if not services_df.empty:
    services_df["service_id"] = services_df["service_id"].astype(str).str.strip()
    SERVICE_NAME = dict(zip(services_df["service_id"], services_df["service_name"]))
    SERVICE_CAT = dict(zip(services_df["service_id"], services_df["category"]))
    SERVICE_PRICE_RANGE = {}
    for r in services_df.itertuples(index=False):
        if pd.notna(r.min_price_pkr) and pd.notna(r.max_price_pkr):
            SERVICE_PRICE_RANGE[str(r.service_id)] = (float(r.min_price_pkr), float(r.max_price_pkr))
else:
    SERVICE_NAME, SERVICE_CAT, SERVICE_PRICE_RANGE = {}, {}, {}

# ---------------- Providers ----------------
providers_df = DATA["providers.csv"]
if not providers_df.empty:
    providers_df["provider_id"] = providers_df["provider_id"].astype(str).str.strip()
    providers_df["provider_name"] = providers_df["provider_name"].astype(str).str.strip()
    providers_df["service_id"] = providers_df["service_id"].astype(str).str.strip()
    providers_df["category"] = providers_df["category"].astype(str).str.strip()
    providers_df["verified"] = providers_df["verified"].astype(str).str.lower().isin(["true", "1", "yes"])
    providers_df["rating_avg"] = pd.to_numeric(providers_df["rating_avg"], errors="coerce")
    providers_df["years_experience"] = pd.to_numeric(providers_df["years_experience"], errors="coerce")
    providers_df["areas_list"] = providers_df["areas_served"].fillna("").astype(str).apply(
        lambda s: [x.strip() for x in s.split(";") if x.strip()]
    )
    # Fill service_name/category if CSV fallback loaded
    if "service_name" not in providers_df.columns:
        providers_df["service_name"] = providers_df["service_id"].map(SERVICE_NAME)
    if "min_price_pkr" not in providers_df.columns:
        providers_df["min_price_pkr"] = providers_df["service_id"].apply(
            lambda sid: SERVICE_PRICE_RANGE.get(str(sid), (np.nan, np.nan))[0]
        )
    if "max_price_pkr" not in providers_df.columns:
        providers_df["max_price_pkr"] = providers_df["service_id"].apply(
            lambda sid: SERVICE_PRICE_RANGE.get(str(sid), (np.nan, np.nan))[1]
        )
    PROVIDERS_MAP = providers_df.set_index("provider_id").to_dict(orient="index")
else:
    PROVIDERS_MAP = {}

# ---------------- Bookings ----------------
bookings_df = DATA["bookings.csv"]
if not bookings_df.empty:
    for c in ["booking_id", "customer_id", "provider_id", "service_id", "area", "status", "channel"]:
        if c in bookings_df.columns:
            bookings_df[c] = bookings_df[c].astype(str).str.strip()
    bookings_df["quoted_price_pkr"] = pd.to_numeric(bookings_df["quoted_price_pkr"], errors="coerce")
    bookings_df["booked_at_dt"] = pd.to_datetime(bookings_df["booked_at"], errors="coerce")
    bookings_df["scheduled_for_dt"] = pd.to_datetime(bookings_df["scheduled_for"], errors="coerce")
    BOOKINGS_MAP = bookings_df.set_index("booking_id").to_dict(orient="index")
else:
    BOOKINGS_MAP = {}

# ---------------- Bookings lookup (Agentic Basic) ----------------
lookup_df = DATA["bookings_lookup.xlsx"]
if not lookup_df.empty:
    lookup_df["booking_id"] = lookup_df["booking_id"].astype(str).str.strip()
    lookup_df["quoted_price_pkr"] = pd.to_numeric(lookup_df["quoted_price_pkr"], errors="coerce")
    LOOKUP_MAP = lookup_df.set_index("booking_id").to_dict(orient="index")
else:
    LOOKUP_MAP = {}

# ---------------- Payments ----------------
payments_df = DATA["payments.csv"]
if not payments_df.empty:
    payments_df["booking_id"] = payments_df["booking_id"].astype(str).str.strip()
    payments_df["method"] = payments_df["method"].astype(str).str.strip()
    payments_df["amount_pkr"] = pd.to_numeric(payments_df["amount_pkr"], errors="coerce")
    payments_df["paid_at_dt"] = pd.to_datetime(payments_df["paid_at"], errors="coerce")
    payments_df["is_flagged_fraud"] = pd.to_numeric(
        payments_df["is_flagged_fraud"], errors="coerce"
    ).fillna(0).astype(int)
    PAYMENTS_MAP = {}
    for bid, g in payments_df.sort_values("paid_at_dt").groupby("booking_id"):
        r = g.iloc[-1]
        PAYMENTS_MAP[bid] = {
            "payment_id": str(r["payment_id"]),
            "booking_id": bid,
            "method": str(r["method"]),
            "amount_pkr": float(r["amount_pkr"]) if pd.notna(r["amount_pkr"]) else None,
            "paid_at": iso(r["paid_at_dt"]),
            "is_flagged_fraud": int(r["is_flagged_fraud"]),
        }
else:
    PAYMENTS_MAP = {}

# ---------------- Reviews ----------------
reviews_df = DATA["reviews.csv"]
if not reviews_df.empty:
    reviews_df["review_id"] = reviews_df["review_id"].astype(str).str.strip()
    reviews_df["booking_id"] = reviews_df["booking_id"].astype(str).str.strip()
    reviews_df["rating"] = pd.to_numeric(reviews_df["rating"], errors="coerce")
    reviews_df["reviewed_at_dt"] = pd.to_datetime(reviews_df["reviewed_at"], errors="coerce")

# ---------------- Customers ----------------
customers_df = DATA["customers.csv"]
if not customers_df.empty:
    for c in ["customer_id", "full_name", "gender", "email", "phone", "area", "city", "preferred_language"]:
        if c in customers_df.columns:
            customers_df[c] = customers_df[c].astype(str).str.strip()
    CUSTOMERS_MAP = customers_df.set_index("customer_id").to_dict(orient="index")
else:
    CUSTOMERS_MAP = {}

# ---------------- Availability ----------------
availability_df = DATA["provider_availability.csv"]
if not availability_df.empty:
    availability_df["provider_id"] = availability_df["provider_id"].astype(str).str.strip()
    availability_df["date"] = availability_df["date"].astype(str).str.strip()
    availability_df["slot"] = availability_df["slot"].astype(str).str.strip()
    AVAILABILITY_MAP = {}
    for pid, g in availability_df.sort_values(["provider_id", "date", "slot"]).groupby("provider_id"):
        AVAILABILITY_MAP[str(pid)] = g[["date", "slot"]].to_dict(orient="records")
else:
    AVAILABILITY_MAP = {}

# ---------------- Fraud model ----------------
FRAUD_BUNDLE = None
if os.path.exists(MODEL_PATH):
    try:
        FRAUD_BUNDLE = joblib.load(MODEL_PATH)
    except Exception:
        FRAUD_BUNDLE = None

# ---------------- Review tagging (English + Roman Urdu) ----------------
COMMENT_TAGS = [
    ("cancelled without informing", "cancellation_no_notice", "negative"),
    ("came 2 hours late", "late_arrival", "negative"),
    ("overcharged", "overcharge", "negative"),
    ("rude behaviour", "rude_behaviour", "negative"),
    ("kaam adhoora chhor diya", "incomplete_work", "negative"),
    ("refund chahiye", "refund_requested", "negative"),
    ("theek tha", "neutral_ok", "neutral"),
    ("service was okay", "neutral_ok", "neutral"),
    ("average experience", "neutral_ok", "neutral"),
    ("bohat acha kaam kiya", "positive", "positive"),
    ("excellent service", "positive", "positive"),
    ("great experience", "positive", "positive"),
    ("very professional", "positive", "positive"),
    ("technician was polite", "positive", "positive"),
]


def tag_review(comment, rating):
    c = str(comment or "").lower()
    for phrase, tag, sentiment in COMMENT_TAGS:
        if phrase in c:
            return tag, sentiment
    if pd.notna(rating):
        if float(rating) >= 4:
            return "positive", "positive"
        if float(rating) <= 2:
            return "negative_generic", "negative"
    return "unclassified", "neutral"


# ---------------- Booking & Refund helpers ----------------
def extract_booking_id(text):
    m = re.search(r"\bB\d{6}\b", str(text or ""), re.I)
    return m.group(0).upper() if m else None


def get_latest_review(booking_id):
    bid = str(booking_id or "").strip()
    if reviews_df.empty or not bid:
        return None
    sub = reviews_df[reviews_df["booking_id"] == bid].sort_values("reviewed_at_dt")
    if sub.empty:
        return None
    r = sub.iloc[-1]
    tag, sentiment = tag_review(r.get("comment"), r.get("rating"))
    return {
        "review_id": str(r["review_id"]),
        "rating": int(r["rating"]) if pd.notna(r["rating"]) else None,
        "comment": str(r.get("comment") or ""),
        "reviewed_at": iso(r.get("reviewed_at_dt")),
        "tag": tag,
        "sentiment": sentiment,
    }


def get_booking_details(booking_id):
    bid = str(booking_id or "").strip().upper()
    if not bid:
        return None

    if bid in LOOKUP_MAP:
        rec = LOOKUP_MAP[bid]
        src = "bookings_lookup.xlsx"
        svc_id = str(rec.get("service_id", "") or "").strip() or None
        svc_name = rec.get("service_name") or SERVICE_NAME.get(svc_id)
        refund = rec.get("refund_eligible")
    elif bid in BOOKINGS_MAP:
        rec = BOOKINGS_MAP[bid]
        src = "bookings.csv"
        svc_id = str(rec.get("service_id", "") or "").strip() or None
        svc_name = SERVICE_NAME.get(svc_id)
        status = rec.get("status")
        refund = "Yes" if status in ("Cancelled", "No-show", "In Progress") else "No"
    else:
        return None

    q = rec.get("quoted_price_pkr")
    try:
        quoted = float(q) if pd.notna(q) else None
    except Exception:
        quoted = None

    cid = str(rec.get("customer_id", "") or "").strip() or None
    cust = CUSTOMERS_MAP.get(cid, {}) if cid else {}
    pid = str(rec.get("provider_id", "") or "").strip() or None
    prov = PROVIDERS_MAP.get(pid, {}) if pid else {}

    return {
        "booking_id": bid,
        "source": src,
        "customer_id": cid,
        "customer_name": cust.get("full_name"),
        "customer_language": cust.get("preferred_language"),
        "provider_id": pid,
        "provider_name": prov.get("provider_name"),
        "provider_verified": bool(prov.get("verified", False)),
        "provider_rating": float(prov["rating_avg"]) if pd.notna(prov.get("rating_avg")) else None,
        "provider_areas": prov.get("areas_list", []),
        "service_id": svc_id,
        "service_name": svc_name,
        "category": SERVICE_CAT.get(svc_id) or prov.get("category"),
        "area": rec.get("area"),
        "booked_at": iso(rec.get("booked_at")),
        "scheduled_for": iso(rec.get("scheduled_for")),
        "status": rec.get("status"),
        "quoted_price_pkr": quoted,
        "channel": rec.get("channel"),
        "refund_eligible": refund,
        "payment": PAYMENTS_MAP.get(bid),
        "latest_review": get_latest_review(bid),
    }


def predict_fraud_for_booking(booking_id):
    if FRAUD_BUNDLE is None:
        return None
    b = get_booking_details(booking_id)
    if not b:
        return None
    pay = b.get("payment") or {}
    amount = pay.get("amount_pkr")
    quoted = b.get("quoted_price_pkr")
    minp, maxp = SERVICE_PRICE_RANGE.get(b.get("service_id"), (np.nan, np.nan))

    def ratio(a, c):
        return float(a) / float(c) if (a is not None and c not in (None, 0) and not pd.isna(c)) else np.nan

    row = {
        "method": pay.get("method"),
        "amount_pkr": amount,
        "quoted_price_pkr": quoted,
        "min_price_pkr": minp,
        "max_price_pkr": maxp,
        "amount_to_quoted_ratio": ratio(amount, quoted),
        "amount_to_service_max_ratio": ratio(amount, maxp),
        "amount_minus_quoted": (float(amount) - float(quoted)) if (amount is not None and quoted is not None) else np.nan,
        "above_service_max": (1.0 if amount > maxp else 0.0) if (amount is not None and pd.notna(maxp)) else np.nan,
        "below_service_min": (1.0 if amount < minp else 0.0) if (amount is not None and pd.notna(minp)) else np.nan,
        "paid_hour": pd.to_datetime(pay.get("paid_at"), errors="coerce").hour if pay.get("paid_at") else np.nan,
        "paid_dow": pd.to_datetime(pay.get("paid_at"), errors="coerce").dayofweek if pay.get("paid_at") else np.nan,
        "payment_delay_hours": np.nan,
        "channel": b.get("channel"),
        "area": b.get("area"),
        "category": b.get("category"),
    }
    feat_cols = FRAUD_BUNDLE.get("feature_cols", list(row.keys()))
    X = pd.DataFrame([{c: row.get(c) for c in feat_cols}])
    probs = FRAUD_BUNDLE["model"].predict_proba(X)[0]
    classes = list(FRAUD_BUNDLE["model"].classes_)
    prob = float(probs[classes.index(1)]) if 1 in classes else float(probs[-1])
    th = float(FRAUD_BUNDLE.get("threshold", 0.3))
    return {"fraud_probability": round(prob, 4), "is_flagged_fraud": int(prob >= th), "threshold": th}


def get_refund_guidance(booking_id, message=""):
    b = get_booking_details(booking_id)
    if not b:
        return {
            "eligible_guidance": "Booking not found. Ask customer to verify Booking ID (format B000000).",
            "policy_points": [
                "Full refund if provider does not arrive within 60 minutes (No-show).",
                "Partial refund up to 50% for incomplete work after 48h support review.",
                "Completed & rated bookings not refundable after 7 days.",
            ],
        }

    msg = str(message or "").lower()
    status = str(b.get("status") or "")
    points = []
    decision = "agent_review"

    if status == "No-show":
        decision = "auto_approve_full_refund"
        points.append("Status is No-show → full refund applies (provider not arrived within 60 min).")
    elif any(k in msg for k in ["adhoora", "incomplete", "left without", "not fixed", "repair"]):
        decision = "partial_refund_up_to_50_after_48h_review"
        points.append("Incomplete work claimed → partial refund up to 50% after support review within 48 hours.")
    elif status == "Completed" and b.get("refund_eligible") == "No":
        decision = "likely_not_refundable"
        points.append("Booking is Completed and refund_eligible=No. Completed & rated bookings not refundable after 7 days.")

    pay = b.get("payment")
    if pay:
        if pay.get("is_flagged_fraud") == 1:
            decision = "escalate_fraud_and_hold_refund"
            points.append(f"Payment {pay['payment_id']} is flagged as fraud → escalate before refund.")
        if b.get("quoted_price_pkr") and pay.get("amount_pkr") and pay["amount_pkr"] > b["quoted_price_pkr"]:
            points.append(
                f"Overcharge detected: paid PKR {pay['amount_pkr']} vs quoted PKR {b['quoted_price_pkr']}. "
                "Charging above confirmed quote is not allowed."
            )

    points.append("Refund timing: 3–5 working days for Raast/wallets; 7 days for Card.")
    points.append("Free cancellation/reschedule up to 2 hours before slot. Late cancellation: PKR 200 for Home Services; none for Health/Education.")

    return {
        "booking_id": b["booking_id"],
        "status": status,
        "refund_eligible_flag": b.get("refund_eligible"),
        "suggested_decision": decision,
        "policy_points": points,
    }


# ---------------- Review Analysis & Provider Ratings ----------------
def analyze_reviews(booking_id=None, provider_id=None, limit=20):
    if reviews_df.empty:
        return {"count": 0, "summary": {}, "reviews": []}

    df = reviews_df.copy()
    if booking_id:
        df = df[df["booking_id"] == str(booking_id).strip().upper()]
    if provider_id:
        pid = str(provider_id).strip().upper()
        bids = set(bookings_df.loc[bookings_df["provider_id"] == pid, "booking_id"]) if not bookings_df.empty else set()
        df = df[df["booking_id"].isin(bids)]

    if df.empty:
        return {"count": 0, "summary": {}, "reviews": []}

    tags = df.apply(lambda r: tag_review(r.get("comment"), r.get("rating")), axis=1)
    df["tag"] = [t[0] for t in tags]
    df["sentiment"] = [t[1] for t in tags]

    summary = {
        "average_rating": round(float(df["rating"].mean()), 2),
        "count": int(len(df)),
        "sentiment_counts": df["sentiment"].value_counts().to_dict(),
        "tag_counts": df["tag"].value_counts().to_dict(),
        "negative_ratio": round(float((df["sentiment"] == "negative").mean()), 3),
    }

    recent = df.sort_values("reviewed_at_dt", ascending=False).head(limit)
    rows = []
    for r in recent.itertuples(index=False):
        rows.append({
            "review_id": str(r.review_id),
            "booking_id": str(r.booking_id),
            "rating": int(r.rating) if pd.notna(r.rating) else None,
            "comment": str(r.comment or ""),
            "reviewed_at": iso(r.reviewed_at_dt),
            "tag": r.tag,
            "sentiment": r.sentiment,
        })
    return {"count": int(len(df)), "summary": summary, "reviews": rows}


def calculate_provider_ratings(provider_id=None, top_n=15):
    if reviews_df.empty or bookings_df.empty:
        return pd.DataFrame()
    bmap = bookings_df[["booking_id", "provider_id"]].drop_duplicates()
    m = reviews_df.merge(bmap, on="booking_id", how="left")
    m = m[m["provider_id"].notna()].copy()
    tags = m.apply(lambda r: tag_review(r.get("comment"), r.get("rating")), axis=1)
    m["tag"] = [t[0] for t in tags]
    m["sentiment"] = [t[1] for t in tags]

    rows = []
    if provider_id:
        pid = str(provider_id).strip().upper()
        groups = [(pid, m[m["provider_id"] == pid])]
    else:
        groups = list(m.groupby("provider_id"))

    for pid, g in groups:
        if g.empty:
            continue
        p = PROVIDERS_MAP.get(str(pid), {})
        rows.append({
            "provider_id": str(pid),
            "provider_name": p.get("provider_name"),
            "service_id": p.get("service_id"),
            "service_name": p.get("service_name") or SERVICE_NAME.get(str(p.get("service_id"))),
            "category": p.get("category"),
            "catalog_rating": float(p["rating_avg"]) if p.get("rating_avg") is not None and pd.notna(p.get("rating_avg")) else None,
            "calculated_avg_rating": round(float(g["rating"].mean()), 2),
            "review_count": int(len(g)),
            "negative_ratio": round(float((g["sentiment"] == "negative").mean()), 3),
            "top_issue": g["tag"].value_counts().idxmax() if len(g) else None,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["calculated_avg_rating", "review_count"], ascending=[False, False])
    return out if provider_id else out.head(top_n)


# ---------------- Persistence: Tickets & Conversation History ----------------
def _load_json_list(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def _save_json_list(path, items):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def log_conversation(session_id, role, text, meta=None):
    items = _load_json_list(HISTORY_FILE)
    entry = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "session_id": session_id,
        "role": role,
        "text": text,
        "meta": meta or {},
    }
    items.append(entry)
    _save_json_list(HISTORY_FILE, items)
    return entry


def get_conversation_history(limit=50):
    return _load_json_list(HISTORY_FILE)[-limit:]


def generate_ticket(customer_name, transcript, triage):
    items = _load_json_list(TICKETS_FILE)
    ticket_id = f"TKT-{dt.datetime.now().strftime('%Y%m%d')}-{len(items) + 1:04d}"
    ticket = {
        "ticket_id": ticket_id,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "customer_name": customer_name or triage.get("customer_name") or "Unknown Customer",
        "booking_id": triage.get("booking_id"),
        "category": triage.get("category"),
        "priority": triage.get("priority", "medium"),
        "status": "Open",
        "suggested_action": triage.get("suggested_action"),
        "flags": triage.get("context_flags", []),
        "transcript": transcript,
        "policy_hint": triage.get("policy_hint"),
    }
    items.append(ticket)
    _save_json_list(TICKETS_FILE, items)
    return ticket


def get_tickets(limit=50):
    return _load_json_list(TICKETS_FILE)[-limit:]


# ---------------- Intent & Main Handler ----------------
def detect_intent(text):
    t = str(text or "").lower()
    if any(k in t for k in ["refund", "refund chahiye", "paisay wapas", "money back", "overcharged"]):
        return "refund_or_billing", "high"
    if any(k in t for k in ["payment failed", "deducted", "bill payment failed", "auto-reversed"]):
        return "payment_failure", "high"
    if any(k in t for k in ["cancel", "reschedule", "change time", "shift", "kal", "tomorrow evening"]):
        return "reschedule_or_cancel", "medium"
    if any(k in t for k in ["nobody came", "plumber", "late", "adhoora", "incomplete", "rude", "where is my"]):
        return "complaint_missed_or_quality", "high"
    if any(k in t for k in ["rating", "review", "feedback", "stars", "best provider", "top rated"]):
        return "review_or_rating", "low"
    if any(k in t for k in ["available", "slot", "timing", "female tutor", "tutor availability", "doctor visit time"]):
        return "availability_or_presales", "low"
    if any(k in t for k in ["asdfgh", "test test"]) or len(t.strip()) < 3:
        return "spam_test", "ignore"
    return "booking_general", "medium"


def handle_request(transcript, customer_name=None, booking_id=None, session_id="default", create_ticket=True):
    text = str(transcript or "").strip()
    bid = str(booking_id or "").strip().upper() or extract_booking_id(text)
    category, priority = detect_intent(text)
    booking = get_booking_details(bid) if bid else None
    flags = []

    if booking:
        if not customer_name:
            customer_name = booking.get("customer_name")
        pid = booking.get("provider_id")
        prov = PROVIDERS_MAP.get(pid, {}) if pid else {}
        if prov and booking.get("area") and booking["area"] not in prov.get("areas_list", []):
            flags.append("provider_area_mismatch")

        pay = booking.get("payment")
        if pay and booking.get("quoted_price_pkr") and pay.get("amount_pkr"):
            if pay["amount_pkr"] > booking["quoted_price_pkr"]:
                flags.append("payment_amount_above_quote")
        if pay and pay.get("is_flagged_fraud") == 1:
            flags.append("payment_flagged_fraud")
        if booking.get("latest_review") and booking["latest_review"].get("sentiment") == "negative":
            flags.append("negative_review_on_same_booking")

    service_kw = [
        ("electricity bill", "S011"), ("gas bill", "S014"), ("internet bill", "S013"),
        ("ac repair", "S001"), ("plumber", "S003"), ("electrician", "S002"),
        ("cleaning", "S004"), ("gp consultation", "S007"), ("doctor", "S007"),
        ("lab test", "S008"), ("dental", "S010"), ("math tutor", "S015"),
        ("quran", "S016"), ("coding", "S017"),
    ]
    claimed_sid = next((sid for kw, sid in service_kw if kw in text.lower()), None)
    if booking and claimed_sid and booking.get("service_id") and claimed_sid != booking["service_id"]:
        flags.append("service_mismatch")

    suggested_action = "agent_review"
    policy_hint = ""

    if category == "spam_test":
        suggested_action = "close_as_test"
        priority = "ignore"
        policy_hint = "Spam/test request: close as test."
    elif booking and booking.get("status") == "No-show" and "refund" in text.lower():
        suggested_action = "auto_approve_full_refund"
        policy_hint = "No-show: full refund if provider did not arrive within 60 minutes of booked slot."
    elif category == "refund_or_billing":
        if "payment_flagged_fraud" in flags:
            suggested_action = "escalate_fraud_team"
        elif "service_mismatch" in flags:
            suggested_action = "escalate_service_mismatch"
        elif "payment_amount_above_quote" in flags:
            suggested_action = "refund_overcharge_difference"
        elif booking and booking.get("refund_eligible") == "Yes":
            suggested_action = "auto_approve_or_verify_refund"
        else:
            suggested_action = "agent_review_refund"
        policy_hint = (
            "Refunds: No-show full refund; incomplete work up to 50% after 48h review; "
            "completed/rated not refundable after 7 days (3–5 days Raast/wallet, 7 days Card)."
        )
    elif category == "payment_failure":
        suggested_action = "verify_gateway_auto_reversal_24h"
        policy_hint = "Payments: if money was deducted but payment failed, it is auto-reversed within 24 hours; otherwise support escalates."
    elif category == "reschedule_or_cancel":
        suggested_action = "offer_free_reschedule_if_gt_2h"
        policy_hint = "Cancellation/reschedule: free up to 2 hours before slot. Late cancellation fee PKR 200 for Home Services; none for Health or Education."
    elif category == "complaint_missed_or_quality":
        suggested_action = "open_complaint_ticket_and_verify"
        policy_hint = "Complaints/No-show: full refund if provider >60 min late; partial up to 50% for incomplete work after support review within 48h."
    elif category == "availability_or_presales":
        suggested_action = "check_availability_and_offer_slots"
        policy_hint = "Safety: Verified providers passed ID checks. Female provider for home visits where available (no gender column in providers data — confirm manually)."
    elif category == "review_or_rating":
        suggested_action = "show_review_sentiment_and_provider_rating"
        policy_hint = "Review & rating analysis from customer feedback (English/Roman Urdu) and provider ratings."

    triage = {
        "booking_id": bid,
        "customer_name": customer_name,
        "category": category,
        "priority": priority,
        "suggested_action": suggested_action,
        "context_flags": sorted(set(flags)),
        "policy_hint": policy_hint,
    }

    if category == "refund_or_billing" and bid:
        triage["refund_guidance"] = get_refund_guidance(bid, text)

    review_info = analyze_reviews(booking_id=bid) if bid else None
    provider_rating_info = None
    if booking and booking.get("provider_id"):
        df_pr = calculate_provider_ratings(provider_id=booking["provider_id"])
        provider_rating_info = df_pr.to_dict(orient="records") if not df_pr.empty else []

    ticket = None
    if create_ticket and category != "spam_test" and priority in ("high", "medium"):
        ticket = generate_ticket(customer_name, text, triage)

    lines = [
        "**Sahulat AI Support Response**",
        f"- **Intent:** `{category}` | **Priority:** `{priority}`",
    ]
    if booking:
        lines.append(
            f"- **Booking `{booking['booking_id']}`:** {booking['service_name']} "
            f"(PKR {booking['quoted_price_pkr']}) | Status: **{booking['status']}** | "
            f"Provider: {booking['provider_name'] or booking['provider_id']} | Area: {booking['area']}"
        )
        pay = booking.get("payment")
        if pay:
            lines.append(
                f"- **Payment:** {pay['method']} PKR {pay['amount_pkr']} (fraud flag: {pay['is_flagged_fraud']})"
            )
    elif bid:
        lines.append(f"- **Booking `{bid}`:** Not found in clean lookup/bookings.")

    if triage["context_flags"]:
        lines.append(f"- **Flags:** `{', '.join(triage['context_flags'])}`")
    if policy_hint:
        lines.append(f"- **Policy guidance:** {policy_hint}")
    if ticket:
        lines.append(f"- **Support Ticket Created:** `{ticket['ticket_id']}` ({ticket['priority']} priority)")

    response_text = "\n".join(lines)

    log_conversation(session_id, "user", text, {"booking_id": bid})
    log_conversation(session_id, "assistant", response_text, {"ticket_id": ticket["ticket_id"] if ticket else None})

    return {
        "reply_text": response_text,
        "triage": triage,
        "booking": booking,
        "ticket": ticket,
        "review_analysis": review_info,
        "provider_rating_analysis": provider_rating_info,
    }


def search_faq(q):
    txt = DATA.get("faq_text", "")
    if not txt:
        return []
    sections, heading, buf = [], "General", []
    for line in txt.splitlines():
        if line.strip().startswith("#"):
            if buf:
                sections.append({"heading": heading, "text": "\n".join(buf).strip()})
            heading = line.strip().lstrip("#").strip()
            buf = []
        else:
            buf.append(line)
    if buf:
        sections.append({"heading": heading, "text": "\n".join(buf).strip()})

    tokens = [t for t in re.split(r"[^a-z0-9]+", str(q).lower()) if len(t) > 2]
    scored = []
    for s in sections:
        hay = (s["heading"] + " " + s["text"]).lower()
        sc = sum(hay.count(t) for t in tokens)
        if sc > 0:
            scored.append({**s, "score": sc})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:3]