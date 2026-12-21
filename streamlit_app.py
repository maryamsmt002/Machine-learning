import os
import uuid
import streamlit as st
import pandas as pd

import support_engine as se
import voice_utils

st.set_page_config(page_title="Sahulat AI", page_icon="🛍️", layout="wide")

SESSION_ID = "streamlit_" + uuid.uuid4().hex[:6]

st.markdown("""
<style>
  .main-title { font-size: 30px; font-weight: 800; color: #0b8a5f; }
  .sub { color: #557066; margin-bottom: 18px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🛍️ Sahulat AI — Voice & Support Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">FemHack 2026 · Whisper voice · Policy refunds · Fraud ML · Tickets · Reviews · Ratings</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎙️ Voice & Text Assistant",
    "📅 Booking & Refund",
    "📝 Tickets & 📚 History",
    "⭐ Reviews & 🏆 Ratings",
    "❓ Policy FAQ"
])

# ---------------- Tab 1: Voice & Text ----------------
with tab1:
    st.subheader("Ask Sahulat Assist")
    audio_file = st.file_uploader("🎙️ Upload audio", type=["wav", "mp3", "m4a", "webm", "ogg"])
    recorded_audio = None
    try:
        recorded_audio = st.audio_input("🎙️ Or record your voice")
    except Exception:
        pass

    transcript = st.session_state.get("transcript", "")

    if st.button("1. Transcribe with Whisper") and (audio_file or recorded_audio):
        src = audio_file if audio_file else recorded_audio
        os.makedirs("audio_output", exist_ok=True)
        tmp_path = os.path.join("audio_output", f"upload_{uuid.uuid4().hex[:8]}.wav")
        with open(tmp_path, "wb") as f:
            f.write(src.read())
        res = voice_utils.transcribe_audio(tmp_path, model_size="base")
        if res["ok"]:
            transcript = res["text"]
            st.session_state["transcript"] = transcript
            st.success(f"Transcribed ({res['language'] or 'auto'}) — edit below if needed.")
        else:
            st.error(f"Transcription failed: {res['error']}")

    col1, col2 = st.columns([3, 1])
    with col1:
        msg = st.text_area("✏️ Editable Transcript / Type your request", value=transcript, height=100)
    with col2:
        booking_id = st.text_input("Booking ID (optional)", placeholder="e.g. B003628")
        customer_name = st.text_input("Customer Name (optional)")
        voice_reply = st.checkbox("🔊 Voice Response", value=True)
        lang = st.selectbox("Language", ["en", "ur"])

    if st.button("2. Submit Request", type="primary"):
        if not msg.strip():
            st.warning("Please record/transcribe or type your request first.")
        else:
            out = se.handle_request(
                transcript=msg,
                customer_name=customer_name or None,
                booking_id=booking_id or None,
                session_id=SESSION_ID,
                create_ticket=True,
            )
            st.markdown("### Response")
            st.markdown(out["reply_text"])
            with st.expander("Structured Result"):
                st.json(out)

            if voice_reply:
                audio_path, err = voice_utils.text_to_speech(out["reply_text"], lang=lang)
                if audio_path:
                    st.audio(audio_path)

# ---------------- Tab 2: Booking & Refund ----------------
with tab2:
    st.subheader("Booking Lookup + Refund Guidance + Fraud Check")
    bid = st.text_input("Enter Booking ID", placeholder="e.g. B000042 / B003628 / B000383")
    if st.button("Lookup Booking"):
        b = se.get_booking_details(bid)
        if not b:
            st.error("Booking not found.")
        else:
            st.json({
                "booking": b,
                "refund_guidance": se.get_refund_guidance(bid, ""),
                "fraud_check": se.predict_fraud_for_booking(bid),
            })

# ---------------- Tab 3: Tickets & History ----------------
with tab3:
    st.subheader("Support Tickets")
    tickets = se.get_tickets(100)
    if tickets:
        st.dataframe(pd.DataFrame(tickets), use_container_width=True)
    else:
        st.info("No tickets yet — ask a question in the Assistant tab.")

    st.subheader("Conversation History")
    history = se.get_conversation_history(100)
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True)
    else:
        st.info("No conversation history yet.")

# ---------------- Tab 4: Reviews & Provider Ratings ----------------
with tab4:
    st.subheader("Review Sentiment Analysis")
    col1, col2 = st.columns(2)
    with col1:
        rv_bid = st.text_input("Booking ID (optional)", key="rv_bid", placeholder="B003628")
    with col2:
        rv_pid = st.text_input("Provider ID (optional)", key="rv_pid", placeholder="P0161")
    if st.button("Analyze Reviews"):
        st.json(se.analyze_reviews(booking_id=rv_bid or None, provider_id=rv_pid or None))

    st.subheader("Provider Ratings from Reviews")
    pr_pid = st.text_input("Provider ID (blank = Top 25)", key="pr_pid", placeholder="P0161")
    if st.button("Calculate Provider Ratings"):
        df = se.calculate_provider_ratings(provider_id=pr_pid or None, top_n=25)
        if df.empty:
            st.info("No review ratings found.")
        else:
            st.dataframe(df, use_container_width=True)

# ---------------- Tab 5: Policy FAQ ----------------
with tab5:
    st.subheader("Sahulat Policy FAQ")
    q = st.text_input("Ask a policy question", placeholder="refund no-show or late cancellation fee")
    if q:
        matches = se.search_faq(q)
        if not matches:
            st.info("No matching policy section found.")
        else:
            for m in matches:
                st.markdown(f"**{m['heading']}**")
                st.write(m["text"])
                st.divider()
