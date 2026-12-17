import uuid
import gradio as gr
import pandas as pd

import voice_utils
import support_engine as se

SESSION_ID = f"session_{uuid.uuid4().hex[:6]}"


def ui_transcribe(audio_path, model_size, lang_choice):
    res = voice_utils.transcribe_audio(audio_path, model_size=model_size, language=lang_choice)
    if not res["ok"]:
        return "", f"❌ Transcription error: {res['error']}"
    return res["text"], f"✅ Transcribed ({res['language'] or 'auto'}) — edit text before submitting."


def ui_submit_request(transcript, customer_name, booking_id, voice_reply, lang_choice):
    if not str(transcript or "").strip():
        return "⚠️ Please record/transcribe or type your request first.", {}, None
    out = se.handle_request(
        transcript=transcript,
        customer_name=customer_name or None,
        booking_id=booking_id or None,
        session_id=SESSION_ID,
        create_ticket=True,
    )
    audio_out = None
    if voice_reply:
        tts_lang = "ur" if str(lang_choice).lower().startswith("ur") else "en"
        audio_out, _ = voice_utils.text_to_speech(out["reply_text"], lang=tts_lang)
    return out["reply_text"], out, audio_out


def ui_lookup(booking_id):
    b = se.get_booking_details(booking_id)
    if not b:
        return {}, "Booking not found."
    rg = se.get_refund_guidance(booking_id, "")
    fraud = se.predict_fraud_for_booking(booking_id)
    return {"booking": b, "refund_guidance": rg, "fraud_check": fraud}, "Loaded."


def ui_provider_ratings(provider_id):
    df = se.calculate_provider_ratings(provider_id=provider_id or None, top_n=25)
    return df


def ui_reviews(booking_id, provider_id):
    return se.analyze_reviews(booking_id=booking_id or None, provider_id=provider_id or None)


def ui_tickets():
    t = se.get_tickets(100)
    if t:
        return pd.DataFrame(t)
    return pd.DataFrame(columns=["ticket_id", "created_at", "customer_name", "booking_id", "category", "priority", "status"])


def ui_history():
    h = se.get_conversation_history(100)
    if h:
        return pd.DataFrame(h)
    return pd.DataFrame(columns=["timestamp", "session_id", "role", "text"])


with gr.Blocks(title="Sahulat AI Support Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🛍️ Sahulat AI — Voice & Support Assistant\n"
        "FemHack 2026 · Whisper + Policy Grounding + Tickets + Reviews + Provider Ratings"
    )

    with gr.Tab("🎙️ Voice & Text Assistant"):
        with gr.Row():
            audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="🎙️ Record or Upload Audio")
            with gr.Column():
                whisper_model = gr.Dropdown(["tiny", "base", "small"], value="base", label="Whisper Model")
                lang_choice = gr.Dropdown(["auto", "en", "ur"], value="auto", label="Language Hint")
                transcribe_btn = gr.Button("1. Transcribe with Whisper")
        transcript_status = gr.Markdown("Upload/record audio and click Transcribe.")
        transcript_box = gr.Textbox(
            label="✏️ Editable Transcript (review/edit before submitting)",
            lines=4,
            placeholder="Transcribed text or type here...",
        )
        with gr.Row():
            customer_name = gr.Textbox(label="Customer Name (optional)", placeholder="e.g. Danish Memon")
            booking_id = gr.Textbox(label="Booking ID (optional)", placeholder="e.g. B003628")
            voice_reply = gr.Checkbox(label="🔊 Voice Response", value=True)
        submit_btn = gr.Button("2. Submit Request", variant="primary")
        reply_md = gr.Markdown("—")
        with gr.Row():
            reply_audio = gr.Audio(label="🔊 Voice Response", type="filepath")
            reply_json = gr.JSON(label="Structured Result")

        transcribe_btn.click(ui_transcribe, [audio_in, whisper_model, lang_choice], [transcript_box, transcript_status])
        submit_btn.click(
            ui_submit_request,
            [transcript_box, customer_name, booking_id, voice_reply, lang_choice],
            [reply_md, reply_json, reply_audio],
        )

    with gr.Tab("📅 Booking & 💸 Refund"):
        bid_in = gr.Textbox(label="Booking ID", placeholder="B000042")
        btn_lookup = gr.Button("Lookup Booking + Refund Guidance")
        lookup_json = gr.JSON(label="Booking, Refund & Fraud")
        lookup_msg = gr.Markdown("—")
        btn_lookup.click(ui_lookup, [bid_in], [lookup_json, lookup_msg])

    with gr.Tab("📝 Tickets & 📚 History"):
        with gr.Row():
            btn_tickets = gr.Button("Refresh Support Tickets")
            btn_history = gr.Button("Refresh Conversation History")
        tickets_table = gr.Dataframe(label="Support Tickets")
        history_table = gr.Dataframe(label="Conversation History")
        btn_tickets.click(ui_tickets, [], [tickets_table])
        btn_history.click(ui_history, [], [history_table])

    with gr.Tab("⭐ Review Analysis & 🏆 Provider Ratings"):
        with gr.Row():
            rv_bid = gr.Textbox(label="Booking ID (optional)", placeholder="B003628")
            rv_pid = gr.Textbox(label="Provider ID (optional)", placeholder="P0161")
        btn_rev = gr.Button("Analyze Reviews")
        rev_out = gr.JSON(label="Review Analysis")
        btn_rev.click(ui_reviews, [rv_bid, rv_pid], [rev_out])

        pr_pid = gr.Textbox(label="Provider ID (leave blank for Top providers)", placeholder="P0161")
        btn_pr = gr.Button("Calculate Provider Ratings from Reviews")
        pr_table = gr.Dataframe(label="Provider Ratings")
        btn_pr.click(ui_provider_ratings, [pr_pid], [pr_table])

    with gr.Tab("❓ Policy FAQ"):
        faq_q = gr.Textbox(label="Ask Policy Question", placeholder="refund no-show or late cancellation fee")
        faq_btn = gr.Button("Search Policy")
        faq_out = gr.JSON(label="Matched Policy Sections")
        faq_btn.click(se.search_faq, [faq_q], [faq_out])


if __name__ == "__main__":
    demo.launch(share=True, debug=False)