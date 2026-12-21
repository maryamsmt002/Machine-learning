 # 🛍️ Sahulat AI — Voice & Support Assistant

**FemHack 2026 Project**  
An end-to-end AI-powered support, booking, refund, fraud-check, and review-analysis assistant built for Karachi's everyday services platform (Sahulat).

🔗 **Live Deployed App:** [https://machine-learning-8oepezwzq2dbggiyz3wvbt.streamlit.app](https://machine-learning-8oepezwzq2dbggiyz3wvbt.streamlit.app)  
📦 **Repository:** [https://github.com/maryamsmt002/Machine-learning](https://github.com/maryamsmt002/Machine-learning)

---

## 🚀 Key Features

- 🎙️ **Voice Assistance:** Record or upload audio; transcribes using **OpenAI Whisper**.
- ✏️ **Editable Transcripts:** Review and edit the transcript before submitting.
- 🔊 **Text & Voice Responses:** Get replies in text and audio (**gTTS**) in English or Urdu/Roman Urdu.
- 📅 **Booking Management:** Retrieves booking status, service details, provider info, and payments.
- 🛡️ **Fraud & Overcharge Detection (ML):** Trained **Random Forest** model flags suspicious payments (`is_flagged_fraud`) using amount vs. quoted price and service price ranges.
- 💸 **Refund Assistance:** Policy-grounded refund guidance from `sahulat_policies_faq.md` (full refund for No-show, partial up to 50% for incomplete work, etc.).
- 📝 **Complaint Management:** Generates prioritized support tickets (`TKT-YYYYMMDD-XXXX`) with suggested agent actions and mismatch flags.
- ⭐ **Review Analysis:** Sentiment & issue-tag detection for English + Roman Urdu comments.
- 🏆 **Provider Ratings:** Calculates provider scores and negative ratios from customer reviews.
- 📚 **Conversation & Ticket History:** Persists chat logs and generated tickets.
- 🔍 **Provider & Availability Search:** Finds verified, top-rated providers with open slots.
- ❓ **Policy FAQ Search:** Keyword-based grounded answers from policy documents.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Web UI / Deployment:** Streamlit Community Cloud, Gradio, Flask
- **Machine Learning:** scikit-learn (`RandomForestClassifier`), joblib
- **Voice AI:** OpenAI Whisper (STT), gTTS (TTS)
- **Data Processing:** Pandas, NumPy, OpenPyXL
- **Data Pack:** Synthetic FemHack 2026 Sahulat clean data (`bookings.csv`, `payments.csv`, `services.csv`, `providers.csv/json`, `customers.csv`, `reviews.csv`, `provider_availability.csv`, `bookings_lookup.xlsx`, `customer_requests.xlsx`, `sahulat_policies_faq.md`)

---

## 📂 Project Structure

```text
Sahulat AI/
├── clean/                         # Clean Sahulat data pack (CSV/XLSX/JSON/MD)
├── templates/
│   └── index.html                 # Green Sahulat dashboard (Flask UI)
├── app.py                         # Gradio voice + support UI
├── flask_api.py                   # Flask REST API + voice routes
├── streamlit_app.py               # Streamlit Cloud deployed application
├── support_engine.py              # Core logic: bookings, refunds, tickets, reviews, ratings, FAQ
├── voice_utils.py                 # Whisper transcription + gTTS voice output
├── train_model.py                 # Trains fraud detection model → sahulat_model.joblib
├── requirements.txt               # Python dependencies
├── packages.txt                   # System dependencies (ffmpeg for Whisper)
├── .gitignore
└── README.md
⚙️ Local Setup & Run

1. Clone the repository

```bash
git clone https://github.com/maryamsmt002/Machine-learning.git
cd Machine-learning
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

(For Whisper on Linux/Colab also install ffmpeg: apt-get install -y ffmpeg)

3. Train the fraud detection model

```bash
python train_model.py
```

This creates sahulat_model.joblib.

4. Run the Streamlit app (recommended)

```bash
streamlit run streamlit_app.py
```

5. Optional — Run Gradio app or Flask UI

```bash
python app.py          # Gradio interface
python flask_api.py    # Flask API + green dashboard at http://127.0.0.1:5000
```

---

🧠 How the Fraud ML Model Works

· Target: payments.is_flagged_fraud (~1.16% positives — highly imbalanced)
· Training data: payments.csv joined with bookings.csv and services.csv
· Key engineered features:
  · amount_to_quoted_ratio
  · amount_to_service_max_ratio
  · above_service_max, below_service_min
  · payment_delay_hours, paid_hour, paid_dow
  · method, channel, area, category
· Model: Random Forest with class_weight="balanced_subsample", tuned threshold for F1.
· Example caught cases:
  · B000383: Lab Test at Home (max PKR 6,000) paid PKR 37,040 → flagged fraud
  · B000532: Mobile Top-up quoted PKR 270 paid PKR 1,350 → flagged via ratio

  | Request | Booking ID | Expected result |
|---|---|---|
| `Kaam adhoora chhor diya, refund chahiye` | `B003628` | Refund guidance + service mismatch + negative review flag |
| `My plumber booking B001995 was for today 3pm and nobody came.` | `B001995` | Complaint triage + service mismatch (`Electrician` vs plumber) |
| `I was charged more than the quoted price for booking B003156.` | `B003156` | Overcharge flag + fraud/billing action |
| `Do you have a female math tutor in Gulshan for grade 9?` | *(blank)* | Pre-sales suggestions (`S015 Home Tutor (Math)`) + manual gender note |
| `test test` | *(blank)* | `spam_test` → priority `ignore`, `close_as_test` |


👩‍💻 Author

Maryam — FemHack 2026
GitHub: @maryamsmt002
