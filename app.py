import streamlit as st
import pickle
import sqlite3
from datetime import datetime

# -------------------------------
# Load ML Model and Vectorizer
# -------------------------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# -------------------------------
# Create Database and Table
# -------------------------------
def create_db():
    conn = sqlite3.connect("truthshield.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            news_text TEXT,
            prediction TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

create_db()

# -------------------------------
# Save Prediction to Database
# -------------------------------
def save_prediction(news, result):
    conn = sqlite3.connect("truthshield.db")
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO predictions (news_text, prediction, timestamp)
        VALUES (?, ?, ?)
    """, (news, result, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🛡️ TruthShield – Fake News Detector")
st.write("Enter a news article to check whether it is **Fake or Real**.")
st.warning(
    "⚠️ This model is trained on general news articles and may not accurately classify corporate or factual statements."
)

news_text = st.text_area("📰 News Text")

# -------------------------------
# Prediction Button
# -------------------------------
if st.button("Check News"):
    if news_text.strip() == "":
        st.warning("Please enter some news text.")
    else:
        transformed_text = vectorizer.transform([news_text])
        prediction = model.predict(transformed_text)[0]

        if prediction == 1:
            result = "REAL NEWS"
            st.success("✅ REAL NEWS")
        else:
            result = "FAKE NEWS"
            st.error("❌ FAKE NEWS")

        save_prediction(news_text, result)

# -------------------------------
# Show History
# -------------------------------
st.subheader("📜 Prediction History")

if st.button("Show History"):
    conn = sqlite3.connect("truthshield.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM predictions ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()

    if rows:
        for row in rows:
            st.write(f"🕒 {row[3]}")
            st.write(f"📰 {row[1]}")
            st.write(f"🔍 Result: {row[2]}")
            st.markdown("---")
    else:
        st.info("No predictions yet.")
