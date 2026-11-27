
import streamlit as st
import pandas as pd
import html

from pathlib import Path

from src.preprocessing import preprocess_v2
from src.prediction import predict_emotion

from src.history import (
    load_history,
    save_analysis,
    clear_history
)


# ======================================
# CONFIGURATION
# ======================================

st.set_page_config(
    page_title="EmotionAI",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# Chargement du CSS
css_path = BASE_DIR / "assets" / "style.css"

with open(css_path, encoding="utf-8") as f:

    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )


# ======================================
# INFORMATIONS SUR LES EMOTIONS
# ======================================

emotions = {
    "Joy": ("😊", "#EAB308"),
    "Sadness": ("😢", "#3B82F6"),
    "Love": ("❤️", "#EC4899"),
    "Anger": ("😡", "#EF4444"),
    "Fear": ("😨", "#8B5CF6"),
    "Surprise": ("😲", "#F97316")
}


# ======================================
# NAVIGATION
# ======================================

with st.sidebar:

    st.title("🧠 EmotionAI")

    st.caption("Intelligent Emotion Analysis")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🔍 Emotion Detection",
            "📋 History",
            "📊 Model Performance",
            "ℹ️ About"
        ]
    )

    st.divider()

    st.success("SVM Model Active")

    st.caption("Academic Project | 2026-2027")


# ======================================
# DASHBOARD
# ======================================

if page == "🏠 Dashboard":

    history = load_history()

    st.markdown("""
    <div class="hero">
        <h1>Understand human emotions.</h1>
        <p>
            Discover the emotions behind your words
            using Artificial Intelligence,
            Natural Language Processing and Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Analyses", len(history))
    col2.metric("Emotion Classes", "6")
    col3.metric("Validation Accuracy", "90.95%")
    col4.metric("Validation F1-score", "88.39%")

    st.divider()

    st.subheader("Supported Emotions")

    cols = st.columns(3)

    for i, (emotion, info) in enumerate(emotions.items()):

        emoji, color = info

        with cols[i % 3]:

            st.markdown(
                f"""
                <div class="emotion-card">
                    <div style="font-size:40px;">
                        {emoji}
                    </div>
                    <h3 style="color:{color};">
                        {emotion}
                    </h3>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.subheader("Emotion Distribution")

    if not history.empty:

        distribution = (
            history["Emotion"]
            .value_counts()
            .reindex(emotions.keys(), fill_value=0)
        )

        st.bar_chart(distribution)

        st.subheader("Recent Analyses")

        st.dataframe(
            history.tail(5).iloc[::-1],
            hide_index=True,
            use_container_width=True
        )

    else:

        st.info("No analyses recorded yet.")


# ======================================
# EMOTION DETECTION
# ======================================

elif page == "🔍 Emotion Detection":

    st.title("🔍 Emotion Detection")

    st.write(
        "Enter an English text to discover "
        "its dominant emotion."
    )

    text = st.text_area(
        "Your text",
        placeholder="Write something here...",
        height=200
    )

    col1, col2 = st.columns(2)

    col1.caption(f"Words: {len(text.split())}")
    col2.caption(f"Characters: {len(text)}")

    save_to_history = st.checkbox(
        "Save this analysis to history",
        value=True
    )

    st.caption(
        "Saved texts are stored locally in a CSV file."
    )

    if st.button(
        "✨ Analyze Emotion",
        use_container_width=True
    ):

        if not text.strip():

            st.warning("Please enter a text.")

        else:

            with st.spinner("Analyzing your text..."):

                emotion = predict_emotion(text)

                if emotion in emotions:

                    emoji, color = emotions[emotion]

                    if save_to_history:
                        save_analysis(text, emotion)

                    st.markdown(
                        f"""
                        <div class="result-card"
                             style="border:2px solid {color};">

                            <div class="result-emoji">
                                {emoji}
                            </div>

                            <p>Detected Emotion</p>

                            <div class="result-name"
                                 style="color:{color};">
                                {emotion}
                            </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    if save_to_history:
                        st.success("Analysis saved successfully.")

                    with st.expander("Preprocessed Text"):

                        st.write(preprocess_v2(text))

                else:

                    st.warning(emotion)


# ======================================
# HISTORY
# ======================================

elif page == "📋 History":

    st.title("📋 Analysis History")

    st.write(
        "Explore your previous emotion analyses."
    )

    history = load_history()

    if history.empty:

        st.info("No analyses available.")

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Analyses", len(history))

        dominant = history["Emotion"].mode()[0]

        col2.metric("Most Frequent Emotion", dominant)

        col3.metric(
            "Detected Classes",
            history["Emotion"].nunique()
        )

        st.divider()

        # Filtres
        col1, col2 = st.columns(2)

        with col1:

            selected_emotion = st.selectbox(
                "Filter by emotion",
                ["All"] + list(emotions.keys())
            )

        with col2:

            search = st.text_input(
                "Search in texts",
                placeholder="Enter a keyword..."
            )

        filtered = history.copy()

        if selected_emotion != "All":

            filtered = filtered[
                filtered["Emotion"] == selected_emotion
            ]

        if search.strip():

            filtered = filtered[
                filtered["Text"].str.contains(
                    search,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

        st.caption(
            f"{len(filtered)} analysis(es) found"
        )

        st.dataframe(
            filtered.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Emotion Statistics")

        distribution = (
            history["Emotion"]
            .value_counts()
            .reindex(emotions.keys(), fill_value=0)
        )

        st.bar_chart(distribution)

        st.divider()

        # Export CSV
        st.download_button(
            label="⬇️ Export filtered history (CSV)",
            data=filtered.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="emotion_history.csv",
            mime="text/csv"
        )

        # Suppression avec confirmation
        with st.expander("Delete History"):

            confirm = st.checkbox(
                "I confirm the deletion of all analyses."
            )

            if st.button(
                "🗑️ Clear History",
                disabled=not confirm
            ):

                clear_history()

                st.rerun()


# ======================================
# MODEL PERFORMANCE
# ======================================

elif page == "📊 Model Performance":

    st.title("📊 Model Performance")

    st.subheader("Improved SVM — Validation Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "90.95%", "+1.50 pts")
    col2.metric("Precision", "87.67%", "+2.13 pts")
    col3.metric("Recall", "89.31%", "+1.52 pts")
    col4.metric("F1-score", "88.39%", "+1.82 pts")

    st.caption(
        "Macro-averaged metrics, compared with "
        "the previous optimized SVM on validation data."
    )

    st.divider()

    st.subheader("Model Improvement")

    comparison = pd.DataFrame({
        "Previous SVM": [
            0.8945, 0.8554, 0.8779, 0.8657
        ],
        "Improved SVM": [
            0.9095, 0.8767, 0.8931, 0.8839
        ]
    }, index=[
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ])

    st.bar_chart(comparison)

    st.divider()

    # Graphiques générés dans les notebooks
    charts = {
        "Preprocessing Comparison":
            "preprocessing_comparison.png",

        "TF-IDF Optimization":
            "tfidf_optimization.png",

        "Improved Models Comparison":
            "improved_models_comparison.png",

        "Test Set Comparison":
            "final_comparison.png"
    }

    for title, filename in charts.items():

        path = (
            BASE_DIR
            / "results"
            / "improvement"
            / filename
        )

        if path.exists():

            st.subheader(title)

            st.image(str(path))

    st.info(
        "The model can make mistakes, especially "
        "on long or emotionally ambiguous texts."
    )


# ======================================
# ABOUT
# ======================================

elif page == "ℹ️ About":

    st.title("ℹ️ About EmotionAI")

    st.markdown("""
    <div class="hero">
        <h1>EmotionAI</h1>
        <p>
            An intelligent emotion classification system
            based on Natural Language Processing
            and Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Objective")

    st.write(
        "Detect and classify emotions expressed "
        "in English texts."
    )

    st.subheader("Technologies")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Natural Language Processing
    - TF-IDF
    - Support Vector Machine
    - Streamlit
    - CSS
    """)

    st.subheader("Dataset")

    st.write(
        "Hugging Face Emotion Dataset — "
        "20,000 original texts and 6 emotion classes."
    )

    st.subheader("Selected Model")

    st.success("SVM V2 — Optimized TF-IDF")

    st.subheader("Application Features")

    st.markdown("""
    - Automatic emotion detection
    - Text preprocessing
    - Persistent analysis history
    - Emotion statistics
    - Search and filtering
    - CSV export
    - Model performance dashboard
    """)


# ======================================
# FOOTER
# ======================================

st.divider()

st.markdown("""
<div class="footer">
    EmotionAI © 2026 |
    Machine Learning & NLP |
    Academic Project
</div>
""", unsafe_allow_html=True)
