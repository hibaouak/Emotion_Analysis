
import joblib

from pathlib import Path
from src.preprocessing import preprocess_v2


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model_improved.pkl"


# Chargement du modèle amélioré
model = joblib.load(MODEL_PATH)


EMOTIONS = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}


def predict_emotion(text):

    if not text.strip():
        return "Please enter a text."

    processed_text = preprocess_v2(text)

    if not processed_text.strip():
        return "No meaningful text detected."

    prediction = model.predict([processed_text])[0]

    return EMOTIONS[int(prediction)]
