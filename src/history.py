
import pandas as pd

from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent.parent

HISTORY_PATH = BASE_DIR / "data" / "history.csv"

HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

COLUMNS = ["Date", "Text", "Emotion"]


# Charger l'historique
def load_history():

    if HISTORY_PATH.exists():
        return pd.read_csv(HISTORY_PATH)

    return pd.DataFrame(columns=COLUMNS)


# Enregistrer une analyse
def save_analysis(text, emotion):

    history = load_history()

    new_analysis = pd.DataFrame([{
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Text": text,
        "Emotion": emotion
    }])

    history = pd.concat(
        [history, new_analysis],
        ignore_index=True
    )

    history.to_csv(
        HISTORY_PATH,
        index=False,
        encoding="utf-8"
    )


# Supprimer l'historique
def clear_history():

    pd.DataFrame(columns=COLUMNS).to_csv(
        HISTORY_PATH,
        index=False
    )
