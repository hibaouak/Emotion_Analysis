from src.preprocessing import preprocess_v2
from src.prediction import predict_emotion

texts = [
    "I feel very happy and excited today",
    "I feel lonely and depressed",
    "I love you so much",
    "I am really angry and frustrated",
    "I am scared and nervous",
    "I am amazed by this unexpected news"
]

for text in texts:

    print("Original :", text)

    print("Preprocessed :", preprocess_v2(text))

    print("Prediction :", predict_emotion(text))

    print("-" * 60)