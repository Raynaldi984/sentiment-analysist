import os
import joblib
import gradio as gr

# Path ke file ini (app.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Path ke model
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "sentiment_model.pkl")

print("DEBUG MODEL PATH:", MODEL_PATH)

# Load model
model = joblib.load(MODEL_PATH)

def predict(text):
    pred = model.predict([text])[0]
    return "Positive" if pred == 1 else "Negative"

ui = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="Input Text"),
    outputs=gr.Textbox(label="Predicted Sentiment"),
    title="Sentiment Analysis App",
    description="Masukkan kalimat untuk menganalisis sentiment (positive/negative)."
)

ui.launch()
