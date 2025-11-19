from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import pickle
import os
import uvicorn

app = FastAPI()

# Serve static files if needed
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Run train.py first to generate model.pkl")

with open(MODEL_PATH, "rb") as f:
    vectorizer, model = pickle.load(f)

# Home page with form
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
    <head>
        <title>Fake News Detection</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                text-align: center;
                margin-top: 50px;
                background-color: #f7f7f7;
            }
            h1 {
                color: #333;
            }
            textarea {
                width: 80%;
                padding: 10px;
                font-size: 16px;
            }
            input[type=submit] {
                padding: 10px 20px;
                font-size: 16px;
                background-color: #007BFF;
                color: white;
                border: none;
                border-radius: 5px;
                cursor: pointer;
            }
            input[type=submit]:hover {
                background-color: #0056b3;
            }
        </style>
    </head>
    <body>
        <h1>Fake News Detection</h1>
        <form action="/predict" method="post">
            <textarea name="text" rows="5" cols="60" placeholder="Enter a statement..."></textarea><br><br>
            <input type="submit" value="Check News">
        </form>
    </body>
    </html>
    """

# Prediction endpoint
@app.post("/predict", response_class=HTMLResponse)
async def predict(text: str = Form(...)):
    if not text.strip():
        return "<h2 style='color:red'>Please enter a statement!</h2><a href='/'>Go Back</a>"

    X_input = vectorizer.transform([text])
    prediction = model.predict(X_input)[0]
    color = "green" if prediction == "real" else "red"
    
    return f"""
    <html>
    <head>
        <title>Prediction Result</title>
    </head>
    <body>
        <h2 style="color:{color}">Prediction: {prediction.upper()}</h2>
        <a href="/">Try Another Statement</a>
    </body>
    </html>
    """

# Run app
if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
