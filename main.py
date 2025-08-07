from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
import torch
from clean import clean_data
from fastapi.middleware.cors import CORSMiddleware
import os
from fastapi import FastAPI, Request

app = FastAPI()

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Replace this with your checkpoint directory
checkpoint_path = "./checkpoint"

# Load the best model
model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path, ignore_mismatched_sizes=True, num_labels=3)

# Load the tokenizer from the original pretrained model
tokenizer = AutoTokenizer.from_pretrained("Davlan/xlm-roberta-base-finetuned-yoruba")

def tokenise(text):
    # Tokenize
    test_encodings = tokenizer(text, padding=True, truncation=True, return_tensors="pt")

    return test_encodings

def predict(text):
    text = clean_data(text)
    test_encodings = tokenise(text)
    model.eval()
    with torch.no_grad():
        outputs = model(**test_encodings)
        logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1)  # Predicted class indices
    probs = torch.nn.functional.softmax(logits, dim=-1)
    #print(predictions)
    return {"predicted_label": predictions, "probabilities": probs.tolist()}


@app.post("/make_predictions")
async def chat(request: Request):
    data = await request.json()
    prediction = predict(data["text"])
    value = prediction["predicted_label"].item()
    probability = prediction["probabilities"][0]
    sentiment = {"Positive":probability[0], "Negative":probability[1], "Neutral":probability[2]}
    output = {"sentiment":sentiment}
    if value == 0:
        output["result"] = "Positive"
    elif value == 1:
        output["result"] = "Negative"
    elif value == 2:
        output["result"] = "Neutral"

    return output