import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
question = "What is the hostel fee?"
chunks = [
    "The library is open from 8 AM to 6 PM on working days.",
    "The hostel fee is 60,000 rupees per year including mess charges.",
    "Students must maintain 75 percent attendance to write exams.",
    "Final year students with no arrears are eligible for placement.",
]
inputs = tok([question] * len(chunks), chunks, padding=True, truncation=True, return_tensors="pt")
with torch.no_grad():
    scores = model(**inputs).logits.squeeze(-1)
print("Question:", question)
for i in torch.argsort(scores, descending=True):
    print(round(scores[i].item(), 2), "-", chunks[i])
