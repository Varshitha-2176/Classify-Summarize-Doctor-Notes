from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
import joblib
import os

class DoctorNotesClassifier:
    def __init__(self):
        self.model_name = "distilbert-base-uncased"
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(self.model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=4
        )

        self.id2label = {
            0: "Diagnosis",
            1: "Medication",
            2: "Test Results",
            3: "Follow-up Instructions"
        }

    def load_model(self, path):
        self.model = DistilBertForSequenceClassification.from_pretrained(path)
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(path)

    def predict(self, text):
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            confidence, predicted = torch.max(probs, dim=1)

        return self.id2label[predicted.item()], confidence.item()
