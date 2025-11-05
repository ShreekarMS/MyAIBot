from transformers import pipeline

qa = pipeline("question-answering", model="deepset/roberta-base-squad2")

result = qa(
    question="Where do I live?",
    context="My name is Alex and I live in Mumbai."
)
print(result)