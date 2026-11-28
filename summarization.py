from transformers import pipeline

summarizer = pipeline(
    "summarization",
    model="t5-small"
)

text = """
Patient has been suffering from fever, cough and body pain for the last three days.
Doctor advised rest, fluids and prescribed paracetamol.
"""

summary = summarizer(
    text,
    max_length=50,
    min_length=25,
    do_sample=False
)

print("SUMMARY:")
print(summary[0]["summary_text"])
