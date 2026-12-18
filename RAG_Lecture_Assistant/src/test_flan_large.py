
from transformers import pipeline
import time

MODEL_NAME = "google/flan-t5-large"

print("\nLoading FLAN-T5 Large...")

generator = pipeline(
    "text2text-generation",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=-1
)

context = """
Indexing organizes and structures data
to enable fast and efficient searching.

The purpose of an index is to optimize
speed and performance when finding relevant documents.

An inverted index uses a term as a key
and stores a list of documents containing that term.
"""

question = "How does an inverted index help find documents quickly?"

prompt = f"""
Context:
{context}

Question: {question}

Answer:
"""


print("\nGenerating answer...")

start = time.time()

result = generator(
    prompt,
    max_new_tokens=100,
    num_beams=4,
    do_sample=False
)

end = time.time()

print("\n" + "=" * 60)
print("FLAN-T5 LARGE RESULT")
print("=" * 60)

print("\nAnswer:")
print(result[0]["generated_text"])

print("\nGeneration time:", round(end - start, 2), "seconds")
