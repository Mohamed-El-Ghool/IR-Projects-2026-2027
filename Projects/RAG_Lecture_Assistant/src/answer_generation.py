
from transformers import pipeline


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "google/flan-t5-base"

MAX_NEW_TOKENS = 120
MAX_INPUT_TOKENS = 512


# ==========================================
# 2. LOAD GENERATION MODEL
# ==========================================

print("\nLoading Answer Generation Model...")

generator = pipeline(
    "text2text-generation",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=-1
)

tokenizer = generator.tokenizer
model = generator.model

print("Answer Generation Model loaded successfully!")


# ==========================================
# 3. BUILD CONTEXT
# ==========================================

def build_context(retrieved_chunks):

    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):

        source = chunk.get("source", "Unknown")
        page = chunk.get("page", "Unknown")
        text = chunk.get("text", "").strip()

        # Skip empty or title-only chunks
        if len(text.split()) < 10:
            continue

        context_parts.append(
            f"Source {i}: {source}, Page {page}\n{text}"
        )

    return "\n\n".join(context_parts)


# ==========================================
# 4. BUILD PROMPT SAFELY
# ==========================================

def build_prompt(question, context):

    # Limit context tokens safely
    context_tokens = tokenizer(
        context,
        add_special_tokens=False,
        truncation=True,
        max_length=350
    )["input_ids"]

    context = tokenizer.decode(
        context_tokens,
        skip_special_tokens=True
    )

    prompt = f"""
Answer the following question using only the lecture information.

Lecture information:
{context}

Question: {question}

Write a clear and complete answer in simple academic English.
Do not add information that is not supported by the lecture.

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=False
    )

    token_count = inputs["input_ids"].shape[1]

    print("Prompt tokens:", token_count)

    if token_count > MAX_INPUT_TOKENS:
        raise ValueError("Prompt exceeds the model input limit.")

    return inputs


# ==========================================
# 5. GENERATE ANSWER
# ==========================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:

        return {
            "answer": (
                "No relevant information was found "
                "in the provided lectures."
            ),
            "sources": []
        }

    # Build lecture context
    context = build_context(retrieved_chunks)

    if not context.strip():

        return {
            "answer": (
                "No sufficient textual information was found "
                "in the retrieved lecture chunks."
            ),
            "sources": []
        }

    # Build safe prompt
    inputs = build_prompt(question, context)

    inputs = inputs.to(model.device)

    # Generate answer
    output = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        num_beams=2,
        do_sample=False,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        early_stopping=True
    )

    answer = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    ).strip()

    print("\nGenerated Answer:", answer)

    # ======================================
    # 6. COLLECT UNIQUE SOURCES
    # ======================================

    sources = []

    for chunk in retrieved_chunks:

        # Include only chunks used in the context
        if len(chunk.get("text", "").strip().split()) < 10:
            continue

        source_info = {
            "source": chunk.get("source", "Unknown"),
            "page": chunk.get("page", "Unknown")
        }

        if source_info not in sources:
            sources.append(source_info)

    # ======================================
    # 7. RETURN RESULTS
    # ======================================

    return {
        "answer": answer,
        "sources": sources
    }
