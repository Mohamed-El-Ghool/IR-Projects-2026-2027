
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CHUNKS_PATH = BASE_DIR / "chunks.json"

OUTPUT_DIR = BASE_DIR / "embeddings_output"

EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npy"

METADATA_PATH = OUTPUT_DIR / "chunks_metadata.json"

INFO_PATH = OUTPUT_DIR / "embeddings_info.json"


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "BAAI/bge-m3"

BATCH_SIZE = 8


# ==========================================
# 3. LOAD CHUNKS
# ==========================================

def load_chunks():

    print("\n[1] Loading chunks...")

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"File not found: {CHUNKS_PATH}"
        )

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("Expected a list of chunks.")

    if len(chunks) == 0:
        raise ValueError("No chunks found.")

    print(f"Total chunks: {len(chunks)}")

    return chunks


# ==========================================
# 4. VALIDATE CHUNKS
# ==========================================

def validate_chunks(chunks):

    print("\n[2] Validating chunks...")

    required_fields = ["source", "page", "text"]

    for index, chunk in enumerate(chunks):

        if not isinstance(chunk, dict):
            raise ValueError(
                f"Chunk {index} is not a dictionary."
            )

        for field in required_fields:

            if field not in chunk:
                raise ValueError(
                    f"Missing field '{field}' in chunk {index}"
                )

        if not isinstance(chunk["text"], str):
            raise ValueError(
                f"Invalid text in chunk {index}"
            )

        if not chunk["text"].strip():
            raise ValueError(
                f"Empty text in chunk {index}"
            )

        if not isinstance(chunk["source"], str):
            raise ValueError(
                f"Invalid source in chunk {index}"
            )

    print("All chunks are valid!")


# ==========================================
# 5. LOAD MODEL
# ==========================================

def load_model():

    print("\n[3] Loading embedding model...")

    print(f"Model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Model loaded successfully!")

    return model


# ==========================================
# 6. GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(model, chunks):

    print("\n[4] Generating embeddings...")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print("Embeddings generated!")

    print(f"Shape: {embeddings.shape}")

    return embeddings


# ==========================================
# 7. SAVE RESULTS
# ==========================================

def save_results(embeddings, chunks):

    print("\n[5] Saving results...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save vectors
    np.save(
        EMBEDDINGS_PATH,
        embeddings
    )

    # Save original chunk metadata
    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    # Save embedding information
    info = {
        "model": MODEL_NAME,
        "total_chunks": len(chunks),
        "embedding_dimension": int(embeddings.shape[1]),
        "normalized": True,
        "batch_size": BATCH_SIZE
    }

    with open(
        INFO_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            info,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("Results saved successfully!")


# ==========================================
# 8. VERIFY RESULTS
# ==========================================

def verify_results():

    print("\n[6] Verifying saved results...")

    embeddings = np.load(EMBEDDINGS_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    assert len(embeddings) == len(metadata)

    assert embeddings.shape[1] == 1024

    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-4
    )

    print("Verification passed!")

    print(f"Total vectors: {len(embeddings)}")

    print(f"Dimensions: {embeddings.shape[1]}")

    print(f"Metadata records: {len(metadata)}")


# ==========================================
# 9. MAIN
# ==========================================

def main():

    print("=" * 50)
    print("RAG LECTURE ASSISTANT")
    print("EMBEDDINGS PIPELINE")
    print("=" * 50)

    chunks = load_chunks()

    validate_chunks(chunks)

    model = load_model()

    embeddings = generate_embeddings(
        model,
        chunks
    )

    save_results(
        embeddings,
        chunks
    )

    verify_results()

    print("\n" + "=" * 50)
    print("EMBEDDINGS COMPLETED SUCCESSFULLY!")
    print("=" * 50)


if __name__ == "__main__":
    main()
