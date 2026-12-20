import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DOCS_DIR = os.path.join(DATA_DIR, "Documents")
TOKENS_DIR = os.path.join(DATA_DIR, "Tokens")
STEMS_DIR = os.path.join(DATA_DIR, "Stems")
DOCUMENTS_JSON = os.path.join(DATA_DIR, "documents.json")
INDEX_JSON = os.path.join(DATA_DIR, "inverted_index.json")
MATRIX_CSV = os.path.join(DATA_DIR, "term_document_matrix.csv")
VECTORS_JSON = os.path.join(DATA_DIR, "tfidf_vectors.json")
EMB_CACHE = os.path.join(DATA_DIR, "embeddings.npz")
EVAL_JSON = os.path.join(DATA_DIR, "evaluation_results.json")
BEST_CONFIG_JSON = os.path.join(DATA_DIR, "best_config.json")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

NUM_DOCS = 10
WORDS_PER_DOC = 1000
MIN_WORDS_PER_DOC = 600

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS = 120
CHUNK_STRIDE = 80
HYBRID_SEMANTIC_WEIGHT = 0.7
HYBRID_KEYWORD_WEIGHT = 0.3
IDF_FLOOR = 0.01

HEADERS = {"User-Agent": "SentinelIRStudentProject/1.0 (university IR course; requests+bs4)"}

SEEDS = [
    ("Computer security", "computer_security"),
    ("Malware", "malware"),
    ("Phishing", "phishing"),
    ("Ransomware", "ransomware"),
    ("Firewall (computing)", "firewall"),
    ("Encryption", "encryption"),
    ("Denial-of-service attack", "dos_attack"),
    ("SQL injection", "sql_injection"),
    ("Intrusion detection system", "intrusion_detection"),
    ("Multi-factor authentication", "mfa"),
    ("Cross-site scripting", "xss"),
    ("Social engineering (security)", "social_engineering"),
    ("Virtual private network", "vpn"),
]