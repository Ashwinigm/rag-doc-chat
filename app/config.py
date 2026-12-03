import os

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")

# Chat model provider: "ollama" (local, no key) or "groq" (free cloud tier, needs GROQ_API_KEY).
# Embeddings always use Ollama, so stored vectors stay comparable whichever provider answers.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_DIM = 768  # nomic-embed-text output size; must match the vector column
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

CHUNK_SIZE = 800      # characters
CHUNK_OVERLAP = 150   # characters
CANDIDATES = 20       # per retriever, before fusion
TOP_K = 5             # chunks passed to the LLM
