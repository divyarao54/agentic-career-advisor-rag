"""
Local embedding service using sentence-transformers
"""
import os
from dotenv import load_dotenv  # ADD
load_dotenv()
from typing import List
from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingService:
    def __init__(self, model_name: str = None):
        if model_name is None:
            model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        
        print(f"🔧 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        print(f"✅ Embedding model loaded (dimension: {self.model.get_sentence_embedding_dimension()})")
    
    def embed_text(self, text: str) -> np.ndarray:
        """Embed single text"""
        return self.model.encode(text, normalize_embeddings=True)
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed multiple texts efficiently"""
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    
    def get_embedding_dimension(self) -> int:
        """Get embedding dimension"""
        return self.model.get_sentence_embedding_dimension()

# Singleton instance
_embedding_service = None

def get_embedding_service():
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service