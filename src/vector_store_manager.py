"""
Vector Store Manager - Handles FAISS vector database with all datasets
"""
import numpy as np
import faiss
import pickle
import os
from typing import List, Dict
from sentence_transformers import SentenceTransformer

from data_processor import get_data_processor

class VectorStore:
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.embedding_model = SentenceTransformer(embedding_model)
        self.index = None
        self.documents = []
        self.metadata = []
        
    def build_index(self, documents: List[str], metadata: List[Dict] = None):
        """Build FAISS index from documents"""
        print(f"🔨 Building vector index for {len(documents)} documents...")
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(documents, show_progress_bar=True)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        
        # Store documents and metadata
        self.documents = documents
        self.metadata = metadata if metadata else [{}] * len(documents)
        
        print(f"✅ Vector index built with {len(documents)} documents")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for similar documents"""
        if self.index is None or len(self.documents) == 0:
            return []
        
        # Encode query
        query_embedding = self.embedding_model.encode([query])
        
        # Search
        distances, indices = self.index.search(query_embedding.astype('float32'), k)
        
        # Format results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):
                results.append({
                    "document": self.documents[idx],
                    "metadata": self.metadata[idx],
                    "similarity": 1 / (1 + distances[0][i])  # Convert distance to similarity
                })
        
        return results
    
    def search_by_career(self, career_name: str, k: int = 10) -> List[Dict]:
        """Search for documents related to a specific career"""
        query = f"career occupation job {career_name}"
        return self.search(query, k)
    
    def save(self, path: str):
        """Save vector store to disk"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, f"{path}.index")
        
        # Save documents and metadata
        with open(f"{path}.data", "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "metadata": self.metadata
            }, f)
        
        print(f"💾 Saved vector store to {path}")
    
    def load(self, path: str):
        """Load vector store from disk"""
        # Load FAISS index
        self.index = faiss.read_index(f"{path}.index")
        
        # Load documents and metadata
        with open(f"{path}.data", "rb") as f:
            data = pickle.load(f)
            self.documents = data["documents"]
            self.metadata = data["metadata"]
        
        print(f"📂 Loaded vector store from {path}")

class VectorStoreManager:
    def __init__(self):
        self.vector_store = VectorStore()
        self.data_processor = get_data_processor()
        
    def build_from_datasets(self, force_rebuild: bool = False):
        """Build vector store from all datasets"""
        vector_store_path = "vector_store/career_vector_store"
        
        if not force_rebuild and os.path.exists(f"{vector_store_path}.index"):
            print("📂 Loading existing vector store...")
            self.vector_store.load(vector_store_path)
            return
        
        print("🔨 Building new vector store from datasets...")
        
        # Get all career data
        careers = self.data_processor.get_all_careers()
        
        # Prepare documents for indexing
        documents = []
        metadata = []
        
        for career in careers:
            # Create document text
            doc_text = f"""
            Career: {career['career_name']}
            Skills: {', '.join(career.get('skills', []))}
            Description: {career.get('description', '')}
            Education: {career.get('education', '')}
            Interests: {', '.join(career.get('interests', []))}
            Source: {', '.join(career.get('sources', [career.get('source', 'unknown')]))}
            """
            
            documents.append(doc_text)
            metadata.append({
                "career": career['career_name'],
                "skills": career.get('skills', []),
                "interests": career.get('interests', []),
                "education": career.get('education', ''),
                "type": career.get('type', 'combined'),
                "source": career.get('source', 'unknown'),
                "description": career.get('description', '')[:200]
            })
        
        # Build index
        self.vector_store.build_index(documents, metadata)
        
        # Save to disk
        self.vector_store.save(vector_store_path)
        
        # Also save processed data
        self.data_processor.save_processed_data()
    
    def get_vector_store(self) -> VectorStore:
        """Get the vector store instance"""
        return self.vector_store
    
    def search_careers_by_skills(self, skills: List[str], top_k: int = 10) -> List[Dict]:
        """Search careers by skills"""
        query = f"Skills needed: {', '.join(skills)}"
        return self.vector_store.search(query, top_k)
    
    def get_career_skills(self, career_name: str) -> List[str]:
        """Get all skills for a specific career"""
        results = self.vector_store.search_by_career(career_name, k=5)
        
        all_skills = set()
        for result in results:
            if "skills" in result["metadata"]:
                all_skills.update(result["metadata"]["skills"])
        
        return list(all_skills)

# Singleton instance
_vector_store_manager = None

def get_vector_store_manager():
    global _vector_store_manager
    if _vector_store_manager is None:
        _vector_store_manager = VectorStoreManager()
        _vector_store_manager.build_from_datasets()
    return _vector_store_manager

def get_vector_store():
    manager = get_vector_store_manager()
    return manager.get_vector_store()