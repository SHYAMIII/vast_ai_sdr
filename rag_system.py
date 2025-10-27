import chromadb
from sentence_transformers import SentenceTransformer
import ollama
import json
import os
from typing import List, Dict, Any

class RAGSystem:
    def __init__(self, chroma_path: str = "./chroma_db", model_name: str = 'mistral:7b-instruct'):
        self.chroma_path = chroma_path
        self.model_name = model_name
        self.embedder = None
        self.client = None
        self.collection = None
        
        # System prompt configuration
        self.system_prompt = os.getenv('SYSTEM_PROMPT', 
            "You are a helpful AI assistant. Provide accurate and helpful responses based on the context.")
        self.max_response_length = int(os.getenv('MAX_RESPONSE_LENGTH', '500'))
        self.temperature = float(os.getenv('RESPONSE_TEMPERATURE', '0.1'))
        
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize RAG components"""
        self.embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.client = chromadb.PersistentClient(path=self.chroma_path)
        
        try:
            self.collection = self.client.get_or_create_collection("docs")
        except Exception as e:
            print(f"Error initializing collection: {e}")
            raise
    
    def build_database(self, data_file: str, chunk_size: int = 384):
        """Build RAG database from JSON data"""
        # ... (keep existing build_database method unchanged) ...
    
    def _extract_documents(self, data) -> List[str]:
        """Extract documents from data structure"""
        # ... (keep existing _extract_documents method unchanged) ...
    
    def _create_chunks(self, documents: List[str], chunk_size: int) -> List[str]:
        """Create text chunks from documents"""
        # ... (keep existing _create_chunks method unchanged) ...
    
    def query(self, question: str, n_results: int = 3, conversation_history: List[Dict] = None) -> str:
        """Query RAG system and generate response with system prompt"""
        try:
            # Search for relevant chunks
            query_embed = self.embedder.encode([question]).tolist()[0]
            results = self.collection.query(
                query_embeddings=[query_embed], 
                n_results=n_results
            )
            
            # Build context
            context = ""
            if results['documents']:
                for chunk in results['documents'][0]:
                    if len(context + chunk) < 1000:
                        context += chunk + "\n\n"
            
            # Build conversation history if provided
            history_text = ""
            if conversation_history:
                for msg in conversation_history[-4:]:  # Last 4 exchanges
                    role = "User" if msg["role"] == "user" else "Assistant"
                    history_text += f"{role}: {msg['content']}\n"
            
            # Create the enhanced prompt with system instructions
            prompt = f"""System: {self.system_prompt}

Context from knowledge base:
{context}

{history_text}User: {question}

Assistant:"""
            
            # Generate response using Ollama with system prompt
            response = ollama.generate(
                model=self.model_name,
                prompt=prompt,
                options={
                    'num_predict': 150, 
                    'temperature': self.temperature,
                    'top_k': 40,
                    'top_p': 0.9
                }
            )
            
            answer = response['response'].strip()
            
            # Enforce response length limit
            if len(answer) > self.max_response_length:
                answer = answer[:self.max_response_length].rsplit('.', 1)[0] + "."
            
            return answer
            
        except Exception as e:
            print(f"❌ RAG query error: {e}")
            return "I apologize, I encountered an error. Please try again."
    
    def update_system_prompt(self, new_prompt: str):
        """Update the system prompt dynamically"""
        self.system_prompt = new_prompt
        print(f"✅ System prompt updated: {new_prompt[:100]}...")
    
    def get_config(self) -> Dict[str, Any]:
        """Get RAG system configuration"""
        return {
            'system_prompt': self.system_prompt[:100] + "..." if len(self.system_prompt) > 100 else self.system_prompt,
            'max_response_length': self.max_response_length,
            'temperature': self.temperature,
            'model': self.model_name
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get RAG system statistics"""
        try:
            count = self.collection.count()
            return {
                'chunks': count,
                'status': 'healthy'
            }
        except:
            return {
                'chunks': 0,
                'status': 'uninitialized'
            }