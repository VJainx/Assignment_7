import numpy as np
import requests
from typing import List, Dict, Any, Optional
import os
from dotenv import load_dotenv
from bs4 import BeautifulSoup
import faiss
import json
import hashlib
import re
from urllib.parse import urlparse, urljoin

# Load environment variables
load_dotenv()

class WebEmbedder:
    def __init__(self, 
                 embedding_model_url="http://localhost:11434/api/embeddings", 
                 model_name="nomic-embed-text",
                 index_path="faiss_index/index.bin",
                 metadata_path="faiss_index/metadata.json",
                 cache_path="faiss_index/doc_index_cache.json"):
        """
        Initialize the WebEmbedder with paths to store FAISS index and metadata
        
        Args:
            embedding_model_url: URL for the embedding model API
            model_name: Name of the embedding model to use
            index_path: Path to store the FAISS index
            metadata_path: Path to store metadata about the indexed documents
            cache_path: Path to store cache of processed documents
        """
        self.embedding_model_url = embedding_model_url
        self.model_name = model_name
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.cache_path = cache_path
        
        # Initialize or load FAISS index
        self.index = None
        self.metadata = []
        self.cache = {}
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Load existing index and metadata if available
        self.load_index()
        
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a text using the specified embedding model"""
        try:
            response = requests.post(
                self.embedding_model_url,
                json={"model": self.model_name, "prompt": text}
            )
            response.raise_for_status()
            return np.array(response.json()["embedding"], dtype=np.float32)
        except Exception as e:
            # Fallback to a simple embedding if the API is not available
            print(f"Error getting embedding: {e}")
            # Create a simple hash-based embedding (not for production use)
            hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
            np.random.seed(hash_val)
            return np.random.rand(768).astype(np.float32)  # 768-dim random vector
    
    def _chunk_text(self, text: str, max_chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into chunks with overlap"""
        chunks = []
        i = 0
        while i < len(text):
            end = min(i + max_chunk_size, len(text))
            chunks.append(text[i:end])
            i = end - overlap if end < len(text) else end
        return chunks
    
    def _extract_text_from_url(self, url: str) -> Dict[str, Any]:
        """Extract text and metadata from a URL"""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Extract title
            title = soup.title.string if soup.title else url
            
            # Extract main content text
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.extract()
                
            # Get text
            text = ' '.join(soup.stripped_strings)
            
            # Get all links
            links = []
            for link in soup.find_all('a', href=True):
                href = link['href']
                if href.startswith('http'):
                    links.append(href)
                elif not href.startswith('#') and not href.startswith('javascript:'):
                    # Convert relative URLs to absolute
                    links.append(urljoin(url, href))
            
            return {
                "url": url,
                "title": title,
                "text": text,
                "links": links
            }
        except Exception as e:
            print(f"Error extracting text from {url}: {e}")
            return {
                "url": url,
                "title": url,
                "text": f"Error extracting content: {str(e)}",
                "links": []
            }
    
    def _compute_md5(self, content: str) -> str:
        """Compute MD5 hash of content"""
        return hashlib.md5(content.encode()).hexdigest()
    
    def load_index(self):
        """Load existing FAISS index and metadata"""
        try:
            # Load cache
            if os.path.exists(self.cache_path):
                with open(self.cache_path, 'r') as f:
                    self.cache = json.load(f)
            
            # Load metadata
            if os.path.exists(self.metadata_path):
                with open(self.metadata_path, 'r') as f:
                    self.metadata = json.load(f)
            
            # Load FAISS index
            if os.path.exists(self.index_path):
                self.index = faiss.read_index(self.index_path)
                print(f"Loaded index with {self.index.ntotal} vectors")
            else:
                print("No existing index found. Will create a new one.")
        except Exception as e:
            print(f"Error loading index: {e}")
            self.metadata = []
            self.cache = {}
    
    def save_index(self):
        """Save FAISS index and metadata"""
        try:
            # Save cache
            with open(self.cache_path, 'w') as f:
                json.dump(self.cache, f)
            
            # Save metadata
            with open(self.metadata_path, 'w') as f:
                json.dump(self.metadata, f)
            
            # Save FAISS index
            if self.index is not None:
                faiss.write_index(self.index, self.index_path)
                print(f"Saved index with {self.index.ntotal} vectors")
        except Exception as e:
            print(f"Error saving index: {e}")
    
    def process_url(self, url: str) -> Dict[str, Any]:
        """Process a URL, extract text, and add to index"""
        # Extract text from URL
        data = self._extract_text_from_url(url)
        
        # Check if URL has been processed before
        content_hash = self._compute_md5(data["text"])
        if url in self.cache and self.cache[url] == content_hash:
            print(f"URL {url} already processed and unchanged")
            return {"url": url, "status": "unchanged", "added": 0}
        
        # Update cache
        self.cache[url] = content_hash
        
        # Chunk text
        chunks = self._chunk_text(data["text"])
        
        # Process each chunk
        added_count = 0
        for i, chunk in enumerate(chunks):
            # Skip empty chunks
            if not chunk.strip():
                continue
                
            # Get embedding
            embedding = self._get_embedding(chunk)
            
            # Initialize index if needed
            if self.index is None:
                self.index = faiss.IndexFlatL2(embedding.shape[0])
            
            # Add to index
            self.index.add(np.array([embedding]))
            
            # Add metadata
            chunk_id = f"{urlparse(url).netloc}_{i}"
            self.metadata.append({
                "url": url,
                "title": data["title"],
                "chunk": chunk,
                "chunk_id": chunk_id
            })
            
            added_count += 1
        
        # Save index and metadata
        self.save_index()
        
        return {
            "url": url,
            "status": "processed",
            "added": added_count,
            "title": data["title"]
        }
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar content to the query"""
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Get embedding for query
        query_embedding = self._get_embedding(query)
        
        # Search index
        D, I = self.index.search(np.array([query_embedding]), top_k)
        
        results = []
        for i, idx in enumerate(I[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
                
            metadata = self.metadata[idx]

            print(metadata)
            
            # Create URL for the specific fragment
            #fragment_url = f"{metadata['url']}#{metadata['chunk_id']}"
            if "url" in metadata:
                fragment_url = f"{metadata['url']}#{metadata['chunk_id']}"
            #else:
                # Fallback for non-web sources (like local docs or PDFs)
            #    fragment_url = f"local://{metadata.get('doc', 'unknown')}#{metadata['chunk_id']}"
            
            # Add to results
                results.append({
                    "url": metadata["url"],
                    "fragment_url": fragment_url,
                    "title": metadata["title"],
                    "snippet": metadata["chunk"],
                    "score": float(D[0][i])
                })
        
        return results
    
    def get_all_indexed_urls(self) -> List[Dict[str, Any]]:
        """Get list of all indexed URLs with counts"""
        if not self.metadata:
            return []
            
        url_counts = {}
        for item in self.metadata:
            if "url" in item:
                url = item["url"]
                if url in url_counts:
                    url_counts[url]["chunks"] += 1
                else:
                    url_counts[url] = {
                        "url": url,
                        "title": item["title"],
                        "chunks": 1
                    }
                
        return list(url_counts.values())