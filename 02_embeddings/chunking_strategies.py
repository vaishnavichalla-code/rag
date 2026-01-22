from typing import List
import tiktoken

encoding =tiktoken.get_encoding("cl100k_base")

# ---- 1. Token-based chunking (safe, predictable) ----
def token_chunk(text :str,max_tokens = 300 ,overlap = 50) -> List[str]:
    tokens = encoding.encode(text)
    chunks = []
    for i in range(0, len(tokens), max_tokens - overlap):
         chunk = tokens[i:i + max_tokens]
         chunks.append(encoding.decode(chunk))
    return chunks

# ---- 2. Semantic chunking (paragraph-based) ----
def semantic_chunk(text: str, max_chunk_size: int = 500) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return paragraphs

# ---- 3. Parent-child chunking (enterprise favorite) ----
def parent_child_chunk(text: str, max_parent_size: int = 1000, max_child_size: int = 300) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_parent = ""
    
    for para in paragraphs:
        if len(current_parent) + len(para) + 2 <= max_parent_size:
            current_parent += para + "\n\n"
        else:
            # Split current parent into child chunks
            for i in range(0, len(current_parent), max_child_size):
                chunks.append(current_parent[i:i + max_child_size].strip())
            current_parent = para + "\n\n"
    
    # Handle remaining parent
    if current_parent:
        for i in range(0, len(current_parent), max_child_size):
            chunks.append(current_parent[i:i + max_child_size].strip())
    
    return chunks

