def chunk_text(text, chunk_size=500, overlap=50):
    if not text:
        return []
    if overlap >= chunk_size:
        overlap = max(0, chunk_size - 1)
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks
