"""Découpage d'un texte en fenêtres de mots avec recouvrement."""


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("il faut 0 <= overlap < size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


if __name__ == "__main__":
    raise NotImplementedError("lire data/interim/parsed, écrire data/processed/chunks.jsonl")
