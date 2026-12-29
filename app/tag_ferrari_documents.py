"""One-time migration of the existing, known Ferrari demo CVs."""

from pathlib import Path
from chromadb import PersistentClient


def main():
    root = Path(__file__).resolve().parent.parent
    sources = {str(root / "cvs" / name) for name in (
        "lewis_hamilton.md", "sebastian_vettel.md",
    )}
    collection = PersistentClient(path=str(root / "preprocessed_db")).get_collection("docs")
    records = collection.get(include=["metadatas"])
    ids, metadatas = [], []
    for record_id, metadata in zip(records["ids"], records["metadatas"]):
        if (metadata and metadata.get("source") in sources
                and "company" not in metadata):
            ids.append(record_id)
            metadatas.append({**metadata, "company": "Ferrari"})
    if ids:
        collection.update(ids=ids, metadatas=metadatas)
    print(f"Tagged {len(ids)} existing Ferrari chunks; preserved text and embeddings.")


if __name__ == "__main__":
    main()
