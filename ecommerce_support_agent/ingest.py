import json

from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma


def ingest():
    with open("data/products.json") as f:
        products = json.load(f)

    texts = []
    metadatas = []

    for product in products:
        text = (
            f"{product['name']} | {product['category']} | {product['description']} | "
            f"Price: Rs.{product['price']} | Tags: {', '.join(product['tags'])}"
        )
        texts.append(text)
        metadatas.append(
            {
                "product_id": product["id"],
                "name": product["name"],
                "price": product["price"],
                "rating": product["rating"],
                "in_stock": str(product["in_stock"]),
                "category": product["category"],
            }
        )

    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory="./products_db",
    )
    vectorstore.persist()
    print(f"Ingested {len(texts)} products into ChromaDB.")


if __name__ == "__main__":
    ingest()
