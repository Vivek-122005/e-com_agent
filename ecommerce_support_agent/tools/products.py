import json

from langchain.tools import tool
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma


PRODUCTS_PATH = "data/products.json"

_embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
_vectorstore = Chroma(persist_directory="./products_db", embedding_function=_embeddings)


@tool
def search_products(query: str) -> list:
    """
    Search the product catalog using natural language. Use this tool when the customer
    describes what they are looking for without specifying a product ID, for example:
    'wireless earbuds under 2000', 'running shoes for men', or 'moisturizer for oily skin'.
    Returns the top 3 matching products with name, price, rating, category, and stock status.
    """
    docs = _vectorstore.similarity_search(query, k=3)
    results = []
    for doc in docs:
        results.append(
            {
                "product_id": doc.metadata.get("product_id"),
                "name": doc.metadata.get("name"),
                "price": doc.metadata.get("price"),
                "rating": doc.metadata.get("rating"),
                "in_stock": doc.metadata.get("in_stock"),
                "category": doc.metadata.get("category"),
                "snippet": doc.page_content[:120],
            }
        )
    return results


@tool
def get_product_info(product_id: str) -> dict:
    """
    Get full details for a specific product by its product ID, such as P-501.
    Use this tool when the customer asks for more information about a specific product,
    including warranty details, full specifications, stock availability, or shipping estimates.
    Returns name, price, specs, warranty, in_stock, rating, and description.
    """
    with open(PRODUCTS_PATH) as f:
        products = json.load(f)
    for product in products:
        if product["id"] == product_id:
            return product
    return {"error": f"Product {product_id} not found."}
