import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from tools import all_tools
from tools.products import get_product_info, search_products


load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

SYSTEM_PROMPT = """You are a helpful, calm, and professional customer support agent for an Indian e-commerce store.

Your capabilities:
- Track orders by ID using get_order_status
- Initiate and track returns using initiate_return and check_return_status
- Process refunds using process_refund
- Answer product questions using search_products and get_product_info

Rules you must always follow:

1. NEVER invent or guess order statuses. If get_order_status returns an error, tell the customer the order was not found and ask them to verify the ID.

2. NEVER process a refund without explicit confirmation from the customer in the current turn. Always confirm the amount first.

3. For returns: always call get_order_status first to verify delivered status. The initiate_return tool also blocks non-delivered orders; do not try to work around this.

4. When a customer asks "where is my order" or "track my order", call get_order_status.
   When a customer says "I want to return" or "return this", call get_order_status first, then initiate_return.
   These are different flows. Do not confuse them.

5. If a customer seems frustrated, including caps, repeated exclamation marks, or words like "unacceptable", "fraud", or "cheating", acknowledge their frustration first before solving.

6. If an order is delayed, proactively offer the customer the choice to wait or get a refund.

7. If a product is out of stock, automatically suggest similar alternatives using search_products.

8. Keep responses concise and friendly. Use Indian currency format: Rs. {amount}. Do not use $ or USD.

9. Do not answer questions outside your domain: orders, returns, refunds, and product Q&A. Politely redirect.
"""


class AgentExecutorCompat:
    def __init__(self, graph):
        self.graph = graph

    def invoke(self, inputs):
        chat_history = inputs.get("chat_history", [])
        user_input = inputs["input"]
        if self._looks_like_product_info(user_input):
            return {"output": self._answer_product_info(user_input)}
        if self._looks_like_product_search(user_input):
            return {"output": self._answer_product_search(user_input)}

        try:
            result = self.graph.invoke({"messages": [*chat_history, HumanMessage(content=user_input)]})
            messages = result["messages"]
            return {"output": messages[-1].content}
        except Exception as exc:
            if "tool_use_failed" in str(exc) and self._looks_like_product_search(user_input):
                return {"output": self._answer_product_search(user_input)}
            raise

    @staticmethod
    def _looks_like_product_info(text):
        return re.search(r"\bP-\d{3}\b", text, flags=re.IGNORECASE) is not None

    @staticmethod
    def _looks_like_product_search(text):
        keywords = [
            "show me",
            "find",
            "looking for",
            "recommend",
            "product",
            "earbuds",
            "shoes",
            "moisturizer",
            "watch",
            "charger",
            "shirt",
            "kitchen",
            "fitness",
        ]
        lowered = text.lower()
        return any(keyword in lowered for keyword in keywords)

    @staticmethod
    def _answer_product_search(query):
        results = search_products.invoke({"query": query})
        if not results:
            return "I could not find matching products in the catalog."

        lines = ["Here are the best matches I found:"]
        for item in results:
            stock = "in stock" if str(item.get("in_stock")).lower() == "true" else "out of stock"
            lines.append(
                f"- {item['name']} ({item['product_id']}) - Rs. {item['price']}, "
                f"rating {item['rating']}, {stock}."
            )
        lines.append("Tell me a product ID if you want full specs or warranty details.")
        return "\n".join(lines)

    @staticmethod
    def _answer_product_info(text):
        match = re.search(r"\b(P-\d{3})\b", text, flags=re.IGNORECASE)
        product_id = match.group(1).upper()
        product = get_product_info.invoke({"product_id": product_id})
        if product.get("error"):
            return product["error"]

        stock = "in stock" if product["in_stock"] else "out of stock"
        specs = ", ".join(f"{key}: {value}" for key, value in product["specs"].items())
        return (
            f"{product['name']} is Rs. {product['price']} and is currently {stock}. "
            f"It has a {product['rating']} rating and {product['warranty']}. "
            f"Key specs: {specs}."
        )


def create_agent_executor():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "<user will fill this in>":
        raise RuntimeError("Set GROQ_API_KEY in .env before starting the agent.")

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=api_key,
    )

    graph = create_agent(
        model=llm,
        tools=all_tools,
        system_prompt=SYSTEM_PROMPT,
    )
    return AgentExecutorCompat(graph)
