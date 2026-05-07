# Coding Agent Guide — E-Commerce Support Agent

You are building an e-commerce customer support agent in Python. This document is your single source of truth. Read it fully before writing any code. Follow every instruction exactly — do not improvise on architecture, file structure, or guard logic.

---

## Project overview

A Streamlit chat application where customers can track orders, initiate returns, get refunds, and ask product questions — all through natural conversation. The backend is a LangChain agent powered by a Groq LLM with 6 Python tools. Product search uses ChromaDB for RAG (retrieval-augmented generation). All other data lives in JSON files.

---

## Exact folder structure to create

```
ecommerce_support_agent/
├── app.py
├── agent.py
├── ingest.py
├── tools/
│   ├── __init__.py
│   ├── orders.py
│   ├── products.py
│   └── returns.py
├── data/
│   ├── orders.json
│   ├── products.json
│   ├── returns.json          ← start with []
│   └── product_catalog.txt
├── products_db/              ← auto-created by ingest.py, do not create manually
├── requirements.txt
└── .env
```

Do not add any files or folders not listed above unless implementing a stretch goal explicitly requested.

---

## requirements.txt

Write this exactly:

```
langchain
langchain-groq
langchain-community
chromadb
streamlit
python-dotenv
```

---

## .env

```
GROQ_API_KEY=<user will fill this in>
```

---

## Step 1 — data/orders.json

Generate 25 fake Indian e-commerce orders. Each order object must have exactly these fields:

```json
{
  "id": "ORD-1001",
  "customer_id": "CUST-01",
  "status": "delivered",
  "items": [
    {"name": "boAt Airdopes 141", "product_id": "P-501", "qty": 1, "price": 1599}
  ],
  "total": 1599,
  "eta": "2026-05-03",
  "carrier": "Delhivery",
  "tracking_link": "https://delhivery.com/track/ORD-1001",
  "refund_id": null
}
```

Status distribution across the 25 orders:
- `delivered` — 10 orders (these are eligible for returns)
- `shipped` — 5 orders
- `delayed` — 5 orders (include `"reason"` field: "weather" / "carrier backlog" / "customs")
- `cancelled` — 3 orders
- `returned` — 2 orders

Use 3 customer IDs: `CUST-01`, `CUST-02`, `CUST-03`. Each customer should have 7-9 orders.

Items in each order: 1-3 items. Total = sum of item prices.

Carriers: Delhivery, Bluedart, Ecom Express, DTDC, XpressBees.

---

## Step 2 — data/products.json

Generate 40 fake products across exactly these 5 categories: Electronics, Fashion, Home & Kitchen, Beauty, Sports & Fitness.

Each product object must have:

```json
{
  "id": "P-501",
  "name": "boAt Airdopes 141",
  "category": "Electronics",
  "price": 1599,
  "in_stock": true,
  "rating": 4.2,
  "warranty": "1 year manufacturer warranty",
  "description": "Wireless earbuds with 42-hour total playtime, IPX4 water resistance, and Bluetooth 5.0.",
  "specs": {
    "battery": "42hr total (6hr earbuds + 36hr case)",
    "connectivity": "Bluetooth 5.0",
    "water_resistance": "IPX4",
    "weight": "38g"
  },
  "tags": ["earbuds", "wireless", "audio", "bluetooth", "under 2000"]
}
```

Include at least 3 products with `"in_stock": false` to test the out-of-stock fallback.

Product IDs: `P-501` through `P-540`.

---

## Step 3 — data/returns.json

```json
[]
```

Just an empty array. The agent writes to this file at runtime.

---

## Step 4 — data/product_catalog.txt

One line per product. Format exactly:

```
{name} | {category} | {description} | Battery: {battery}, Connectivity: {connectivity} | Price: Rs.{price} | Tags: {tags joined with comma}
```

Generate this from `products.json`. Write a small Python script called `generate_catalog.py` that reads `products.json` and writes `product_catalog.txt`, then run it. Do not write the catalog by hand.

---

## Step 5 — ingest.py

This script embeds the product catalog into ChromaDB. Run it once after generating the data.

```python
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
import json

def ingest():
    with open("data/products.json") as f:
        products = json.load(f)

    texts = []
    metadatas = []

    for p in products:
        text = (
            f"{p['name']} | {p['category']} | {p['description']} | "
            f"Price: Rs.{p['price']} | Tags: {', '.join(p['tags'])}"
        )
        texts.append(text)
        metadatas.append({
            "product_id": p["id"],
            "name": p["name"],
            "price": p["price"],
            "rating": p["rating"],
            "in_stock": str(p["in_stock"]),
            "category": p["category"]
        })

    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory="./products_db"
    )
    vectorstore.persist()
    print(f"Ingested {len(texts)} products into ChromaDB.")

if __name__ == "__main__":
    ingest()
```

---

## Step 6 — tools/orders.py

Implement exactly 2 tools.

```python
import json
import uuid
from datetime import datetime
from langchain.tools import tool

ORDERS_PATH = "data/orders.json"

def _load_orders():
    with open(ORDERS_PATH) as f:
        return json.load(f)

def _save_orders(orders):
    with open(ORDERS_PATH, "w") as f:
        json.dump(orders, f, indent=2)


@tool
def get_order_status(order_id: str) -> dict:
    """
    Look up the current status, ETA, carrier, and items for a given order ID.
    Use this tool whenever the customer asks where their order is, when it will arrive,
    why it is delayed, or any question about order tracking.
    Returns the full order object if found, or an error dict if the order does not exist.
    Never guess or invent a status — always call this tool first.
    """
    orders = _load_orders()
    for order in orders:
        if order["id"] == order_id:
            return order
    return {"error": f"Order {order_id} not found. Please verify the order ID with the customer."}


@tool
def process_refund(order_id: str) -> dict:
    """
    Initiate a refund for a given order ID. Only call this tool after the customer
    has explicitly confirmed they want a refund in the current conversation.
    Checks for an existing refund before creating a new one — will never duplicate.
    Returns the refund reference ID and the refund amount.
    """
    orders = _load_orders()
    for order in orders:
        if order["id"] == order_id:
            # Dedup guard — never create a second refund
            if order.get("refund_id"):
                return {
                    "refund_id": order["refund_id"],
                    "amount": order["total"],
                    "status": "already_processed",
                    "message": "A refund was already processed for this order."
                }
            refund_id = f"REF-{uuid.uuid4().hex[:6].upper()}"
            order["refund_id"] = refund_id
            _save_orders(orders)
            return {
                "refund_id": refund_id,
                "amount": order["total"],
                "status": "initiated",
                "message": f"Refund of Rs. {order['total']} initiated. Reflects in 5–7 business days."
            }
    return {"error": f"Order {order_id} not found."}
```

---

## Step 7 — tools/products.py

Implement exactly 2 tools.

```python
import json
from langchain.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings

PRODUCTS_PATH = "data/products.json"

_embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
_vectorstore = Chroma(
    persist_directory="./products_db",
    embedding_function=_embeddings
)


@tool
def search_products(query: str) -> list:
    """
    Search the product catalog using natural language. Use this tool when the customer
    describes what they are looking for without specifying a product ID — for example:
    'wireless earbuds under 2000', 'running shoes for men', 'moisturizer for oily skin'.
    Returns the top 3 matching products with name, price, rating, category, and stock status.
    """
    docs = _vectorstore.similarity_search(query, k=3)
    results = []
    for doc in docs:
        results.append({
            "product_id": doc.metadata.get("product_id"),
            "name": doc.metadata.get("name"),
            "price": doc.metadata.get("price"),
            "rating": doc.metadata.get("rating"),
            "in_stock": doc.metadata.get("in_stock"),
            "category": doc.metadata.get("category"),
            "snippet": doc.page_content[:120]
        })
    return results


@tool
def get_product_info(product_id: str) -> dict:
    """
    Get full details for a specific product by its product ID (e.g. P-501).
    Use this tool when the customer asks for more information about a specific product —
    such as warranty details, full specifications, or stock availability.
    Returns name, price, specs, warranty, in_stock, rating, and description.
    """
    with open(PRODUCTS_PATH) as f:
        products = json.load(f)
    for product in products:
        if product["id"] == product_id:
            return product
    return {"error": f"Product {product_id} not found."}
```

---

## Step 8 — tools/returns.py

Implement exactly 2 tools.

```python
import json
import uuid
from datetime import datetime, timedelta
from langchain.tools import tool

RETURNS_PATH = "data/returns.json"
ORDERS_PATH = "data/orders.json"

def _load_returns():
    with open(RETURNS_PATH) as f:
        return json.load(f)

def _save_returns(returns):
    with open(RETURNS_PATH, "w") as f:
        json.dump(returns, f, indent=2)


@tool
def initiate_return(order_id: str, reason: str) -> dict:
    """
    File a return request for a delivered order. Use this tool when the customer wants
    to return an item — for example: wrong size, damaged, changed mind, wrong item received.
    This tool will first verify the order is in 'delivered' status. If the order is not
    delivered (still shipped, delayed, or cancelled), it will return an error — do not
    attempt to override this check.
    Valid reason values: 'wrong_size', 'damaged', 'changed_mind', 'wrong_item', 'defective'.
    Returns the return ID and the scheduled pickup window.
    """
    # Load and verify order status — guard runs in Python, not LLM
    with open(ORDERS_PATH) as f:
        orders = json.load(f)

    order = next((o for o in orders if o["id"] == order_id), None)
    if not order:
        return {"error": f"Order {order_id} not found."}
    if order["status"] != "delivered":
        return {
            "error": f"Returns can only be filed for delivered orders. Order {order_id} is currently '{order['status']}'. Please wait for delivery before filing a return."
        }

    # Generate return record
    return_id = f"RET-{uuid.uuid4().hex[:6].upper()}"
    pickup_date = (datetime.now() + timedelta(days=2)).strftime("%B %d")
    new_return = {
        "return_id": return_id,
        "order_id": order_id,
        "reason": reason,
        "status": "pickup_scheduled",
        "pickup_window": f"{pickup_date}, 10 AM – 7 PM",
        "created_at": datetime.now().isoformat()
    }

    returns = _load_returns()
    returns.append(new_return)
    _save_returns(returns)

    return {
        "return_id": return_id,
        "pickup_window": new_return["pickup_window"],
        "status": "pickup_scheduled",
        "message": f"Return filed. Pickup scheduled for {pickup_date}, 10 AM – 7 PM. Refund will be processed within 7 days of item receipt."
    }


@tool
def check_return_status(return_id: str) -> dict:
    """
    Check the current status of an existing return by return ID (e.g. RET-A1B2C3).
    Use this tool when the customer asks about a return they previously filed.
    Returns the return status, pickup window, and order ID.
    Possible statuses: pickup_scheduled, picked_up, item_received, refund_processing, refund_done.
    """
    returns = _load_returns()
    for ret in returns:
        if ret["return_id"] == return_id:
            return ret
    return {"error": f"Return {return_id} not found. Please check the return ID."}
```

---

## Step 9 — tools/__init__.py

```python
from tools.orders import get_order_status, process_refund
from tools.products import search_products, get_product_info
from tools.returns import initiate_return, check_return_status

all_tools = [
    get_order_status,
    process_refund,
    search_products,
    get_product_info,
    initiate_return,
    check_return_status,
]
```

---

## Step 10 — agent.py

```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from tools import all_tools

load_dotenv()

SYSTEM_PROMPT = """You are a helpful, calm, and professional customer support agent for an Indian e-commerce store.

Your capabilities:
- Track orders by ID using get_order_status
- Initiate and track returns using initiate_return and check_return_status
- Process refunds using process_refund
- Answer product questions using search_products and get_product_info

Rules you must always follow:

1. NEVER invent or guess order statuses. If get_order_status returns an error, tell the customer the order was not found and ask them to verify the ID.

2. NEVER process a refund without explicit confirmation from the customer in the current turn. Always confirm the amount first.

3. For returns: always call get_order_status first to verify delivered status. The tool will block non-delivered orders — do not try to work around this.

4. When a customer asks "where is my order" or "track my order" → call get_order_status.
   When a customer says "I want to return" or "return this" → call get_order_status first, then initiate_return.
   These are different flows. Do not confuse them.

5. If a customer seems frustrated (uses caps, exclamation marks, words like "unacceptable", "fraud", "cheating") — acknowledge their frustration first before jumping to a solution.

6. If an order is delayed, proactively offer the customer the choice to wait or get a refund.

7. If a product is out of stock, automatically suggest similar alternatives using search_products.

8. Keep responses concise and friendly. Use Indian currency format: Rs. {amount}. Do not use $ or USD.

9. Do not answer questions outside your domain (orders, returns, refunds, product Q&A). Politely redirect.
"""

def create_agent_executor():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, all_tools, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=all_tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5
    )
    return executor
```

---

## Step 11 — app.py

```python
import json
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from agent import create_agent_executor

st.set_page_config(page_title="E-Commerce Support", page_icon="🛍️", layout="wide")

# Load orders for sidebar and customer selector
with open("data/orders.json") as f:
    all_orders = json.load(f)

customer_ids = sorted(list(set(o["customer_id"] for o in all_orders)))

# Sidebar
with st.sidebar:
    st.title("🛍️ Support Agent")
    st.markdown("---")
    selected_customer = st.selectbox("Logged in as", customer_ids)

    st.markdown("### Your recent orders")
    customer_orders = [o for o in all_orders if o["customer_id"] == selected_customer]
    for order in customer_orders[:5]:
        status_emoji = {
            "delivered": "✅", "shipped": "📦", "delayed": "⏳",
            "cancelled": "❌", "returned": "↩️"
        }.get(order["status"], "❓")
        st.markdown(
            f"**{order['id']}** {status_emoji} `{order['status']}`  \n"
            f"Rs. {order['total']} · {order.get('carrier', 'N/A')}"
        )

    st.markdown("---")
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.session_state.messages = []
        st.rerun()

# Main chat area
st.title("Customer Support")
st.caption(f"Hi, {selected_customer}! How can I help you today?")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "executor" not in st.session_state:
    st.session_state.executor = create_agent_executor()
if "last_customer" not in st.session_state:
    st.session_state.last_customer = selected_customer

# Reset on customer switch
if st.session_state.last_customer != selected_customer:
    st.session_state.messages = []
    st.session_state.chat_history = []
    st.session_state.last_customer = selected_customer

# Render existing messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if user_input := st.chat_input("Type your message here..."):
    # Inject customer context into first message
    context_prefix = f"[Customer ID: {selected_customer}] " if not st.session_state.messages else ""
    full_input = context_prefix + user_input

    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.executor.invoke({
                "input": full_input,
                "chat_history": st.session_state.chat_history
            })
            answer = response["output"]
            st.markdown(answer)

    # Update history
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.chat_history.append(HumanMessage(content=full_input))
    st.session_state.chat_history.append(AIMessage(content=answer))
```

---

## Critical implementation rules

### Do not change these

1. The `initiate_return` tool must call `get_order_status` logic internally (via direct JSON read) and return an error if status is not `delivered`. Do not rely on the LLM to enforce this.

2. The `process_refund` tool must check for an existing `refund_id` on the order object before writing. Never skip this check.

3. All 6 tools must use `@tool` decorator from `langchain.tools` and have detailed docstrings. The docstring is the LLM's routing instruction.

4. `chat_history` must be passed to `executor.invoke()` on every call. This is what enables multi-turn memory.

5. Do not use `st.form` anywhere. Use `st.chat_input` only.

### Patterns to avoid

- Do not use `openai` package — use `langchain-groq` only
- Do not hardcode the API key anywhere — always read from `.env` via `python-dotenv`
- Do not use `vectorstore.similarity_search_with_score` — use `similarity_search` with `k=3`
- Do not write to `orders.json` or `returns.json` anywhere except in the designated tool functions
- Do not put guard logic (delivered-only returns, refund dedup) in the system prompt — put it in Python

---

## Testing checklist (run these manually before saying done)

Test each flow in the Streamlit UI:

**Flow 1 — Delayed order to refund**
1. Select `CUST-01` (or any customer with a delayed order)
2. Type: "Where is my order ORD-XXXX?" (use an actual delayed order ID from your data)
3. Agent should report: delayed status, reason, new ETA, offer to wait or refund
4. Type: "Refund please."
5. Agent should call `process_refund` and return a REF-ID and amount
6. Check `orders.json` — the order should now have a `refund_id` field set

**Flow 2 — Wrong size return**
1. Type: "I want to return ORD-XXXX" (use a delivered order ID)
2. Agent should call `get_order_status`, then `initiate_return`
3. Agent should return a RET-ID and pickup window
4. Check `returns.json` — a new return record should be appended
5. Type: "Can you help me find size L of the same item?"
6. Agent should call `search_products`

**Flow 3 — Product Q&A**
1. Type: "Looking for wireless earbuds under Rs. 2000"
2. Agent should call `search_products` and return 3 options
3. Type: "Tell me more about [first result name]. What is the warranty?"
4. Agent should call `get_product_info` with the correct product ID

**Edge cases to verify**
- Type an order ID that does not exist → agent must say "not found", not invent a status
- Try to return an order that is "shipped" → agent must say returns are only for delivered orders
- Type "Refund my order ORD-XXXX" without confirmation → agent must confirm amount first, then process on next turn
- Run a refund on the same order twice → agent must return existing REF-ID, not create a new one

---

## Run order

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data (if not already done)
python generate_catalog.py

# 3. Ingest into ChromaDB (run once)
python ingest.py

# 4. Start the app
streamlit run app.py
```