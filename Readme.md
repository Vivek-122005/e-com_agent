# E-Commerce Support Agent

A conversational AI customer support agent for an e-commerce store. Handles order tracking, returns, refunds, and product Q&A end-to-end through a Streamlit chat interface. Built with LangChain, Groq LLM, and ChromaDB for RAG-powered product search.

---

## What This Agent Does

Customers interact through a chat UI and can:

- **Track any order** by ID — get live status, ETA, carrier info, and delay reasons
- **Initiate returns** — agent verifies delivery status, generates a return ID, schedules pickup
- **Check return status** — track existing returns through the full lifecycle
- **Process refunds** — confirm amount with customer, generate reference ID, no duplicates
- **Ask product questions** — natural language search over product catalog via RAG
- **Get product details** — full specs, warranty, stock availability for any product

All of this happens in a single multi-turn conversation. The customer never has to restart.

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq API (llama-3.3-70b-versatile — free tier) |
| Agent Framework | LangChain (`create_tool_calling_agent` + `AgentExecutor`) |
| Vector Store | ChromaDB (local, no setup required) |
| UI | Streamlit |
| Data | JSON files (orders, products, returns) |
| Language | Python 3.10+ |

---

## Project Structure

```
ecommerce_support_agent/
├── app.py                  # Streamlit chat UI — entry point
├── agent.py                # LangChain agent setup, tool registration, system prompt
├── ingest.py               # One-time script: embeds product catalog into ChromaDB
├── tools/
│   ├── __init__.py
│   ├── orders.py           # get_order_status, process_refund
│   ├── products.py         # search_products (RAG), get_product_info
│   └── returns.py          # initiate_return, check_return_status
├── data/
│   ├── orders.json         # 25 fake orders with varied statuses
│   ├── products.json       # 40 fake products across 5 categories
│   ├── returns.json        # Written by agent at runtime (start with [])
│   └── product_catalog.txt # Plain text version of catalog for embedding
├── products_db/            # ChromaDB persisted vector store (auto-created by ingest.py)
├── requirements.txt
├── .env                    # GROQ_API_KEY goes here (never commit this)
└── README.md
```

---

## Setup & Installation

### 1. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd ecommerce_support_agent
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` contents:
```
langchain
langchain-groq
langchain-community
chromadb
streamlit
python-dotenv
```

### 3. Get a free Groq API key

1. Go to [console.groq.com](https://console.groq.com)
2. Sign up (free, no credit card)
3. Create an API key under **API Keys**

### 4. Set up your environment file

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

### 5. Generate the data files

The `data/` folder must contain:
- `orders.json` — 25 orders. Each order must have: `id`, `customer_id`, `status`, `eta`, `items`, `total`, `tracking_link`, `carrier`. Statuses should include: `delivered`, `shipped`, `delayed`, `cancelled`, `returned`. At least 3 orders in `delayed` status.
- `products.json` — 40 products. Each product must have: `id`, `name`, `category`, `price`, `in_stock`, `rating`, `warranty`, `specs` (object), `description`, `tags` (array).
- `returns.json` — start with an empty array: `[]`
- `product_catalog.txt` — one line per product, format: `{name} | {category} | {description} | {specs summary} | Price: {price}`

Categories for products: Electronics, Fashion, Home & Kitchen, Beauty, Sports & Fitness.

### 6. Ingest the product catalog into ChromaDB

```bash
python ingest.py
```

This runs once and creates the `products_db/` folder. Re-run only if you change `product_catalog.txt`.

### 7. Run the app

```bash
streamlit run app.py
```

---

## How the Agent Works

### Tool selection

The LangChain agent reads the **docstring** of each `@tool` function to decide when to call it. The docstrings are not just documentation — they are the routing instructions the LLM sees. Every tool docstring must be clear and specific.

### Tool execution flow (example: delayed order → refund)

```
User: "Where's ORD-1234? It was supposed to arrive yesterday."
  → Agent calls: get_order_status("ORD-1234")
  → Returns: {status: "delayed", reason: "weather", eta: "tomorrow", total: 2499}
  → Agent responds: "Your order is delayed due to bad weather. New ETA is tomorrow. Want to wait or get a refund?"

User: "Refund please."
  → Agent calls: process_refund("ORD-1234")
  → Returns: {refund_id: "REF-456", amount: 2499}
  → Agent responds: "Refund of Rs. 2,499 initiated. Reference ID: REF-456. Reflects in 5–7 business days."
```

### Guards built into the tools (not the LLM)

The following checks are implemented in Python code, not left to the LLM:

| Guard | Where it lives | What it does |
|---|---|---|
| Delivered-only returns | `initiate_return()` | Calls `get_order_status` internally; raises error if status ≠ `delivered` |
| No duplicate refunds | `process_refund()` | Checks if `refund_id` already exists on order before generating |
| Not-found handling | `get_order_status()` | Returns `{"error": "Order not found"}` — agent is instructed to relay this honestly |

### Multi-turn memory

The full `chat_history` is passed to the `AgentExecutor` on every turn via Streamlit's `session_state`. The agent can refer back to anything said earlier in the conversation.

---

## The 6 Tools

### `get_order_status(order_id: str) → dict`
Looks up an order from `orders.json` by ID. Returns the full order object including status, ETA, items, carrier, and tracking link. If not found, returns `{"error": "Order ORD-XXXX not found"}`.

### `process_refund(order_id: str) → dict`
Checks for an existing `refund_id` on the order — if one exists, returns it without creating a duplicate. Otherwise generates `REF-{timestamp}`, writes it back to `orders.json`, and returns the refund ID and amount.

### `search_products(query: str) → list`
Runs a ChromaDB similarity search over the embedded product catalog. Returns the top 3 matching products with name, price, rating, and a short description. Used for natural language browsing ("wireless earbuds under 2000").

### `get_product_info(product_id: str) → dict`
Looks up a single product from `products.json` by ID. Returns the full product object including specs, warranty, in-stock status, and shipping estimate.

### `initiate_return(order_id: str, reason: str) → dict`
First calls `get_order_status` to verify the order is `delivered`. If not, returns an error. If yes, generates `RET-{timestamp}`, appends the return to `returns.json`, and returns the return ID and pickup window.

### `check_return_status(return_id: str) → dict`
Looks up a return from `returns.json` by ID. Returns the current status from the return lifecycle: `pickup_scheduled → picked_up → item_received → refund_processing → refund_done`.

---

## Sample Conversation Flows

### Flow 1: Delayed order → refund
```
User:  "Where's my order ORD-1234?"
Agent: [calls get_order_status] → "Delayed due to weather. ETA tomorrow. Want to wait or refund?"
User:  "Refund please."
Agent: [calls process_refund] → "Refund of Rs. 2,499 initiated. REF-456. 5–7 business days."
```

### Flow 2: Wrong size return
```
User:  "I got the wrong size for ORD-2025. Want to return it."
Agent: [calls get_order_status → delivered] [calls initiate_return] → "Return filed. RET-789. Pickup May 9."
User:  "Can you find size L of the same shirt?"
Agent: [calls search_products] → "Same shirt in L is available at Rs. 1,299."
```

### Flow 3: Product Q&A
```
User:  "Looking for wireless earbuds under Rs. 2,000 with good battery."
Agent: [calls search_products] → "Top 3: boAt Airdopes 141 (42hr, Rs. 1,599), Realme Buds Air 3..."
User:  "Tell me more about the boAt one. What's the warranty?"
Agent: [calls get_product_info("P-501")] → "1-year manufacturer warranty. IPX4. In stock."
```

---

## Streamlit UI Features

- **Customer selector** — dropdown at the top to switch between test customers (different customer IDs load different orders in sidebar)
- **Sidebar** — shows the selected customer's recent orders (ID, status, total) pulled live from `orders.json`
- **Chat interface** — `st.chat_input` + `st.chat_message` with `user` and `assistant` roles
- **Session state** — `chat_history` persists across turns within the session; resets on customer switch

---

## Definition of Done

The project is complete when all 6 boxes below are checked:

- [ ] Customer can track an order by ID and get accurate status, ETA, and carrier info
- [ ] Return flow works end-to-end: verification → RET-ID → persists to `returns.json`
- [ ] Refund flow generates a unique REF-ID and does not duplicate on retry
- [ ] Product search returns relevant results for varied natural language queries
- [ ] Agent handles invalid order IDs gracefully — states "not found", does not hallucinate a status
- [ ] All 3 sample conversation flows work end-to-end in the Streamlit UI

---

## Common Pitfalls

**Agent confuses tracking with returning** — The system prompt must include explicit examples: `"where is my order" → call get_order_status. "I want to return" → verify delivered first, then initiate_return`.

**Returns filed on undelivered orders** — Handle this in Python inside `initiate_return`, not in the prompt. The LLM cannot be trusted for this guard.

**Duplicate refunds** — Check for `refund_id` key on the order object before writing. Return the existing refund ID if found.

**Hallucinated order statuses** — If `get_order_status` returns an error dict, the system prompt must explicitly say: "If the tool returns an error, tell the customer the order was not found. Do not invent a status."

**Context lost across turns** — Pass `chat_history` from `st.session_state` into `executor.invoke()` on every single call. If you forget this, the agent cannot resolve pronouns like "that one" or "it".

**ChromaDB not finding relevant products** — Index with rich text: name + category + description + specs + tags, not just name. Use `k=3` not `k=1`.

---

## Stretch Goals

After the core is working:

1. **`escalate_to_human` tool** — creates a support ticket JSON when agent cannot resolve, hands off with conversation context
2. **Sentiment detection** — detect caps/exclamation marks/words like "unacceptable" in system prompt; acknowledge frustration before solving
3. **`recommend_alternatives` tool** — when `get_product_info` returns `in_stock: false`, auto-call `search_products` for similar items
4. **Email confirmations** — send return/refund confirmation via `smtplib` with Gmail App Password
5. **Manager dashboard** — second Streamlit page showing query volume, tool call frequency, escalation rate

---

## Resume Bullet (copy this)

> Built an autonomous e-commerce customer support agent that handles order tracking, returns, refunds, and product Q&A using RAG over a product catalog combined with 6 transactional tools over a mock orders database. Resolves multi-turn queries end-to-end with graceful escalation handling. Stack: LangChain, Groq LLM, ChromaDB, Streamlit.