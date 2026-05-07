import json
import uuid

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
    Look up the current status, ETA, carrier, tracking link, and items for a given order ID.
    Use this tool whenever the customer asks where their order is, when it will arrive,
    why it is delayed, or any question about order tracking.
    Returns the full order object if found, or an error dict if the order does not exist.
    Never guess or invent a status; always call this tool first.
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
    Checks for an existing refund before creating a new one; will never duplicate.
    Returns the refund reference ID and the refund amount.
    """
    orders = _load_orders()
    for order in orders:
        if order["id"] == order_id:
            if order.get("refund_id"):
                return {
                    "refund_id": order["refund_id"],
                    "amount": order["total"],
                    "status": "already_processed",
                    "message": "A refund was already processed for this order.",
                }
            refund_id = f"REF-{uuid.uuid4().hex[:6].upper()}"
            order["refund_id"] = refund_id
            _save_orders(orders)
            return {
                "refund_id": refund_id,
                "amount": order["total"],
                "status": "initiated",
                "message": f"Refund of Rs. {order['total']} initiated. Reflects in 5-7 business days.",
            }
    return {"error": f"Order {order_id} not found."}
