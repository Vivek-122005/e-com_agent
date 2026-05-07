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
    to return an item, for example: wrong size, damaged, changed mind, wrong item received.
    This tool first verifies the order is in delivered status. If the order is not
    delivered, it returns an error; do not attempt to override this check.
    Valid reason values: wrong_size, damaged, changed_mind, wrong_item, defective.
    Returns the return ID and the scheduled pickup window.
    """
    with open(ORDERS_PATH) as f:
        orders = json.load(f)

    order = next((item for item in orders if item["id"] == order_id), None)
    if not order:
        return {"error": f"Order {order_id} not found."}
    if order["status"] != "delivered":
        return {
            "error": (
                f"Returns can only be filed for delivered orders. Order {order_id} "
                f"is currently '{order['status']}'. Please wait for delivery before filing a return."
            )
        }

    return_id = f"RET-{uuid.uuid4().hex[:6].upper()}"
    pickup_date = (datetime.now() + timedelta(days=2)).strftime("%B %d")
    new_return = {
        "return_id": return_id,
        "order_id": order_id,
        "reason": reason,
        "status": "pickup_scheduled",
        "pickup_window": f"{pickup_date}, 10 AM - 7 PM",
        "created_at": datetime.now().isoformat(),
    }

    returns = _load_returns()
    returns.append(new_return)
    _save_returns(returns)

    return {
        "return_id": return_id,
        "pickup_window": new_return["pickup_window"],
        "status": "pickup_scheduled",
        "message": (
            f"Return filed. Pickup scheduled for {pickup_date}, 10 AM - 7 PM. "
            "Refund will be processed within 7 days of item receipt."
        ),
    }


@tool
def check_return_status(return_id: str) -> dict:
    """
    Check the current status of an existing return by return ID, such as RET-A1B2C3.
    Use this tool when the customer asks about a return they previously filed.
    Returns the return status, pickup window, and order ID.
    Possible statuses: pickup_scheduled, picked_up, item_received, refund_processing, refund_done.
    """
    returns = _load_returns()
    for ret in returns:
        if ret["return_id"] == return_id:
            return ret
    return {"error": f"Return {return_id} not found. Please check the return ID."}
