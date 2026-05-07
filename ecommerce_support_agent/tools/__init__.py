from tools.orders import get_order_status, process_refund
from tools.products import get_product_info, search_products
from tools.returns import check_return_status, initiate_return


all_tools = [
    get_order_status,
    process_refund,
    search_products,
    get_product_info,
    initiate_return,
    check_return_status,
]
