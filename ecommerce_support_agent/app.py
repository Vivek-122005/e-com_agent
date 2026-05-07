import json

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from agent import create_agent_executor


st.set_page_config(page_title="E-Commerce Support", page_icon=":shopping_bags:", layout="wide")

with open("data/orders.json") as f:
    all_orders = json.load(f)

customer_ids = sorted({order["customer_id"] for order in all_orders})

with st.sidebar:
    st.title("Support Agent")
    st.markdown("---")
    selected_customer = st.selectbox("Logged in as", customer_ids)

    st.markdown("### Your recent orders")
    customer_orders = [order for order in all_orders if order["customer_id"] == selected_customer]
    for order in customer_orders[:5]:
        st.markdown(
            f"**{order['id']}** `{order['status']}`  \n"
            f"Rs. {order['total']} | {order.get('carrier', 'N/A')}"
        )

    st.markdown("---")
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.session_state.messages = []
        st.rerun()

st.title("Customer Support")
st.caption(f"Hi, {selected_customer}. How can I help you today?")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "executor" not in st.session_state:
    st.session_state.executor = None
if "last_customer" not in st.session_state:
    st.session_state.last_customer = selected_customer

if st.session_state.last_customer != selected_customer:
    st.session_state.messages = []
    st.session_state.chat_history = []
    st.session_state.executor = None
    st.session_state.last_customer = selected_customer

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_input := st.chat_input("Type your message here..."):
    context_prefix = f"[Customer ID: {selected_customer}] " if not st.session_state.messages else ""
    full_input = context_prefix + user_input

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if st.session_state.executor is None:
                st.session_state.executor = create_agent_executor()
            response = st.session_state.executor.invoke(
                {
                    "input": full_input,
                    "chat_history": st.session_state.chat_history,
                }
            )
            answer = response["output"]
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.chat_history.append(HumanMessage(content=full_input))
    st.session_state.chat_history.append(AIMessage(content=answer))
