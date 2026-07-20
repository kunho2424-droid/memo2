import json
import os
import uuid
from datetime import date

import pandas as pd
import streamlit as st

DATA_FILE = "transactions.json"

CATEGORIES = {
    "수입": ["월급", "용돈", "기타"],
    "지출": ["식비", "교통", "문화", "기타"],
}

TYPE_LABELS = {"income": "수입", "expense": "지출"}
TYPE_VALUES = {"수입": "income", "지출": "expense"}


def load_transactions():
    if not os.path.exists(DATA_FILE):
        return []
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_transactions(transactions):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(transactions, f, ensure_ascii=False, indent=2)


def add_transaction(tx):
    transactions = load_transactions()
    transactions.append(tx)
    save_transactions(transactions)


def update_transaction(tx_id, updates):
    transactions = load_transactions()
    for i, tx in enumerate(transactions):
        if tx["id"] == tx_id:
            transactions[i] = {**tx, **updates}
            break
    save_transactions(transactions)


def delete_transaction(tx_id):
    transactions = [tx for tx in load_transactions() if tx["id"] != tx_id]
    save_transactions(transactions)


def current_year_month():
    return date.today().strftime("%Y-%m")


st.set_page_config(page_title="가계부", page_icon="\U0001F4B0", layout="centered")
st.title("가계부")

if "editing_id" not in st.session_state:
    st.session_state.editing_id = None
if "confirm_delete_id" not in st.session_state:
    st.session_state.confirm_delete_id = None

transactions = load_transactions()
year_month = current_year_month()
this_month = [tx for tx in transactions if tx["date"].startswith(year_month)]

total_income = sum(tx["amount"] for tx in this_month if tx["type"] == "income")
total_expense = sum(tx["amount"] for tx in this_month if tx["type"] == "expense")
balance = total_income - total_expense

# --- 대시보드 ---
col1, col2, col3 = st.columns(3)
col1.metric("당월 총수입", f"{total_income:,.0f}원")
col2.metric("당월 총지출", f"{total_expense:,.0f}원")
col3.metric("당월 잔액", f"{balance:,.0f}원")
if balance < 0:
    col3.markdown(":red[잔액이 마이너스입니다]")

st.subheader("지출 카테고리 비중")
expense_by_category = {}
for tx in this_month:
    if tx["type"] == "expense":
        expense_by_category[tx["category"]] = (
            expense_by_category.get(tx["category"], 0) + tx["amount"]
        )

if expense_by_category:
    chart_df = pd.DataFrame(
        [
            {"카테고리": cat, "금액": expense_by_category[cat]}
            for cat in CATEGORIES["지출"]
            if cat in expense_by_category
        ]
    ).set_index("카테고리")
    st.bar_chart(chart_df)
else:
    st.caption("이번 달 지출 내역이 없습니다.")

st.divider()

# --- 내역 추가 / 수정 폼 ---
editing_tx = None
if st.session_state.editing_id:
    editing_tx = next(
        (tx for tx in transactions if tx["id"] == st.session_state.editing_id), None
    )
    if editing_tx is None:
        st.session_state.editing_id = None

form_key_suffix = st.session_state.editing_id or "new"

st.subheader("내역 수정" if editing_tx else "내역 추가")

default_type_label = TYPE_LABELS[editing_tx["type"]] if editing_tx else "수입"
type_label = st.selectbox(
    "유형",
    options=["수입", "지출"],
    index=["수입", "지출"].index(default_type_label),
    key=f"type_select_{form_key_suffix}",
)

category_options = CATEGORIES[type_label]
default_category = (
    editing_tx["category"]
    if editing_tx and editing_tx["category"] in category_options
    else category_options[0]
)

with st.form(f"tx_form_{form_key_suffix}", clear_on_submit=not editing_tx):
    tx_date = st.date_input(
        "날짜",
        value=date.fromisoformat(editing_tx["date"]) if editing_tx else date.today(),
    )
    category = st.selectbox(
        "카테고리",
        options=category_options,
        index=category_options.index(default_category),
    )
    amount = st.number_input(
        "금액",
        min_value=0,
        step=1000,
        value=int(editing_tx["amount"]) if editing_tx else 0,
    )
    memo = st.text_input("메모", value=editing_tx["memo"] if editing_tx else "")

    submitted = st.form_submit_button("수정 완료" if editing_tx else "추가")

    if submitted:
        if amount <= 0:
            st.error("금액은 0보다 큰 숫자로 입력해주세요.")
        else:
            tx_type = TYPE_VALUES[type_label]
            if editing_tx:
                update_transaction(
                    editing_tx["id"],
                    {
                        "date": tx_date.isoformat(),
                        "type": tx_type,
                        "category": category,
                        "amount": amount,
                        "memo": memo,
                    },
                )
                st.session_state.editing_id = None
            else:
                add_transaction(
                    {
                        "id": str(uuid.uuid4()),
                        "date": tx_date.isoformat(),
                        "type": tx_type,
                        "category": category,
                        "amount": amount,
                        "memo": memo,
                    }
                )
            st.rerun()

if editing_tx and st.button("취소"):
    st.session_state.editing_id = None
    st.rerun()

st.divider()

# --- 내역 목록 ---
st.subheader("내역 목록")
fcol1, fcol2 = st.columns(2)
month_filter = fcol1.selectbox("기간", ["당월만", "전체"], key="month_filter")
type_filter = fcol2.selectbox("유형", ["전체", "수입", "지출"], key="type_filter")

filtered = transactions
if month_filter == "당월만":
    filtered = [tx for tx in filtered if tx["date"].startswith(year_month)]
if type_filter != "전체":
    filtered = [tx for tx in filtered if tx["type"] == TYPE_VALUES[type_filter]]

filtered = sorted(filtered, key=lambda tx: tx["date"], reverse=True)

if not filtered:
    st.info("내역이 없습니다.")
else:
    header = st.columns([1.1, 0.7, 0.8, 1, 1.6, 0.7, 0.7])
    for col, label in zip(header, ["날짜", "유형", "카테고리", "금액", "메모", "", ""]):
        col.markdown(f"**{label}**")

    for tx in filtered:
        c1, c2, c3, c4, c5, c6, c7 = st.columns([1.1, 0.7, 0.8, 1, 1.6, 0.7, 0.7])
        c1.write(tx["date"])
        c2.write(TYPE_LABELS[tx["type"]])
        c3.write(tx["category"])
        c4.write(f"{tx['amount']:,.0f}원")
        c5.write(tx.get("memo", ""))

        if c6.button("수정", key=f"edit_{tx['id']}"):
            st.session_state.editing_id = tx["id"]
            st.session_state.confirm_delete_id = None
            st.rerun()

        if st.session_state.confirm_delete_id == tx["id"]:
            if c7.button("확인", key=f"confirm_{tx['id']}"):
                delete_transaction(tx["id"])
                if st.session_state.editing_id == tx["id"]:
                    st.session_state.editing_id = None
                st.session_state.confirm_delete_id = None
                st.rerun()
        else:
            if c7.button("삭제", key=f"delete_{tx['id']}"):
                st.session_state.confirm_delete_id = tx["id"]
                st.rerun()
