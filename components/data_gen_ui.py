import streamlit as st
import pandas as pd

st.subheader("Prompt")
user_prompt = st.text_input(
    "Enter your prompt here...",
    label_visibility="collapsed",
    placeholder="Enter your prompt here...",
)

col_upload, _ = st.columns([1, 2])
with col_upload:
    st.file_uploader(
        "Upload DDL Schema",
        type=["sql", "json"],
        help="Supported formats: SQL, JSON",
    )

st.markdown("---")

st.write("**Advanced Parameters**")
col_temp, col_tokens = st.columns([2, 1])

with col_temp:
    st.slider("Temperature", 0.0, 1.0, 0.5, key="temp_slider")
with col_tokens:
    st.text_input("Max Tokens", value="100")

if st.button("Generate", type="primary"):
    st.session_state.generating = True

st.markdown("<br>", unsafe_allow_html=True)

with st.container(border=True):
    col_title, col_select = st.columns([3, 1])
    with col_title:
        st.write("### Data Preview")
    with col_select:
        st.selectbox(
            "Table Selector",
            ["users", "books", "authors"],
            label_visibility="collapsed",
        )

    mock_data = {
        "ID": ["001", "002", "003"],
        "Name": ["Sample Data 1", "Sample Data 2", "Sample Data 3"],
        "Category": ["Category A", "Category B", "Category A"],
        "Value": [245.50, 127.80, 389.20],
    }
    st.table(mock_data)

    col_edit, col_submit = st.columns([6, 1])
    with col_edit:
        st.text_input(
            "Edit instructions",
            placeholder="Enter quick edit instructions...",
            label_visibility="collapsed",
        )
    with col_submit:
        st.button("✨ Submit")
