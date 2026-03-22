import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from core.engine import GeminiEngine
from core.database import DatabaseManager

st.markdown(
    """
    <style>
    .stApp, .stAppToolbar  { background-color: #f8f9fa; }
    .stMainBlockContainer { padding: 2rem; }
    
    [data-testid="stLayoutWrapper"] > div {
        background-color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

engine = GeminiEngine()
db = DatabaseManager()

st.header("Talk to your data")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "ddl_content" not in st.session_state:
    st.session_state.ddl_content = ""
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg.get("intent") == "general_chat" or msg["role"] == "user":
            st.write(msg["content"])

        if msg.get("intent") == "data_query" and "sql" in msg:
            sql_key = f"sql_editor_{i}"
            edited_sql = st.text_area(
                "Source Query (Edit to refresh data)",
                value=msg["sql"],
                height=150,
                key=sql_key,
            )

            if edited_sql != msg["sql"]:
                try:
                    new_df = db.execute_raw_sql(edited_sql)
                    msg["sql"] = edited_sql
                    msg["df"] = new_df
                    st.rerun()
                except Exception as e:
                    st.error(f"Execution Error: {str(e)}")

            if "df" in msg:
                st.dataframe(msg["df"])

        if "plot_fig" in msg:
            st.pyplot(msg["plot_fig"])

if prompt := st.chat_input("Ask a question about your data..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()

if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    user_prompt = st.session_state.messages[-1]["content"]

    with st.chat_message("assistant"):
        with st.spinner("Gemini is analyzing context and generating response..."):
            history_context = st.session_state.messages[:-1]
            res = engine.get_analytics_response(
                user_prompt, st.session_state.ddl_content, history_context
            )

        is_safe = res.get("is_safe", True)
        intent = res.get("intent", "general_chat")
        explanation = res.get("explanation", "")
        trace_id = res.get("trace_id")

        if not is_safe:
            st.warning(explanation)
            st.session_state.messages.append(
                {"role": "assistant", "content": explanation, "intent": "general_chat"}
            )
            st.stop()

        msg_data = {"role": "assistant", "content": explanation, "intent": intent}

        if intent == "general_chat":
            st.markdown(explanation)

        elif intent == "data_query":
            sql = res.get("sql", "")
            if sql:
                try:
                    df = db.execute_raw_sql(sql)
                    st.dataframe(df)
                    msg_data["sql"] = sql
                    msg_data["df"] = df

                    engine.run_sql_eval(
                        trace_id=trace_id,
                        ddl=st.session_state.ddl_content,
                        user_prompt=user_prompt,
                        generated_sql=sql,
                    )
                except Exception as e:
                    st.error(f"Initial Execution Error: {str(e)}")
                    msg_data["sql"] = sql

        elif intent == "visualization":
            sql = res.get("sql")
            plot_code = res.get("plot_code")
            if sql and plot_code:
                try:
                    df = db.execute_raw_sql(sql)
                    fig, ax = plt.subplots(figsize=(10, 4))
                    exec(plot_code, {"sns": sns, "plt": plt, "df": df, "ax": ax})
                    st.pyplot(fig)
                    msg_data["plot_fig"] = fig
                    msg_data["sql"] = sql
                    msg_data["df"] = df
                except Exception as e:
                    st.error(f"Visualization Error: {str(e)}")

        st.session_state.messages.append(msg_data)
        st.rerun()
