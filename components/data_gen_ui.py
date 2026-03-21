import streamlit as st
import pandas as pd
import io
import zipfile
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

if "table_order" not in st.session_state:
    st.session_state.table_order = []
if "generated_data" not in st.session_state:
    st.session_state.generated_data = None
if "fk_context" not in st.session_state:
    st.session_state.fk_context = {}
if "is_generating" not in st.session_state:
    st.session_state.is_generating = False

prompt_placeholder = st.empty()
preview_placeholder = st.empty()

with prompt_placeholder.container(border=True):
    st.subheader("Prompt")
    user_prompt = st.text_input(
        "Enter your prompt here...",
        label_visibility="collapsed",
        placeholder="Enter your prompt here...",
        key="generation_prompt",
    )

    col_upload, _ = st.columns([2, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload DDL Schema",
            type=["sql", "ddl", "txt"],
            help="Supported formats: SQL, JSON, DDL, TXT",
        )
        if uploaded_file:
            st.session_state.ddl_content = uploaded_file.read().decode("utf-8")

    st.markdown("---")
    st.write("**Advanced Parameters**")
    col_temp, col_tokens = st.columns([2, 1])

    with col_temp:
        temp = st.slider("Temperature", 0.0, 1.0, 0.5, key="temp_slider")
    with col_tokens:
        max_t = st.text_input("Max Tokens", value="2000", key="max_tokens")

    if st.button("Generate", type="primary"):
        has_prompt = len(user_prompt.strip()) > 0
        has_ddl = (
            "ddl_content" in st.session_state
            and st.session_state.ddl_content.strip() != ""
        )

        if has_prompt and has_ddl:
            preview_placeholder.empty()
            st.session_state.is_generating = True
            st.session_state.generated_data = None
            st.rerun()
        else:
            if not has_ddl:
                st.error("Please upload a DDL schema first.")
            if not has_prompt:
                st.warning("Please enter a prompt to guide the data generation.")

st.markdown("<br>", unsafe_allow_html=True)

is_generating = st.session_state.get("is_generating", False)
has_data = st.session_state.get("generated_data") is not None

if is_generating or has_data:
    with preview_placeholder.container(border=True):
        try:
            if is_generating:
                with st.spinner("🧠 Gemini is architecting your dataset..."):
                    plan, count, style = engine.analyze_generation_plan(
                        st.session_state.ddl_content, user_prompt
                    )

                    st.session_state.table_order = plan
                    current_fk_context = {}
                    generated_dfs = {}

                    for table in plan:
                        st.toast(f"Generating {table}...")
                        data = engine.generate_data(
                            table_name=table,
                            ddl=st.session_state.ddl_content,
                            row_count=count,
                            style_notes=style,
                            temperature=temp,
                            max_tokens=max_t,
                            context=current_fk_context,
                        )
                        df = pd.DataFrame(data)
                        generated_dfs[table] = df

                        id_cols = [c for c in df.columns if "id" in c.lower()]
                        if id_cols:
                            current_fk_context[table] = df[id_cols[0]].tolist()

                    with st.spinner(
                        "🔗 Finalizing relationships and resolving circular keys..."
                    ):
                        for table in plan:
                            df = generated_dfs[table]

                            if df.isnull().values.any():
                                updated_data = engine.refine_circular_refs(
                                    table_name=table,
                                    ddl=st.session_state.ddl_content,
                                    current_data=df.to_json(),
                                    full_context=current_fk_context,
                                )
                                df = pd.DataFrame(updated_data)
                                generated_dfs[table] = df

                    for table, df in generated_dfs.items():
                        db.save_table(df, table)

                    st.session_state.fk_context = current_fk_context
                    st.session_state.generated_data = generated_dfs
                    st.session_state.is_generating = False
                    st.success("Dataset generated and circular references resolved!")
                    st.rerun()
            elif has_data:
                col_title, col_select = st.columns([3, 1])
                with col_title:
                    st.write("### Data Preview")
                with col_select:
                    selected_table = st.selectbox(
                        "Table Selector",
                        st.session_state.table_order,
                        label_visibility="collapsed",
                        key="preview_table_select",
                    )

                current_df = st.session_state.generated_data[selected_table]
                st.dataframe(current_df, use_container_width=True, hide_index=True)

                st.markdown("<br>", unsafe_allow_html=True)
                col_edit, col_submit = st.columns([6, 1])
                with col_edit:
                    edit_instr = st.text_input(
                        "Edit instructions",
                        placeholder=f"Refine {selected_table} (e.g., 'Make names more diverse')...",
                        label_visibility="collapsed",
                        key=f"edit_input_{selected_table}",
                    )
                with col_submit:
                    if st.button("✨ Submit", use_container_width=True):
                        with st.spinner(f"Refining {selected_table}..."):
                            semantic_context = {}
                            for (
                                table_name,
                                df,
                            ) in st.session_state.generated_data.items():
                                name_cols = [
                                    c
                                    for c in df.columns
                                    if any(x in c.lower() for x in ["name", "title"])
                                ]
                                id_cols = [c for c in df.columns if "id" in c.lower()]

                                if name_cols and id_cols:
                                    semantic_context[table_name] = dict(
                                        zip(df[id_cols[0]], df[name_cols[0]])
                                    )

                            updated_data = engine.refine_table(
                                table_name=selected_table,
                                ddl=st.session_state.ddl_content,
                                current_data=current_df.to_dict(orient="records"),
                                instructions=edit_instr,
                                semantic_context=semantic_context,
                                temperature=temp,
                            )

                            new_df = pd.DataFrame(updated_data)
                            st.session_state.generated_data[selected_table] = new_df
                            db.save_table(new_df, selected_table)

                            st.success("Table updated!")
                            st.rerun()

                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "x") as csv_zip:
                    for name, df in st.session_state.generated_data.items():
                        csv_zip.writestr(f"{name}.csv", df.to_csv(index=False))

                st.download_button(
                    label="📥 Download all tables as ZIP",
                    data=buf.getvalue(),
                    file_name="synthetic_dataset.zip",
                    mime="application/zip",
                    use_container_width=True,
                )
        except Exception as e:
            st.session_state.is_generating = False
            st.session_state.generated_data = None

            st.error(f"⚠️ Generation Failed: {str(e)}")
            st.info("Try increasing 'Max Tokens' or reducing the requested row count.")

            st.stop()
