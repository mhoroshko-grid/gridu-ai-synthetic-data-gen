import streamlit as st


st.set_page_config(
    page_title="GenAI Data Architect",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #fdfdfd;
        border-right: 1px solid #e6e6e6;
    }

    [data-testid="stSidebar"]::before {
        content: "Data Assistant;
        margin-left: 20px;
        margin-top: 20px;
        font-size: 30px;
        position: relative;
        top: 100px;
    }
    
    [data-testid="stSidebarNavItems"] label {
        font-size: 16px !important;
        padding: 8px 0px;
    }
    
    [data-testid="stSidebarNavSeparator"] {
        display: none;
    }
    
        
    [data-testid="stSidebarUserContent"] {
        position: relative;
        top: -140px;
        padding: 0;
    }
    </style>
""",
    unsafe_allow_html=True,
)

st.sidebar.title("Data Assistant")

data_gen_page = st.Page(
    "components/data_gen_ui.py", title="Data Generation", icon=":material/database:"
)
chat_page = st.Page(
    "components/chat_ui.py", title="Talk to your data", icon=":material/chat:"
)

pg = st.navigation([data_gen_page, chat_page], expanded=False)

pg.run()
