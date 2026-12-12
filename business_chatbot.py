import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

# ── Load business info ──
with open("business_faq.txt", "r", encoding="utf-8") as f:
    business_info = f.read()

# Extract business name for UI
business_name = "Sharma Coaching Institute"
for line in business_info.split("\n"):
    if line.startswith("BUSINESS NAME:"):
        business_name = line.replace("BUSINESS NAME:", "").strip()
        break

# ── Page setup ──
st.set_page_config(
    page_title=f"{business_name} — AI Assistant",
    page_icon="🎓",
    layout="centered"
)

st.title(f"🎓 {business_name}")
st.caption("AI Assistant — Ask me anything about our institute")

api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", "")

@st.cache_resource
def get_chain():
    llm = ChatGroq(api_key=api_key, model="openai/gpt-oss-120b", temperature=0.3)
    parser = StrOutputParser()
    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant for {business_name}.
Answer questions using ONLY the information below.
Be friendly, helpful, and concise.
If the answer is not in the information, say:
"I don't have that information. Please call us at our contact number."

Business Information:
{business_info}

Customer Question: {question}

Answer:
""")
    return prompt | llm | parser

chain = get_chain()

# ── Session state ──
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Welcome message
    st.session_state.messages.append({
        "role": "assistant",
        "content": f"Hello! 👋 Welcome to {business_name}. I'm your AI assistant. How can I help you today?"
    })

# ── Display chat ──
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ── Input ──
question = st.chat_input("Ask about courses, fees, timings...")

if question:
    with st.chat_message("user"):
        st.write(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = chain.invoke({
                "business_name": business_name,
                "business_info": business_info,
                "question": question
            })
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

# ── Sidebar ──
with st.sidebar:
    st.header(f"📞 Contact Us")
    st.write("**Phone:** 9876543210")
    st.write("**Email:** sharma.coaching@gmail.com")
    st.write("**Location:** Vijay Nagar, Indore")
    st.divider()
    st.caption("Powered by AI")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()