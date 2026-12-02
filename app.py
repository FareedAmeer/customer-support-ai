```python
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Customer Support AI",
    page_icon="💬",
    layout="centered"
)

MODEL_ID = "itsfareed120/distilgpt2-customer-service"

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #f7f8fa;
}

.main .block-container {
    max-width: 850px;
    padding-top: 2rem;
}

.header {
    background: #172554;
    padding: 28px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.header h1 {
    color: white;
    font-size: 30px;
    margin-bottom: 8px;
}

.header p {
    color: #cbd5e1;
    margin: 0;
    font-size: 15px;
}

.stChatMessage {
    border-radius: 12px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device

# ---------------- GENERATE RESPONSE ----------------

def generate_response(question, tokenizer, model, device):

    prompt = (
        "<|system|>\n"
        "You are a helpful customer support assistant. "
        "Provide accurate, friendly and professional responses.\n"
        "<|end|>\n"
        f"<|user|>\n{question}<|end|>\n"
        "<|assistant|>\n"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256
    ).to(device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.15
        )

    generated_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    response = response.split("<|end|>")[0].strip()

    return response or (
        "I'm sorry, I couldn't generate a response. "
        "Please try again."
    )

# ---------------- HEADER ----------------

st.markdown("""
<div class="header">
    <h1>Customer Support Assistant</h1>
    <p>AI-powered assistance for your customer inquiries.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("Customer Support AI")

    st.write("Fine-tuned DistilGPT2 Transformer")

    st.divider()

    st.markdown("**About this application**")

    st.write(
        "An AI-powered assistant designed to "
        "answer customer support questions."
    )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Powered by Hugging Face and Streamlit")

# ---------------- MODEL INITIALIZATION ----------------

try:

    with st.spinner("Loading AI assistant..."):

        tokenizer, model, device = load_model()

    st.caption(f"Model ready • Running on {device}")

except Exception as e:

    st.error("Unable to load the AI model.")
    st.error(str(e))
    st.stop()

# ---------------- CHAT INTERFACE ----------------

st.subheader("How can we help you?")

st.write(
    "Ask a question about orders, shipping, "
    "subscriptions or other customer support topics."
)

# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------- USER INPUT ----------------

if question := st.chat_input("Type your question here..."):

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Preparing your response..."):

            try:

                response = generate_response(
                    question,
                    tokenizer,
                    model,
                    device
                )

                st.markdown(response)

            except Exception as e:

                response = "Sorry, something went wrong while generating the response."
                st.error(response)
                st.error(str(e))

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
```
