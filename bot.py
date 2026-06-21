import os
from html import escape
from pathlib import Path
from typing import Any, Optional

import streamlit as st
import torch
from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.language_models.llms import LLM
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from pydantic import PrivateAttr
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


load_dotenv()

DB_FAISS_PATH = Path("vector_db/faiss_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LOCAL_MODEL = os.getenv("HF_LOCAL_MODEL_ID", "microsoft/Phi-3-mini-4k-instruct")
DEFAULT_REMOTE_MODEL = os.getenv("HF_REMOTE_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.2")
DEFAULT_PROVIDER = os.getenv("HF_PROVIDER", "featherless-ai")

PROMPT_TEMPLATE = """
You are a careful medical assistant. Use only the provided context to answer.
If the answer is not available in the context, say:
"I don't answer the question because the content related to that question is not available in the provided context."

Do not invent medical facts. Do not replace professional medical care.

Context:
{context}

Question:
{question}

Answer:
"""


class LocalTransformersLLM(LLM):
    model_id: str
    max_new_tokens: int = 512
    temperature: float = 0.2
    token: Optional[str] = None

    _tokenizer: Any = PrivateAttr()
    _model: Any = PrivateAttr()

    def __init__(self, **data: Any):
        super().__init__(**data)

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            token=self.token,
            trust_remote_code=True,
        )

        config = AutoConfig.from_pretrained(
            self.model_id,
            token=self.token,
            trust_remote_code=True,
        )

        if getattr(config, "rope_scaling", None) and "type" not in config.rope_scaling:
            config.rope_scaling = None

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            config=config,
            token=self.token,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="eager",
        )

    @property
    def _llm_type(self) -> str:
        return "local_transformers"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_id": self.model_id}

    def _call(self, prompt: str, stop: Optional[list[str]] = None, **kwargs: Any) -> str:
        messages = [{"role": "user", "content": prompt}]
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self._tokenizer(text, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}

        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            generation_kwargs.update({"do_sample": True, "temperature": self.temperature})

        outputs = self._model.generate(**inputs, **generation_kwargs)
        generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        text = self._tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        if stop:
            for stop_word in stop:
                if stop_word in text:
                    text = text.split(stop_word, 1)[0].strip()

        return text


def make_prompt() -> PromptTemplate:
    return PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )


@st.cache_resource(show_spinner=False)
def load_vector_store() -> FAISS:
    if not DB_FAISS_PATH.exists():
        raise FileNotFoundError(
            "FAISS database was not found. Run create__memory_for_llm.py first."
        )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.load_local(
        str(DB_FAISS_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )


@st.cache_resource(show_spinner=False)
def load_local_llm(model_id: str, max_new_tokens: int, temperature: float, token: Optional[str]) -> LLM:
    return LocalTransformersLLM(
        model_id=model_id,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        token=token,
    )


@st.cache_resource(show_spinner=False)
def load_remote_llm(
    model_id: str,
    provider: str,
    max_new_tokens: int,
    temperature: float,
    token: str,
) -> ChatHuggingFace:
    endpoint = HuggingFaceEndpoint(
        repo_id=model_id,
        provider=provider or None,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        huggingfacehub_api_token=token,
    )
    return ChatHuggingFace(llm=endpoint, max_tokens=max_new_tokens)


def build_chain(llm: LLM | ChatHuggingFace, top_k: int) -> RetrievalQA:
    vector_store = load_vector_store()
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": top_k}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": make_prompt()},
    )


def format_source(document: Any, index: int) -> str:
    metadata = document.metadata or {}
    source = Path(metadata.get("source", "Unknown source")).name
    page = metadata.get("page")
    location = f"{source}, page {page + 1}" if isinstance(page, int) else source
    preview = " ".join(document.page_content.split())[:900]
    return escape(f"Source {index}: {location}\n\n{preview}")


st.set_page_config(page_title="Medical Chatbot", page_icon=":material/medical_services:", layout="wide")

st.markdown(
    """
    <style>
    .block-container { max-width: 980px; padding-top: 2rem; }
    [data-testid="stSidebar"] { min-width: 300px; }
    .source-box {
        border: 1px solid rgba(120, 120, 120, 0.25);
        border-radius: 8px;
        padding: 0.75rem;
        margin-bottom: 0.75rem;
        background: rgba(120, 120, 120, 0.06);
        white-space: pre-wrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Medical Chatbot")
st.caption("Answers are grounded in the loaded medical encyclopedia. For emergencies or personal diagnosis, contact a qualified clinician.")

with st.sidebar:
    st.header("Settings")
    backend = st.radio("LLM backend", ["Local model", "Hugging Face endpoint"])
    top_k = st.slider("Retrieved sources", 1, 6, 3)
    max_new_tokens = st.slider("Max answer tokens", 128, 1024, 512, step=64)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, step=0.1)

    hf_token = os.getenv("HF_TOKEN")
    if backend == "Local model":
        model_id = st.text_input("Local model", DEFAULT_LOCAL_MODEL)
        provider = ""
    else:
        model_id = st.text_input("Remote model", DEFAULT_REMOTE_MODEL)
        provider = st.text_input("Provider", DEFAULT_PROVIDER)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask a question from the loaded medical reference.",
            "sources": [],
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for idx, source_doc in enumerate(message["sources"], start=1):
                    st.markdown(
                        f'<div class="source-box">{format_source(source_doc, idx)}</div>',
                        unsafe_allow_html=True,
                    )


question = st.chat_input("Ask a medical question")

if question:
    st.session_state.messages.append({"role": "user", "content": question, "sources": []})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                if backend == "Local model":
                    llm = load_local_llm(model_id, max_new_tokens, temperature, hf_token)
                else:
                    if not hf_token:
                        raise RuntimeError("HF_TOKEN is missing from your .env file.")
                    llm = load_remote_llm(
                        model_id,
                        provider,
                        max_new_tokens,
                        temperature,
                        hf_token,
                    )

                qa_chain = build_chain(llm, top_k)
                response = qa_chain.invoke({"query": question})
                answer = response["result"].strip()
                sources = response.get("source_documents", [])

            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for idx, source_doc in enumerate(sources, start=1):
                        st.markdown(
                            f'<div class="source-box">{format_source(source_doc, idx)}</div>',
                            unsafe_allow_html=True,
                        )

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as exc:
            error_message = f"Could not generate an answer: {exc}"
            st.error(error_message)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_message, "sources": []}
            )
