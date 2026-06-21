import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import torch

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError(
        "❗️ HF_TOKEN not found. Please set it in a .env file or the environment."
    )

huggingface_repo_id = "microsoft/Phi-3-mini-4k-instruct"


# Step 1: Setup LLM (Phi-3 locally with transformers, with rope_scaling disabled if broken)
class LocalPhi3Chat:
    def __init__(self, model_id: str):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
        )

        # Load config
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)

        # If rope_scaling is malformed, remove it entirely
        if getattr(config, "rope_scaling", None):
            if "type" not in config.rope_scaling:
                # Disable rope_scaling to avoid errors
                config.rope_scaling = None

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            config=config,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="eager",
        )

    def chat(self, messages: list[dict]) -> str:
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=512,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return response


local_llm = LocalPhi3Chat(huggingface_repo_id)


# Step 2: Custom prompt template
custom_prompt_template = """
You are a helpful assistant that answers questions based on the context provided.
If you don't know the answer, just say "I don't answer the question because the content related to that question is not available in the provided context."
and don't try to make up an answer.


context: {context}
question: {question}


Start the answer with "Answer: " and provide a detailed response based on the context.
"""


def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(
        template=custom_prompt_template,
        input_variables=["context", "question"]
    )
    return prompt


# Step 3: Load FAISS Vector Database
DB_FAISS_PATH = "vector_db/faiss_db"
embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embeddings_model, allow_dangerous_deserialization=True)


# Step 4: Wrapper to use local Phi-3 with LangChain's LLM interface
from langchain_core.language_models.llms import LLM
from pydantic import PrivateAttr
from typing import List, Optional

class Phi3LLMWrapper(LLM):
    _local_chat: LocalPhi3Chat = PrivateAttr()

    def __init__(self, local_chat: LocalPhi3Chat):
        super().__init__()
        self._local_chat = local_chat

    @property
    def _llm_type(self) -> str:
        return "phi3_local"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        response = self._local_chat.chat(messages)
        return response

    @property
    def _identifying_params(self) -> dict:
        return {}


phi3_llm = Phi3LLMWrapper(local_llm)


# Step 5: Creating the RetrievalQA chain with custom prompt
qa_chain = RetrievalQA.from_chain_type(
    llm=phi3_llm,
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": set_custom_prompt(custom_prompt_template)}
)


# Step 6: Invoke with a single query
user_query = "Write query here: "
response = qa_chain.invoke({"query": user_query})
print("Answer:", response['result'])
print("Source Documents:", response['source_documents'])
