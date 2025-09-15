from dotenv import load_dotenv
import os
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__),"..", ".env"))
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from config import HUGGINGFACEHUB_API_TOKEN, HF_MODEL, HF_TASK, HF_MAX_NEW_TOKENS, HF_PROVIDER



# Initialize Hugging Face LLM
# hf_llm = HuggingFaceEndpoint(
#     repo_id=HF_MODEL,
#     task=HF_TASK,
#     max_new_tokens=HF_MAX_NEW_TOKENS,
#     do_sample=False,
#     repetition_penalty=1.03,
#     provider=HF_PROVIDER,
#     huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN
# )

# chat_model = ChatHuggingFace(llm=hf_llm)


llm_endpoint = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",
    task="text-generation",
    max_new_tokens=512,
    do_sample=False,
    repetition_penalty=1.03,
    provider="auto",
)
chat_model = ChatHuggingFace(llm=llm_endpoint)