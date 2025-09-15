import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__))) 

from llm import chat_model
from langchain.prompts import PromptTemplate

def decide_if_product_query(user_query: str) -> str:
    """
    Use LLM to classify if query is about products.
    Returns 'product' or 'general'.
    """
    template = """
    You are a classifier. 
    If the user query is about buying, searching, or finding products (like shoes, phones, laptops, etc.),
    return only the word "product".
    Otherwise, return only the word "general".

    Query: {query}
    """
    prompt = PromptTemplate.from_template(template)
    formatted = prompt.format(query=user_query)
    response = chat_model.invoke(formatted)
    label = response.content.strip().lower()
    if label.startswith("product"):
        return "product"
    else:
        return "general"


