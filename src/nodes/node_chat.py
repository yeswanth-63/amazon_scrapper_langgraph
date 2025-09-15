import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from llm import chat_model

def chat_node(user_text: str) -> str: 
    """ 
    Node: Generic assistant reply for casual conversation. 
    """ 
    prompt = [ ("system", "You are a helpful assistant."), 
               ("human", user_text), 
             ]
    resp = chat_model.invoke(prompt)
    return resp.content