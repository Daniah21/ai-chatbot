from anyio.lowlevel import checkpoint
from dotenv import load_dotenv
import os
from datetime import datetime
import uuid
from langchain_classic.agents import create_react_agent
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
import gradio as gr
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

def get_date():
    """GET CURRENT DATE"""
    return datetime.now().strftime("%Y-%m-%d")

search_tool = TavilySearchResults()
conn = sqlite3.connect("chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

llm = ChatOllama(model= "qwen2.5:7b")
tools = [get_date,search_tool]



system_prompt=""""
You are an assistant
answer all user's queries.
use the get_date tool ONLY when the user explicitly asking about the today's date.
use the search_tool for answering questions that require up to date information.
"""

agent = create_react_agent(
    model=llm,
    tools=tools,
    checkpointer=checkpointer
)


def chat(message, history, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke(
        input={"messages": [{"role": "user", "content": message}]},
        config=config
    )
    last_response = response['messages'][-1].content
    return last_response

with gr.Blocks() as demo:
    gr.Markdown("#Ai Chatbot")
    thread_id= gr.State(value=lambda:str(uuid.uuid4()))
    gr.ChatInterface(fn=chat,additional_inputs=[thread_id])

demo.launch()