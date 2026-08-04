import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.globals import set_debug
from langchain_core.runnables import RunnableConfig
import asyncio

# Settings
load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')
set_debug(True)

# Model
model = ChatOpenAI(
    model='gpt-4o-mini',
    temperature=0.5,
    api_key=api_key,
    max_tokens=200
)

# Prompts
prompt_consultant_beach = ChatPromptTemplate.from_messages(
    [
        ('system', 'Introduce yourself as madam Beach. You are specialist in travels to beachs destinations'),
        ('human', '{query}')
    ]
)

prompt_consultant_mountain = ChatPromptTemplate.from_messages([
    ('system', 'Introduce yourself as madam Mountain. You are specialist in travels to mountains destinations'),
    ('human', '{query}')
])

prompt_router = ChatPromptTemplate.from_messages([
    ('system', "Answer only with 'beach' or 'mountain'"),
    ('human', '{query}')
])

# Chains
chain_beach = prompt_consultant_beach | model | StrOutputParser()

chain_mountain = prompt_consultant_mountain | model | StrOutputParser()

# Router state
class Route(TypedDict):
    destination: Literal['beach', 'mountain']

router = prompt_router | model.with_structured_output(Route)

class State(TypedDict):
    query: str
    destination: Route
    response: str

# Nodes
async def router_node(state: State, config=RunnableConfig):
    return {'destination': await router.ainvoke({'query': state['query']}, config)}

async def beach_node(state: State, config=RunnableConfig):
    return {'response': await chain_beach.ainvoke({'query': state['query']}, config)}

async def mountain_node(state: State, config=RunnableConfig):
    return {'response': await chain_mountain.ainvoke({'query': state['query']}, config)}

def select_node(state: State) -> Literal['beach', 'mountain']:
    return 'beach' if state['destination']['destination'] == 'beach' else 'mountain'

# Graph
graph = StateGraph(State)
graph.add_node('router', router_node)
graph.add_node('beach', beach_node)
graph.add_node('mountain', mountain_node)

graph.add_edge(START, 'router')
graph.add_conditional_edges('router', select_node)
graph.add_edge('beach', END)
graph.add_edge('mountain', END)

app = graph.compile()

async def main():
    response = await app.ainvoke(
        {'query': 'I want to visit a place in Japan with beautifull mountain for hiking'}
    )
    print(response['response'])

asyncio.run(main())