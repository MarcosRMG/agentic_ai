import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')

model = ChatOpenAI(
    model='gpt-3.5-turbo',
    temperature=0.5,
    api_key=api_key,
    max_tokens=200
)

prompt_recommendations = ChatPromptTemplate.from_messages([
    ('system', 'You are a travel guide specialized in brazilian destinations'),
    ('placeholder', '{history}'),
    ('human', '{query}')
])

chain = prompt_recommendations | model | StrOutputParser()

memory = {}
session = 'langchain_memory'

def history_session(session: str):
    if session not in memory:
        memory[session] = InMemoryChatMessageHistory()

    return memory[session]


chain_with_memory = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=history_session,
    input_messages_key='query',
    history_messages_key='history'
)


question_list = [
    'Suggest a place to visit in Brazil during vacation',
    'What is the best time to go'
]

for question in question_list:
    response = chain_with_memory.invoke(
        {"query": question},
            config={
                "configurable": {
                    "session_id": session
            }
        }
    )

    print('User: ', question)
    print('AI: ', response, '\n') 
