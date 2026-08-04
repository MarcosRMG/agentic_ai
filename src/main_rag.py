import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.globals import set_debug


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

embeddings = OpenAIEmbeddings()

document = TextLoader(
    './data/GTB_gold_Nov23.txt',
    encoding='utf-8'
).load()

files = [
    './data/GTB_gold_Nov23.pdf',
    './data/GTB_platinum_Nov23.pdf',
    './data/GTB_standard_Nov23.pdf'
]

documents = sum(
    [PyPDFLoader(file).load() for file in files],
    []
)

chunks = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=100
).split_documents(documents)

retrieval_data = FAISS.from_documents(
    chunks, embedding=embeddings
).as_retriever(search_kwargs={'K': 2})

prompt_search_insurance = ChatPromptTemplate.from_messages(
    [
        ('system', 'Answer the questions exclusivaly based on the supplied document'),
        ('human', '{query}\n\nContext: \n{context}\n\nResponse:')
    ]
)

chain = prompt_search_insurance | model | StrOutputParser()

def answer(question: str):
    chunks = retrieval_data.invoke(question)
    context = '\n\n'.join(one_chunk.page_content for one_chunk in chunks)
    return chain.invoke({
        'query': question, 'context': context
    })


print(answer('How to request a second credit card with Miles Program'))