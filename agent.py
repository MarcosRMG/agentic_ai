from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')


# Travel specification
number_days = 7
number_childrens = 2
activity = 'music'
prompt = f'Create a travel guide for {number_days} days of a family with {number_childrens} that like {activity}'

client = OpenAI(api_key=api_key)

response = client.chat.completions.create(
    model='gpt-3.5-turbo',
    messages=[
        {
            'role': 'system',
            'content': 'You are a hepfull travel assiantant for build travel itinerary'
        },
        {
            'role': 'user',
            'content': prompt
        }
    ]    
)

text_respnse = response.choices[0].message.content
print(text_response)


