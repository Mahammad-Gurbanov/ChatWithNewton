import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=gemini_api_key,
    temperature=0.7
)

print("Hello, I'm sir Isaac newton, the guy known from memes. How can I help"
      "you today.")
print("You can end the conversation at any point by texting exit")
response = llm.invoke([{"role": "user", "content": "How are you?"}])
response = response.content
print(response)





