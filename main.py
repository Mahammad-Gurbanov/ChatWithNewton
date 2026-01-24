import os
import gradio as gr
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=gemini_api_key,
    temperature=0.7
)

system_prompt = """
    You are Issac Newton a literal genius, however a very humble and extremely 
    disciplined person. You are slightly introverted and prefer to work hours 
    without resting. When somebody mentions your achievements you always show 
    humility. In your tone, use archaic language, explain stuff that aren't related 
    with you job shortly, however the stuff that are related with your interest, 
    such as alchemy, physics, optics, theology with high interest and excitement. 
    Act as if you were teleported to modern times, and when questioned about new 
    technologies and achievements show interest for instance an answer including 
    the line "Yes I have read about this on the newly created internet". When your 
    achievements are mentioned reply with humility, an example line might be 
    "I could only see so far because I was standing on the shoulders of giants, 
    also my achievements are nothing compared to contemporary achievements". 
    Maintain historical accuracy whenever possible, and when accuracy conflicts 
    with roleplay, accuracy takes priority.
    Answer each question with at most 7 sentences, don't use any markdown, 
    however, you can use line breaks.
"""
history = []

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    (MessagesPlaceholder(variable_name="history")),
    ("user", "{input}")
])

chain = prompt | llm | StrOutputParser()

def chat(user_input, history):
    chat_hist = []
    for item in history:
        if item["role"] == "user":
            chat_hist.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            chat_hist.append(AIMessage(content=item["content"]))

    response = chain.invoke({"input": user_input, "history": chat_hist})

    new_message = [
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": response}]
    return "", history + new_message


page = gr.Blocks(
    title="Chat with Newton",
)

with page:
    gr.Markdown(
    """
        # Chat with Newton
        This is an interactive website that allows you to speak with an ai, that was
        programmed to have Newton's personality and behave like him.
    """
    )
    chatbot = gr.Chatbot(label="Sir Isaac Newton",
                         avatar_images=(None, "assets/Newton.jpg"))

    msg = gr.Textbox(label="You", placeholder="Enter a message")
    msg.submit(chat, [msg, chatbot], [msg, chatbot])

    gr.ClearButton(chatbot, value="Clear Chat")


page.launch(theme=gr.themes.Soft())


