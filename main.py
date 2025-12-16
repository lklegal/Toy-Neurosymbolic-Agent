from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model = init_chat_model("gpt-4o-mini")
history = [SystemMessage("You are a Large Language Model.")]

while True:
    message = input(">>>")
    if message == "/exit":
        break
    history.append(HumanMessage(message))
    response = ""
    for chunk in model.stream(history):
        response += chunk.content
        print(chunk.content, end="", flush=True)
    print("\n")
    history.append(AIMessage(response))