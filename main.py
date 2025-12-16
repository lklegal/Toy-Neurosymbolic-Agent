from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolCall, ToolMessage
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()

@tool
def CountLetterInString(letterToCount: str, stringToCountTheLetterIn: str) -> int:
    """Counts how many occurrences of a certain letter there are in a string.
    For exemple, how many r's there are in the word strawberry"""
    lowerCaseLetter = letterToCount.lower()
    lowerCaseString = stringToCountTheLetterIn.lower()
    count = 0
    for character in lowerCaseString:
        if character == lowerCaseLetter:
            count += 1
    return count

@tool
def CompareNumbers(firstNumber: int|float, secondNumber: int|float) -> str:
    """Compares two numbers and returns a string describing which one is bigger,
    or if both are equal."""
    if firstNumber > secondNumber:
        return f"{firstNumber} is greater than {secondNumber}."
    elif secondNumber > firstNumber:
        return f"{secondNumber} is greater than {firstNumber}."
    else:
        return f"{firstNumber} and {secondNumber} are the same number."

model = init_chat_model("gpt-4o-mini", temperature = 1.0)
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
    history.append(AIMessage(response))
    print("\n")