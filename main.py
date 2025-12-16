from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, AIMessage, AIMessageChunk, ToolCall, ToolMessage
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
    
systemPrompt = """You are a helpful LLM that is fun to chat with. You try to be as accurate
as possible when answering users questions. To that end, you have access to two tools to help
you out:

- The first tool, CountLetterInString, allows you to count how many times a specific letter 
appears in some word or text. You use it, for example, if a user asks you how many r's are 
there in the word "strawberry", or things of that nature.
- The second tool, CompareNumbers, allows you to compare two numbers and see which one is
bigger, or if both are equal. You use this tool, for example, if a user asks you which is 
bigger: 9.9 or 9.11, or similar cases.

Remember: you try to be as accurate as possible! That means you ALWAYS use these tools when
appropriate, even when the question looks too simple. You can make a mistake, but the tools 
can't. Always use them for the types of queries described.
"""

model = init_chat_model("gpt-4o-mini", temperature = 1.0)
agent = create_agent(
    model=model,
    system_prompt=systemPrompt,
    tools=[CountLetterInString, CompareNumbers]
)

history = []

while True:
    message = input(">>>")
    if message == "/exit":
        break
    history.append(HumanMessage(message))
    response = ""
    for chunk in agent.stream({"messages": history}, stream_mode="messages"):
        if(isinstance(chunk[0], AIMessageChunk)):
            print(chunk[0].content, end="", flush=True)
            response += chunk[0].content
        #print(chunk)
        #print("\n\n")
    history.append(AIMessage(response))
    print("\n")