from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, AIMessageChunk
from langchain.tools import tool
from dotenv import load_dotenv

#loading API key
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

# Mapping the names of the tools with their description. The descriptions will be concatenated
# in a string that will be shown to the user to inform them of when the model uses the
# corresponding tool.
toolNameToDescription = {
    "CountLetterInString": "count letters in a string",
    "CompareNumbers": "compare two numbers"
}

#main conversation loop
while True:
    message = input("User: ")
    if message == "/exit":
        break

    #manually managing context for better control
    history.append(HumanMessage(message))
    response = ""

    #this flag signals when to print "AI" before the AI's response in every conversation turn
    hasIdentifiedTheAI = False
    #To guarantee a tool call is not announced more than once
    tool_call_ids = set()

    #streaming with stream_mode="messages", to have better control of how streaming tokens
    #are handled, and to stream the tokens from the AI's responses in real time as they arrive
    for chunk in agent.stream({"messages": history}, stream_mode="messages"):
        #handling the AI's responses and tool calls, but not the tool results, as it isn't needed
        if isinstance(chunk[0], AIMessageChunk):
            #handling tool calls, if there are any
            for tool_call in chunk[0].tool_calls:
                tool_name = tool_call["name"]
                tool_call_id = tool_call["id"]
                if tool_name != "" and tool_call_id not in tool_call_ids:
                    tool_call_ids.add(tool_call_id)
                    #showing the user when a tool is used
                    print(f"\nUsing tool to {toolNameToDescription[tool_name]}...", end="", flush=True)
            #Identifying the AI in every conversation turn
            if not hasIdentifiedTheAI and chunk[0].content != "":
                print("\nAI: ", end="", flush=True)
                hasIdentifiedTheAI = True
            #Showing the AI's response to the user
            print(chunk[0].content, end="", flush=True)
            response += chunk[0].content
    #Managing context manually for better control
    history.append(AIMessage(response))
    print("\n")