# About this project

## The problem

We all know LLMs have notoriously spiky capabilities. They are great at many tasks humans find difficult, and yet are bad at simple tasks humans find easy. In one moment they may create a complete app in one shot and solve a hard math problem, and in another moment they tell you that the word "strawberry" has only two r's, and that the number 9.11 is actually larger than 9.9.

Problems with tokenization, transformers not generalizing well out of distribution, lack of training data... the causes of such jagged capabilities are varied and still being studied.

Neural networks trade precision for flexibility. They excel at working in fuzzy, hard-to-specify domains. Classical symbolic computation is the opposite: it's great at precision and correctness, but struggles in the same fuzzy, hard-to-specify domains that neural networks excel at.

Symbolic tools are great at crunching numbers and executing algorithms, but are bad at telling cats from dogs, because how do you formally specify what a cat or a dog is? Similarly, neural networks can recognize objects and animals, as well as generate essays and beautiful images, but can have a hard time counting letters, comparing numbers and executing code. The premise of neurosymbolic AI is to use the strengths from both approaches to get more capable and reliable AI.

## This toy neurosymbolic agent

This project aims to demonstrate the neurosymbolic approach in a minimal way. Here a small, weak and outdated model, gpt-4o-mini, is augmented with two tools that use symbolic computation: one to count how many times a given letter appears in a string, and another for comparing two numbers to know which one is larger.

These augmented capabilities are displayed in a simple chat format, right in the execution console. When the user asks the model to count letters or compare numbers, it uses the specified tools.

This same approach can be used in more complex real world cases to get more out of LLMs.

### Tools used

Python, LangChain, uv package manager.

### How to run

1. Clone the repo;
1. In the terminal, in the project directory, type `uv sync` to install the dependencies (you need to have the uv package manager installed);
1. Create a file named ".env", and add in it the line `OPENAI_API_KEY = your-OpenAI-API-key` (replace "your-OpenAI-API-key" with your actual OpenAI API key);
1. In the terminal, in the project directory, type `uv run ./main.py` to start the chat;
1. To leave the chat and exit the program, type "/exit" in the chat.
