# Step 1 - import the ChatOCIGenAI class and create an instance
# Note: Replace the model_id, service_endpoint, and compartment_id with your own values.

from langchain_community.chat_models.oci_generative_ai import ChatOCIGenAI

"""LangChain supports many different language models that can be used interchangeably. 
ChatModels are instances of LangChain Runnables, meaning they expose a standard interface for interaction.
"""

llm = ChatOCIGenAI(
    model_id="cohere.command-r-plus-08-2024",
    service_endpoint="https://inference.generativeai.us-chicago-1.oci.oraclecloud.com",
    compartment_id="ocid1.compartment.oc1.aaaaaaa2gc3reau2dcrbzedw4yy3ol7zjcpmawupt46ekcshjlolkwibga",
    model_kwargs={"max_tokens": 200}
)

# Step 2 - invoke llm with a fixed text input

response = llm.invoke("Tell me one fact about space", temperature=0.7)
print("Scenario 1 Response -> ")
print(response.pretty_print())

# Step 3 - Use String Prompt to accept text input. Here we create a template and
# declare input variables {user_input} and {city}

from langchain_core.prompts import PromptTemplate

template = """You are a chatbot having a conversation with a human.
Human: {user_input} {city}
"""

# Step 4 - Create a Prompt using the template

prompt = PromptTemplate(input_variables=["user_input", "city"], template=template)

# Step 5 - Get a prompt value and print it

prompt_val = prompt.invoke({"user_input": "Tell us in an exciting tone about", "city": "Las Vegas"})
print("Prompt String is -->")
print(prompt_val.to_string())

# Step 6 - Declare a chain that begins with a prompt, then passes to llm
chain = prompt | llm

# Step 7 - Invoke the chain, get response, and print it
response = chain.invoke({"user_input": "Tell us in an exciting tone about", "city": "New York"})

print("Scenario 2 Response ->")
print(response.pretty_print())

# Step 8 - Use Chat Message Prompt to accept text input.
# Here we create a chat template using HumanMessage and SystemMessage

from langchain_core.prompts import ChatPromptTemplate

chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a chatbot that explains in steps."),
        ("human", "{input}"),
    ]
)

# Step 9 - Invoke the chat prompt with input and print the result

prompt_value = chat_prompt.invoke({"input": "What is microbiology?"})
print(prompt_value)

# Step 10 - create another chain, get a response and print it.

chain1 = chat_prompt | llm

response = chain1.invoke({"input": "What's the New York culture like?"})
print("Scenario 3 Response -> ")
print(response.pretty_print())

# Step 11 - Create memory buffer and conversation chain

from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

memory = ConversationBufferMemory()
conversation = ConversationChain(llm=llm, memory=memory)

# Step 12 - First user input and memory check

print("\nTurn 1 ----", conversation.invoke("Hello, my name is Hemant!"))
print("\nMemory Contents", memory.chat_memory)

# Step 13 - Follow-up input and memory check

print("\nTurn 2 ----", conversation.invoke("Can you tell what is my name?"))
print("\nMemory Contents", memory.chat_memory)
