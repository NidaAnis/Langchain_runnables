from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id ="meta-llama/Llama-3.1-8B-Instruct",
    task ="text generation"
)
model = ChatHuggingFace(llm =llm)
passthrough = RunnablePassthrough()

prompt1 = PromptTemplate(
    template= 'Generate a tweet about {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template= 'Generate a LinkedIn post about {topic}',
    input_variables=['topic']
)
parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt1, model, parser)
parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'Explanation' : RunnableSequence(prompt2, model, parser)
})

final_chain =  RunnableSequence(joke_gen_chain, parallel_chain)
print(final_chain.invoke({'topic': 'technology'}))