from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id ="meta-llama/Llama-3.1-8B-Instruct",
    task ="text generation"
)
model = ChatHuggingFace(llm =llm)
def word_count(text):
    return len(text)

prompt = PromptTemplate(
    template= 'Write a joke about {topic}',
    input_variables=['topic']
)
parser =  StrOutputParser()

joke_gen_chain = RunnableSequence(prompt, model, parser)
parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'word_count': RunnableLambda(word_count)
})
final_chain = RunnableSequence(joke_gen_chain, parallel_chain)
print(final_chain.invoke({'topic': 'AI'}))