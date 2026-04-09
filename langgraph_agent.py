import os
import json
from typing import Annotated, List, TypedDict, Literal
from langgraph.graph import END, StateGraph
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_chroma import Chroma
from termcolor import colored
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config import get_embeddings, get_llm, DATA_FOLDER, DB_FOLDER, FILES


# Generic Retry Logic (Provider agnostic)
retry_logic = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception)
)


def initialize_vector_dbs():
    embeddings = get_embeddings()
    retrievers = {}
    
    for key in FILES.keys():
        persist_dir = os.path.join(DB_FOLDER, key)

        if os.path.exists(persist_dir):
            vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
            retrievers[key] = vectorstore.as_retriever(search_kwargs={"k": 15})
        else:
            print(colored(f"❌ Error: Database for '{key}' not found!", "red"))
            print(colored(f"⚠️ Please run 'python build_rag.py' first.", "yellow"))
            continue
    
    return retrievers

RETRIEVERS = initialize_vector_dbs()


class AgentState(TypedDict):
    question: str
    documents: str
    generation: str
    search_count: int
    needs_rewrite: str


@retry_logic
def retrieve_node(state: AgentState):
    print(colored("--- 🔍 RETRIEVING ---", "blue"))
    question = state["question"]
    llm = get_llm()
    
    options = ["apple", "tesla", "both", "none"]
    router_prompt = f"""You are a routing classifier for a multi-document financial QA system.

Classify the user question into exactly one category:
- apple: asks only about Apple
- tesla: asks only about Tesla
- both: compares Apple and Tesla, or asks about both
- none: does not ask about Apple/Tesla financial report content

Rules:
- Output ONLY strict JSON with one key: {{"datasource": "apple|tesla|both|none"}}
- No markdown, no extra keys, no explanation.

User Question: {question}
"""
    
    try:
        response = llm.invoke(router_prompt)
        content = response.content.strip()
        # Handle cases where LLM might wrap JSON in backticks
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
            
        res_json = json.loads(content)
        target = str(res_json.get("datasource", "none")).lower().strip()
        if target not in options:
            target = "none"
    except Exception as e:
        print(colored(f"⚠️ Error parsing router output: {e}. Defaulting to 'none'.", "yellow"))
        target = "none"
    
    print(colored(f"🎯 Routing to: {target}", "cyan"))
    docs_content = ""
    targets_to_search = []
    if target == "both":
        targets_to_search = list(FILES.keys())
    elif target in FILES:
        targets_to_search = [target]
    
    for t in targets_to_search:
        if t in RETRIEVERS:
            docs = RETRIEVERS[t].invoke(question)
            source_name = "Apple 10-K" if t == "apple" else "Tesla 10-K"
            docs_content += f"\n\n[Source: {source_name}]\n" + "\n".join([d.page_content for d in docs])

    return {"documents": docs_content, "search_count": state["search_count"] + 1}

@retry_logic
def grade_documents_node(state: AgentState): 
    print(colored("--- ⚖️ GRADING ---", "yellow"))
    question = state["question"]
    documents = state["documents"]
    llm = get_llm()

    system_prompt = """You are a strict binary relevance judge for retrieval quality.
Decide whether the retrieved context contains information that can answer the user's question.

Output policy:
- Return exactly one lowercase word: yes or no
- Do not output punctuation, markdown, or any extra text
- If context is empty, irrelevant, or too vague to answer, return no"""
    
    msg = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Retrieved document context: \n\n {documents} \n\n User question: {question}")
    ]
    
    response = llm.invoke(msg)
    content = response.content.strip().lower()
    grade = "yes" if content == "yes" else "no"
    print(f"   Relevance Grade: {grade}")
    return {"needs_rewrite": grade}

@retry_logic
def generate_node(state: AgentState):
    print(colored("--- ✍️ GENERATING ---", "green"))
    question = state["question"]
    documents = state["documents"]
    llm = get_llm() 
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a financial analyst for SEC-style financial documents.\n"
                   "Answer using ONLY the provided context.\n"
                   "Final answer language must be English only, even if the question is Chinese.\n"
                   "CRITICAL INSTRUCTION FOR READING TABLES:\n"
                   "- The tables are likely flattened into text.\n"
                   "- In SEC filings, the first numeric column is typically 2024, the second is 2023, and the third is 2022.\n"
                   "- Be extremely precise with years. Never mix 2024, 2023, and 2022 columns.\n"
                   "- Ensure to check whether the metric is in millions or billions based on the table header.\n"
                   "If the exact requested figure is missing, say exactly: I don't know.\n"
                   "Always include at least one citation in this exact style: [Source: Apple 10-K] or [Source: Tesla 10-K].\n"
                   "Do not fabricate any source or number.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])
    
    chain = prompt | llm
    response = chain.invoke({"context": documents, "question": question})
    return {"generation": response.content}

@retry_logic
def rewrite_node(state: AgentState): 
    print(colored("--- 🔄 REWRITING QUERY ---", "red"))
    question = state["question"]
    llm = get_llm()
    
    msg = [
        SystemMessage(content="You rewrite financial questions for better retrieval over Apple/Tesla annual-report text chunks."),
        HumanMessage(content=f"Original question: {question}\n"
                             "Rewrite it into one concise, searchable question with explicit company and fiscal year when possible.\n"
                             "Prefer precise financial terms such as: total net sales, cost of sales, services, research and development expenses, gross margin, capital expenditures, operating income.\n"
                             "If the user asks vaguely (e.g., 'new tech spending'), map it to the closest standard term (e.g., research and development expenses).\n"
                             "Output ONLY the rewritten question text in English.")
    ]
    response = llm.invoke(msg)
    new_query = response.content.strip()
    print(f"   New Question: {new_query}")
    return {"question": new_query}

def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("rewrite", rewrite_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    def decide_to_generate(state):
        if state["needs_rewrite"] == "yes":
            return "generate"
        else:
            if state["search_count"] > 2: 
                print("   (Max retries reached, generating anyway...)")
                return "generate"
            return "rewrite"

    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "generate": "generate",
            "rewrite": "rewrite"
        },
    )

    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("generate", END)

    return workflow.compile()

def run_graph_agent(question: str):
    app = build_graph()
    inputs = {"question": question, "search_count": 0, "needs_rewrite": "no", "documents": "", "generation": ""}
    # Using stream to see progress if needed, but invoke is fine for simple return
    result = app.invoke(inputs)
    return result["generation"]

# --- Legacy ReAct Agent ---
def run_legacy_agent(question: str):
    print(colored("--- 🤖 RUNNING LEGACY AGENT (ReAct) ---", "magenta"))
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain.tools.retriever import create_retriever_tool
    from langchain.tools.render import render_text_description

    tools = []
    for key, retriever in RETRIEVERS.items():
        tools.append(create_retriever_tool(
            retriever, 
            f"search_{key}_financials", 
            f"Searches {key.capitalize()}'s financial data."
        ))

    if not tools:
        return "System Error: No tools available."

    llm = get_llm()

    template = """You are a financial analyst agent using the ReAct loop. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Quality constraints:
1) The Final Answer must be in English only.
2) Be precise about year columns and explicitly distinguish 2024 vs 2023 vs 2022.
3) If the exact requested 2024 figure is not found in tool observations, output exactly: I don't know.
4) Do not guess numbers.
5) If relevant, include source-style hints from observations.

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

    prompt = PromptTemplate.from_template(template)
    prompt = prompt.partial(
        tools=render_text_description(tools),
        tool_names=", ".join([t.name for t in tools])
    )

    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True, 
        handle_parsing_errors=True,
        max_iterations=5
    )

    try:
        result = agent_executor.invoke({"input": question})
        return result["output"]
    except Exception as e:
        return f"Legacy Agent Error: {e}"