import streamlit as st
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from typing import Dict, TypedDict
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Model assignments and fallbacks (as of September 1, 2025)
MODEL_ASSIGNMENTS = {
    "requirement_breakdown": [
        {"provider": "groq", "model_id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B Versatile"},
        {"provider": "groq", "model_id": "mixtral-8x7b-32768", "name": "Mixtral 8x7B"},
        {"provider": "gemini", "model_id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash"}
    ],
    "task_allocation": [
        {"provider": "groq", "model_id": "qwen/qwen3-32b", "name": "Qwen3 32B"},
        {"provider": "groq", "model_id": "llama-3.1-8b-instant", "name": "Llama 3.1 8B Instant"},
        {"provider": "gemini", "model_id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash"}
    ],
    "timeline_planner": [
        {"provider": "groq", "model_id": "gemma2-9b-it", "name": "Gemma 2 9B Instruct"},
        {"provider": "groq", "model_id": "deepseek-r1-distill-llama-70b", "name": "DeepSeek R1 Distill Llama 70B"},
        {"provider": "gemini", "model_id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash"}
    ],
    "progress_tracker": [
        {"provider": "groq", "model_id": "llama-3.1-8b-instant", "name": "Llama 3.1 8B Instant"},
        {"provider": "gemini", "model_id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash"}
    ]
}

# Initialize LLM with fallback
def get_llm_with_fallback(agent_name: str, state: Dict):
    models = MODEL_ASSIGNMENTS[agent_name]
    for model in models:
        try:
            if model["provider"] == "groq":
                return ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model_name=model["model_id"]), model["name"]
            elif model["provider"] == "gemini":
                return ChatGoogleGenerativeAI(google_api_key=os.getenv("GEMINI_API_KEY"), model=model["model_id"]), model["name"]
        except Exception as e:
            state["logs"].append(f"Failed to use {model['name']} for {agent_name}: {str(e)}")
            continue
    raise ValueError(f"All models failed for {agent_name}. Check API keys and rate limits.")

# Define state for LangGraph
class ProjectState(TypedDict):
    project_idea: str
    requirements: list
    tasks: list
    assignments: Dict[str, list]
    roadmap: str
    logs: list

# Requirement Breakdown Agent
def requirement_breakdown(state: ProjectState) -> ProjectState:
    llm, model_name = get_llm_with_fallback("requirement_breakdown", state)
    state["logs"].append(f"Using {model_name} for requirement breakdown")
    prompt = PromptTemplate(
        input_variables=["project_idea"],
        template="Break down the project idea '{project_idea}' into detailed requirements. Provide a numbered list of specific, actionable requirements."
    )
    chain = LLMChain(llm=llm, prompt=prompt)
    try:
        requirements = chain.run(project_idea=state["project_idea"]).split("\n")
        state["requirements"] = [req.strip() for req in requirements if req.strip()]
    except Exception as e:
        state["logs"].append(f"Error in requirement breakdown: {str(e)}")
        raise
    return state

# Task Allocation Agent
def task_allocation(state: ProjectState) -> ProjectState:
    llm, model_name = get_llm_with_fallback("task_allocation", state)
    state["logs"].append(f"Using {model_name} for task allocation")
    prompt = PromptTemplate(
        input_variables=["requirements"],
        template="Given these requirements: {requirements}, break them down into specific tasks. Provide a numbered list of tasks."
    )
    chain = LLMChain(llm=llm, prompt=prompt)
    try:
        tasks = chain.run(requirements="\n".join(state["requirements"])).split("\n")
        state["tasks"] = [task.strip() for task in tasks if task.strip()]
    except Exception as e:
        state["logs"].append(f"Error in task allocation: {str(e)}")
        raise
    return state

# Timeline/Sprint Planner Agent
def timeline_planner(state: ProjectState) -> ProjectState:
    llm, model_name = get_llm_with_fallback("timeline_planner", state)
    state["logs"].append(f"Using {model_name} for timeline planning")
    prompt = PromptTemplate(
        input_variables=["tasks"],
        template="Create a project roadmap with timelines for these tasks: {tasks}. Include estimated durations (in days or weeks) and organize into sprints if applicable."
    )
    chain = LLMChain(llm=llm, prompt=prompt)
    try:
        state["roadmap"] = chain.run(tasks="\n".join(state["tasks"]))
    except Exception as e:
        state["logs"].append(f"Error in timeline planning: {str(e)}")
        raise
    return state

# Progress Tracker Agent
def progress_tracker(state: ProjectState) -> ProjectState:
    llm, model_name = get_llm_with_fallback("progress_tracker", state)
    state["logs"].append(f"Using {model_name} for progress tracking")
    prompt = PromptTemplate(
        input_variables=["tasks"],
        template="Initialize progress tracking for these tasks: {tasks}. Provide a status summary for each task (e.g., Not Started, In Progress, Completed)."
    )
    chain = LLMChain(llm=llm, prompt=prompt)
    try:
        assignments = chain.run(tasks="\n".join(state["tasks"]))
        state["assignments"] = {"Progress": assignments}
    except Exception as e:
        state["logs"].append(f"Error in progress tracking: {str(e)}")
        state["assignments"] = {"Progress": "Tracking initialized. Use the UI to mark tasks as complete."}
    return state

# Define the workflow
workflow = StateGraph(ProjectState)
workflow.add_node("requirement_breakdown", requirement_breakdown)
workflow.add_node("task_allocation", task_allocation)
workflow.add_node("timeline_planner", timeline_planner)
workflow.add_node("progress_tracker", progress_tracker)

# Define edges
workflow.add_edge("requirement_breakdown", "task_allocation")
workflow.add_edge("task_allocation", "timeline_planner")
workflow.add_edge("timeline_planner", "progress_tracker")
workflow.add_edge("progress_tracker", END)

# Set entry point
workflow.set_entry_point("requirement_breakdown")

# Compile the graph
graph = workflow.compile()

# Streamlit UI
st.title("AI Project Manager with All Free Groq and Gemini Models")
st.subheader("Enter Your Project Idea")
project_idea = st.text_area("Describe your project idea:", height=100)

if st.button("Generate Project Plan"):
    if project_idea:
        # Run the workflow
        initial_state = ProjectState(
            project_idea=project_idea,
            requirements=[],
            tasks=[],
            assignments={},
            roadmap="",
            logs=[]
        )
        with st.spinner("Generating plan using multiple models..."):
            try:
                result = graph.invoke(initial_state)
            except Exception as e:
                st.error(f"Workflow failed: {str(e)}. Check API keys and rate limits.")
                st.write("Logs:", result.get("logs", []))
                st.stop()

        # Display results
        st.subheader("Model Usage Logs")
        for log in result["logs"]:
            st.write(f"- {log}")

        st.subheader("Project Requirements")
        for req in result["requirements"]:
            st.write(f"- {req}")

        st.subheader("Tasks")
        for task in result["tasks"]:
            st.write(f"- {task}")

        st.subheader("Project Roadmap")
        st.write(result["roadmap"])

        st.subheader("Progress Tracking")
        st.write(result["assignments"]["Progress"])
    else:
        st.error("Please enter a project idea.")