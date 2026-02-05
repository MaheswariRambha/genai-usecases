from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from typing import List, Dict, Any, Optional
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import json
import uuid
import io
import logging
from datetime import datetime, timedelta
from dotenv import load_dotenv
from controllers.models import AgentState, Team, TeamMember
from controllers.nodes import (
    task_generation_node,
    task_dependency_node,
    task_scheduler_node,
    task_allocation_node,
    risk_assessment_node,
    insight_generation_node,
    router,
)
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

app = FastAPI()

# CORS middleware to allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/assets", StaticFiles(directory="dist/assets"), name="assets")

# Define input model for project planning
class ProjectInput(BaseModel):
    project_description: str
    timeline: int  # in days
    team_members: List[TeamMember]
    max_iterations: int

# Initialize LangGraph workflow
workflow = StateGraph(AgentState)
workflow.add_node("task_generation", task_generation_node)
workflow.add_node("task_dependencies", task_dependency_node)
workflow.add_node("task_scheduler", task_scheduler_node)
workflow.add_node("task_allocator", task_allocation_node)
workflow.add_node("risk_assessor", risk_assessment_node)
workflow.add_node("insight_generator", insight_generation_node)

workflow.set_entry_point("task_generation")
workflow.add_edge("task_generation", "task_dependencies")
workflow.add_edge("task_dependencies", "task_scheduler")
workflow.add_edge("task_scheduler", "task_allocator")
workflow.add_edge("task_allocator", "risk_assessor")
workflow.add_conditional_edges(
    "risk_assessor",
    router,
    {
        "insight_generator": "insight_generator",
        "end": END,
    },
)
workflow.add_edge("insight_generator", "task_scheduler")

memory = MemorySaver()
graph_plan = workflow.compile(checkpointer=memory)

@app.post("/plan_project/")
async def plan_project(
    project_description_file: Optional[UploadFile] = File(None),  
    team_members_file: Optional[UploadFile] = File(None),
    timeline: Optional[int] = Form(None),
    max_iterations: Optional[int] = Form(None),
    project_input: Optional[str] = Form(None)  # Optional JSON input
) -> Dict[str, Any]:
    global final_project_state
    try:
        # Initialize variables
        project_description = ""
        team_members = []  # Initialize team_members here

        if project_description_file and team_members_file:
            try:
                # Read the project description from the uploaded file
                project_description_content = await project_description_file.read()
                project_description = project_description_content.decode("utf-8").strip()
                print(project_description)

                # Read the CSV file
                contents = await team_members_file.read()
                df = pd.read_csv(io.StringIO(contents.decode("utf-8")))

                # Normalize column names
                df.columns = df.columns.str.strip().str.lower()

                # Ensure required columns exist
                required_columns = {"name", "profile", "experience"}
                missing_columns = required_columns - set(df.columns)
                if missing_columns:
                    raise HTTPException(status_code=400, detail=f"CSV is missing columns: {', '.join(missing_columns)}")

                # Convert CSV data into TeamMember objects
                df.fillna("", inplace=True)
                team_members = [
                    TeamMember(name=row["name"], profile=row["profile"], experience=row["experience"])
                    for _, row in df.iterrows()
                ]

                project_data = {
                    "project_description": project_description,
                    "timeline": timeline,
                    "team_members": team_members,
                    "max_iterations": max_iterations  # Ensure this is passed
                }
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Error processing files: {str(e)}")

        elif project_input:
            try:
                project_data = json.loads(project_input)
                project_description = project_data.get("project_description", "")
                team_members = project_data.get("team_members", [])  # Populate team_members from JSON input
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid JSON format")
        else:
            raise HTTPException(status_code=400, detail="Provide either JSON input or upload files")

        # print(project_data)
        print(project_data['project_description'])

        # Prepare input for LangGraph
        team = Team(team_members=team_members)
        state_input = {
            "project_description": project_description,
            "team": team,
            "timeline": timeline,
            "insights": "",
            "iteration_number": 0,
            "max_iteration": max_iterations,
            "schedule_iteration": [],
            "task_allocations_iteration": [],
            "risks_iteration": [],
            "project_risk_score_iterations": [],
            "project_risk_score": 0,
        }
    
        # Invoke LangGraph workflow
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        for event in graph_plan.stream(state_input, config, stream_mode=["updates"]):
            node_name = next(iter(event[1]))
            logging.info(f"Workflow: Executing node={node_name}")
            # print(f"Workflow: Executing node={node_name}")

        final_project_state = graph_plan.get_state(config).values  
        return final_project_state  
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate_gantt_chart/")
async def generate_gantt_chart():
    global final_project_state  # Use the stored project state

    try:
        if final_project_state is None:
            return JSONResponse(content={"error": "Project data not found. Please run 'plan_project' first."}, status_code=400)

        iteration_number = 1  # Assuming first iteration

        if not final_project_state.get("schedule_iteration") or not final_project_state.get("task_allocations_iteration"):
            return JSONResponse(content={"gantt_data": [], "role_allocation_explanation": "No schedule or task allocations found."})

        schedule_obj = final_project_state["schedule_iteration"][iteration_number - 1]
        task_allocation_obj = final_project_state["task_allocations_iteration"][iteration_number - 1]

        task_schedules = schedule_obj.schedule
        task_allocations = task_allocation_obj.task_allocations

        gantt_data = []
        current_date = datetime.today()

        for task_schedule, task_allocation in zip(task_schedules, task_allocations):
            gantt_data.append({
                "task_name": task_schedule.task.task_name,
                "start": (current_date + timedelta(days=task_schedule.start_day)).isoformat(),
                "end": (current_date + timedelta(days=task_schedule.end_day)).isoformat(),
                "team_member": task_allocation.team_member.name,
                "experience": task_allocation.team_member.experience
            })

        return JSONResponse(content={"gantt_data": gantt_data, "role_allocation_explanation": "Task allocations completed."})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/{path:path}")
async def serve_ui(path: str):
    return FileResponse("dist/index.html")
    

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)




