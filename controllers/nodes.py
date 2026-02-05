from typing import List
import uuid
from pydantic import BaseModel, Field
from langchain_google_vertexai import ChatVertexAI
from dotenv import load_dotenv
import logging
import os
load_dotenv()
from controllers.models import TaskList, DependencyList, Schedule, TaskAllocationList, RiskList, AgentState, TaskAllocation

import vertexai

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = r"serverKey.json"

llm = ChatVertexAI(model_name="gemini-2.0-flash-exp")


def task_generation_node(state: AgentState):
    try:
        description = state["project_description"]

        prompt = f"""
            You are an expert project manager tasked with analyzing the following project description: {description}
            Your objectives are to:
            1. **Extract Actionable Tasks:**
                - Identify and list all actionable and realistic tasks necessary to complete the project.
                - Provide an estimated number of days required to complete each task.
            2. **Refine Long-Term Tasks:**
                - For any task estimated to take longer than 5 days, break it down into smaller, independent sub-tasks.
            **Requirements:** - Ensure each task is clearly defined and achievable.
                - Maintain logical sequencing of tasks to facilitate smooth project execution."""

        structure_llm = llm.with_structured_output(TaskList)
        tasks: TaskList = structure_llm.invoke(prompt)

        # Ensure each task has a valid UUID
        for task in tasks.tasks:
            if not task.id:
                task.id = str(uuid.uuid4())

        return {"tasks": tasks}
    except Exception as e:
        logging.exception(f"Error in task_generation_node: {e}")
        return {"tasks": None}

def task_dependency_node(state: AgentState):
    tasks = state["tasks"]
    prompt = f"""
        You are a skilled project scheduler responsible for mapping out task dependencies.
        Given the following list of tasks: {tasks}
        Your objectives are to:
            1. **Identify Dependencies:**
                - For each task, determine which other tasks must be completed before it can begin (blocking tasks).
            2. **Map Dependent Tasks:**
                - For every task, list all tasks that depend on its completion.
        """
    structure_llm = llm.with_structured_output(DependencyList)
    logging.info(f"Generated tasks: {tasks}")
    dependencies: DependencyList = structure_llm.invoke(prompt)
    return {"dependencies": dependencies}

def task_scheduler_node(state: AgentState):
    try:
        dependencies = state["dependencies"]
        tasks = state["tasks"]
        insights = state["insights"]
        logging.info(f"insights: {insights}")

        prompt = f"""
            You are an experienced project scheduler tasked with creating an optimized project timeline.
            **Given:**
                - **Tasks:** {tasks}
                - **Dependencies:** {dependencies}
                - **Previous Insights:** {insights}
                - **Previous Schedule Iterations (if any):** {state["schedule_iteration"]}
            **Your objectives are to: **
                1. **Develop a Task Schedule:**
                    - Assign start and end days to each task, ensuring that all dependencies are respected.
                    - Optimize the schedule to minimize the overall project duration.
                    - If possible parallelize the tasks to reduce the overall project duration.
                    - Try not to increase the project duration compared to previous iterations.
                    - Add team member name for the assigned task.
                2. **Incorporate Insights:**
                    - Utilize insights from previous iterations to enhance scheduling efficiency and address any identified issues.

            """

        schedule_llm = llm.with_structured_output(Schedule)
        schedule: Schedule = schedule_llm.invoke(prompt)

        # Log the generated schedule
        logging.info(f"Generated schedule: {schedule}")

        state["schedule"] = schedule
        state["schedule_iteration"].append(schedule)
        return state
    except Exception as e:
        logging.exception(f"Error in task_scheduler_node: {e}")
        return state

def task_allocation_node(state: AgentState):
    try:
        tasks = state["tasks"]
        schedule = state["schedule"]
        team = state["team"]
        insights = state["insights"]

        # Log input data for debugging
        logging.info(f"Tasks: {tasks}")
        logging.info(f"Schedule: {schedule}")
        logging.info(f"Team Members: {team}")
        logging.info(f"insights: {insights}")
        logging.info(f"Previous Task Allocations: {state.get('task_allocations_iteration', [])}")

        prompt = f"""
        You are a proficient project manager responsible for allocating tasks to team members efficiently.

        **Given:**
        - **Tasks:** {tasks}
        - **Schedule:** {schedule}
        - **Team Members:** {team}
        - **Previous Insights:** {insights}
        - **Previous Task Allocations (if any):** {state.get("task_allocations_iteration", [])}

        **Your objectives are to:**
        1. **Allocate Tasks:**
            - Assign each task to a team member based on their expertise and availability.
            - Ensure that no team member is assigned overlapping tasks during the same time period.
            - If a task has no suitable team member, assign it to the closest match based on skills and experience.
            - Provide a justification for each assignment.

        2. **Optimize Assignments:**
            - Balance workload evenly among team members.
            - Prioritize assigning tasks to team members with matching skills and experience.
            - If some tasks cannot be assigned, explain why.

        **Constraints:**
        - Each team member can handle only **one task at a time**.
        - Assignments **must** respect the skills and experience of each team member.
        - Tasks **without assignment** should be flagged and explained separately.
        - Output must include **all tasks**, even if unassigned.
        """

        structure_llm = llm.with_structured_output(TaskAllocationList)
        task_allocations: TaskAllocationList = structure_llm.invoke(prompt)

        # Handle empty response case
        if not task_allocations or not task_allocations.task_allocations:
            logging.warning("No task allocations returned. Assigning manually.")

            # Assign tasks to available team members as a fallback
            task_allocations = TaskAllocationList(task_allocations=[
                TaskAllocation(task=task, team_member=team.team_members[i % len(team.team_members)])
                for i, task in enumerate(tasks.tasks)
            ])

        # Log the generated task allocations
        logging.info(f"Generated task allocations: {task_allocations}")

        # Store results in state
        state["task_allocations"] = task_allocations
        state["task_allocations_iteration"].append(task_allocations)

        # Log any unassigned tasks
        unassigned_tasks = [task for task in tasks.tasks if task not in [alloc.task for alloc in task_allocations.task_allocations]]
        if unassigned_tasks:
            logging.warning(f"Some tasks were not assigned: {unassigned_tasks}")

        return state
    except Exception as e:
        logging.exception(f"Error in task_allocation_node: {e}")
        return state

def risk_assessment_node(state: AgentState):
    """LangGraph node that analyses risk associated with schedule and allocation of task."""
    try:
        schedule = state["schedule"]
        task_allocations = state["task_allocations"]

        prompt = f"""
            You are a seasoned project risk analyst tasked with evaluating the risks associated with the current project plan.
            **Given:**
                - **Task Allocations:** {task_allocations}
                - **Schedule:** {schedule}
                - **Previous Risk Assessments (if any):** {state['risks_iteration']}
            **Your objectives are to:**
                1. **Assess Risks:**
                    - Analyze each allocated task and its scheduled timeline to identify potential risks.
                    - Consider factors such as task complexity, resource availability, and dependency constraints.
                2. **Assign Risk Scores:**
                    - Assign a risk score to each task on a scale from 0 (no risk) to 10 (high risk).
                    - If a task assignment remains unchanged from a previous iteration (same team member and task), retain the existing risk score to ensure consistency.
                    - If the team member has more time between tasks, assign a lower risk score for the tasks.
                    - If the task is assigned to a more senior person, assign a lower risk score for the tasks.
                3. **Calculate Overall Project Risk:**
                    - Sum the individual task risk scores to determine the overall project risk score.
        """
        structure_llm = llm.with_structured_output(RiskList)
        risks: RiskList = structure_llm.invoke(prompt)

        # Calculate project risk score
        project_task_risk_scores = [int(risk.score) for risk in risks.risks]
        project_risk_score = sum(project_task_risk_scores)

        # Update state
        state["risks"] = risks
        state["project_risk_score"] = project_risk_score
        state["iteration_number"] += 1
        state["project_risk_score_iterations"].append(project_risk_score)
        state["risks_iteration"].append(risks)

        logging.info(f"Risk Assessment: project_risk_score={project_risk_score}")
        logging.info(f"Risk Assessment: project_risk_score_iterations={state['project_risk_score_iterations']}")
        logging.info(f"Risk Assessment: iteration_number={state['iteration_number']}")

        return state
    except Exception as e:
        logging.exception(f"Error in risk_assessment_node: {e}")
        return state

def insight_generation_node(state: AgentState):
    try:
        print("Entering insight_generation_node")  # Debugging statement
        schedule = state["schedule"]
        task_allocations = state["task_allocations"]
        risks = state["risks"]

        logging.info(f"Schedule: {schedule}")
        logging.info(f"Task Allocations: {task_allocations}")
        logging.info(f"Risks: {risks}")

        prompt = f"""
            You are an expert project manager responsible for generating actionable insights to enhance the project plan.
            **Given:**
                - **Task Allocations:** {task_allocations}
                - **Schedule:** {schedule}
                - **Risk Analysis:** {risks}
            **Your objectives are to:**
                1. **Generate Critical Insights:**
                    - Analyze the current task allocations, schedule, and risk assessments to identify areas for improvement.
                    - Highlight any potential bottlenecks, resource conflicts, or high-risk tasks that may jeopardize project success.
                2. **Recommend Enhancements:**
                    - Suggest adjustments to task assignments or scheduling to mitigate identified risks.
                    - Propose strategies to optimize resource utilization and streamline workflow.
            **Requirements:**
                - Ensure that all recommendations aim to reduce the overall project risk score.
                - Provide clear and actionable suggestions that can be implemented in subsequent iterations.
        """

        insights = llm.invoke(prompt).content

        # Log the generated insights
        logging.info(f"Generated insights: {insights}")

        # Store insights in the state
        state["insights"] = insights
        return state

    except Exception as e:
        logging.exception(f"Error in insight_generation_node: {e}")
        return state

def router(state: AgentState):
    """LangGraph node that routes the agent to the appropriate node based on the project state."""
    max_iteration = state["max_iteration"]
    iteration_number = state["iteration_number"]

    logging.info(f"Router: iteration_number={iteration_number}, max_iteration={max_iteration}")
    logging.info(f"Router: project_risk_score_iterations={state['project_risk_score_iterations']}")

    if iteration_number < max_iteration:
        if len(state["project_risk_score_iterations"]) > 1:
            if state["project_risk_score_iterations"][-1] < state["project_risk_score_iterations"][0]:
                logging.info("Router: Returning 'end'")
                return "end"
            else:
                logging.info("Router: Returning 'insight_generator'")
                return "insight_generator"
        else:
            logging.info("Router: Returning 'insight_generator' (first iteration)")
            return "insight_generator"
    else:
        logging.info("Router: Returning 'end' (max iterations reached)")

        return "end"
    