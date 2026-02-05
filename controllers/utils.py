import pandas as pd
from controllers.models import Team, TeamMember

def get_project_description(file_path:str):
    """Read the project description from the file"""
    try:
        with open(file_path, 'r') as file:
            content = file.read()
        return content
    except FileNotFoundError:
        return "Project description file not found."

def get_team(file_path:str):
    """Read the team members from the CSV file"""
    try:
        team_df = pd.read_csv(file_path)
        team_members = [
                TeamMember(name=row['Name'], profile=row['Profile Description'])
                for _, row in team_df.iterrows()
            ]
        team = Team(team_members=team_members)
        return team
    except FileNotFoundError:
        return Team(team_members=[]) # Return an empty team instead of None