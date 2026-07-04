from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini

agent = Agent(
    name="agent",
    model=Gemini(model="gemini-flash-latest"),
    instruction="You are a helpful assistant.",
)

app = App(
    root_agent=agent,
    name="app",
)
