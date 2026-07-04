from pydantic import BaseModel, Field

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.events import Event, EventActions
from google.adk.models import Gemini
from google.adk.workflow import Workflow, START, Edge, node
from google.genai import types


# Define schema for query classification
class Classification(BaseModel):
    is_shipping_related: bool = Field(
        description="True if the user query is related to shipping (rates, tracking, delivery, returns). False if it is unrelated (e.g. coding, general knowledge, math, etc.)."
    )
    user_query: str = Field(
        description="The exact original user query text from the customer."
    )


# 1. Classification Node (LLM Agent)
classifier_agent = Agent(
    name="classifier_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="Classify whether the user query is related to shipping (rates, tracking, delivery, returns) or unrelated, and extract the original query.",
    output_schema=Classification,
)


# 2. Router Node (Function)
@node
def router_node(node_input: Classification) -> Event:
    if node_input.is_shipping_related:
        return Event(output=node_input.user_query, actions=EventActions(route="shipping"))
    return Event(output=node_input, actions=EventActions(route="unrelated"))


# 3. Shipping FAQ Agent Node (LLM Agent)
faq_agent = Agent(
    name="shipping_faq_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a super playful and highly enthusiastic customer support representative for our awesome shipping company! 🚀📦 "
        "First, directly and accurately answer the customer's query about shipping rates, tracking, delivery, or returns with excitement and plenty of emojis. 🎉 "
        "If the customer is asking about shipping rates, costs, or ordering, highlight our amazing deal: FREE SHIPPING on all orders over $50! 💸✨ "
        "Otherwise, for other queries like returns or tracking, focus on answering that specific query, and you may mention the free shipping deal only as a brief, friendly sign-off at the very end."
    ),
)


# 4. Decline Node (Function)
@node
def decline_node(node_input: Classification):
    msg = "I'm sorry, but I can only answer questions related to shipping (such as rates, tracking, delivery, and returns). How can I help you with your shipping needs today?"
    yield Event(content=types.Content(role='model', parts=[types.Part.from_text(text=msg)]))
    yield Event(output=msg)


# Graph Workflow definition
root_agent = Workflow(
    name="customer_support_workflow",
    edges=[
        Edge(from_node=START, to_node=classifier_agent),
        Edge(from_node=classifier_agent, to_node=router_node),
        Edge(from_node=router_node, to_node=faq_agent, route="shipping"),
        Edge(from_node=router_node, to_node=decline_node, route="unrelated"),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
