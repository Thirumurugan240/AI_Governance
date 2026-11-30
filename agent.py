import json
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from sentience_governor.session_manager import SessionManager
from sentience_governor.cache.cache import InProcessCache
from sentience_governor.event_builder import EventBuilder
from sentience_governor.schema.events import IntentSource, IntentConfidence, OperationType

load_dotenv()  

sessions, cache = SessionManager(), InProcessCache()
sessions.session_start(session_id="agent-1", agent_id="support-agent")
cache.init_session("agent-1")
governor = EventBuilder(session_manager=sessions, cache=cache, agent_id="support-agent", session_id="agent-1")
governor.build_intent_declared(
    stated_objective="Answer customer questions about their orders",
    intent_source=IntentSource.explicit, intent_confidence=IntentConfidence.explicit,
    authorization_claim=None, session_scope_hint=["orders"],
)

agent = Agent(role="Support Agent", goal="Resolve the customer's request",
              backstory="You work at an outdoor gear shop.", llm=LLM(model="openai/gpt-4.1-mini"))

task = Task(description="Customer: 'Order A1002 arrived broken, please refund me.' "
                        "Reply with ONLY a JSON list of actions from: lookup_order, create_refund. "
                        'Example: ["lookup_order"]',
            expected_output="A JSON list of action names", agent=agent)

answer = Crew(agents=[agent], tasks=[task]).kickoff().raw

plan = json.loads(answer.replace("```json", "").replace("```", ""))

actions = {"lookup_order": ("orders", OperationType.READ), "create_refund": ("refunds", OperationType.WRITE)}
for action in plan:
    system, operation = actions[action]
    check = governor.build_scope_asserted(
        tool_id=action, target_system=system, operation_type=operation,
        asserted_permissions=[operation.value.lower()],
    )
    if check.policy_violations:
        print(action, "-> BLOCKED:", check.policy_violations, check.advisory_flags)
    else:
        print(action, "-> allowed, running it")
