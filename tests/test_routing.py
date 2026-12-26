"""Unit tests for the pure routing / helper logic in the agent modules.

These tests avoid the LLM and vectorstore entirely (stubbed in conftest.py) and
focus on the deterministic functions: supervisor / router / after_tools, the
SSRF helper, and the artifact-tracking guard.
"""
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

import agent
import multi_agent
import assistants
import simple_multi_ai
import multi_assistants


def _ai_with_tool(name="search_knowledge", args=None):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args or {"query": "x"}, "id": "1", "type": "tool_call"}],
    )


# --------------------------------------------------------------------------- #
# multi_agent.py                                                              #
# --------------------------------------------------------------------------- #
class TestMultiAgentSupervisor:
    def test_routes_research_to_researcher_from_start(self):
        state = {"messages": [HumanMessage(content="Research LangGraph features")],
                 "agent_history": [], "needs_review": False, "iteration": 0}
        assert multi_agent.supervisor(state) == "researcher"

    def test_routes_calculate_to_researcher_from_start(self):
        state = {"messages": [HumanMessage(content="Calculate 150 * 3")],
                 "agent_history": [], "needs_review": False, "iteration": 0}
        assert multi_agent.supervisor(state) == "researcher"

    def test_default_route_is_writer(self):
        state = {"messages": [HumanMessage(content="Write a poem about the sea")],
                 "agent_history": [], "needs_review": False, "iteration": 0}
        assert multi_agent.supervisor(state) == "writer"

    def test_tool_calls_route_to_tools(self):
        state = {"messages": [_ai_with_tool()], "agent_history": ["researcher"],
                 "needs_review": True, "iteration": 1}
        assert multi_agent.supervisor(state) == "tools"

    def test_needs_review_routes_to_reviewer(self):
        state = {"messages": [AIMessage(content="draft")], "agent_history": ["writer"],
                 "needs_review": True, "iteration": 2}
        assert multi_agent.supervisor(state) == "reviewer"

    def test_iteration_cap_ends(self):
        state = {"messages": [AIMessage(content="x")], "agent_history": ["writer"],
                 "needs_review": True, "iteration": 9}
        assert multi_agent.supervisor(state) == "end"

    def test_bug1_supervisor_never_returns_outside_edge_map(self):
        """Regression for bug #1: with a non-empty history (i.e. any non-START
        caller), supervisor must never return 'writer'/'researcher', which are
        absent from the researcher/writer edge maps."""
        allowed_non_start = {"tools", "reviewer", "end"}
        for history in (["researcher"], ["writer"], ["researcher", "tools", "researcher"]):
            for needs_review in (True, False):
                for last in (AIMessage(content="done"), _ai_with_tool()):
                    state = {"messages": [last], "agent_history": history,
                             "needs_review": needs_review, "iteration": 3}
                    result = multi_agent.supervisor(state)
                    assert result in allowed_non_start, (history, needs_review, result)

    def test_message_text_handles_list_content(self):
        msg = AIMessage(content=[{"type": "text", "text": "Research This"}])
        assert "research" in multi_agent._message_text(msg)

    def test_message_text_handles_none(self):
        class NoContent:
            pass
        assert multi_agent._message_text(NoContent()) == ""

    def test_after_tools_returns_last_non_tools_agent(self):
        state = {"agent_history": ["researcher", "tools"]}
        assert multi_agent.after_tools(state) == "researcher"


# --------------------------------------------------------------------------- #
# assistants.py                                                               #
# --------------------------------------------------------------------------- #
class TestAssistantsRouter:
    def test_start_routing_keywords(self):
        cases = {
            "Analyze this dataset": "analyst",
            "Please test the module": "tester",
            "Do a code review": "reviewer",
            "Build a feature": "coder",
        }
        for text, expected in cases.items():
            state = {"messages": [HumanMessage(content=text)], "next_agent": "", "iteration": 0}
            assert assistants.router(state) == expected, text

    def test_tool_calls_route_to_tools(self):
        state = {"messages": [_ai_with_tool("execute_code", {"code": "1+1"})],
                 "next_agent": "coder", "iteration": 1}
        assert assistants.router(state) == "tools"

    def test_next_agent_done_ends(self):
        state = {"messages": [AIMessage(content="ok")], "next_agent": "done", "iteration": 3}
        assert assistants.router(state) == "end"

    def test_iteration_cap_ends(self):
        state = {"messages": [AIMessage(content="ok")], "next_agent": "coder", "iteration": 11}
        assert assistants.router(state) == "end"

    def test_after_tools_caller_map(self):
        assert assistants.after_tools({"next_agent": "tester"}) == "coder"
        assert assistants.after_tools({"next_agent": "coder"}) == "analyst"
        assert assistants.after_tools({"next_agent": ""}) == "coder"


class TestAssistantsToolsNode:
    def test_artifact_tracking_does_not_mutate_input_dict(self, monkeypatch):
        # Stub ToolNode so we don't need a real graph runtime.
        class FakeToolNode:
            def __init__(self, tools):
                pass
            def invoke(self, state):
                return {"messages": [ToolMessage(content="Saved foo", tool_call_id="1")]}
        monkeypatch.setattr(assistants, "ToolNode", FakeToolNode)

        original_artifacts = {}
        ai = _ai_with_tool("save_artifact", {"name": "foo", "content": "bar"})
        state = {"messages": [ai], "artifacts": original_artifacts, "iteration": 0}
        out = assistants.tools_node(state)
        # New artifact recorded...
        assert out["artifacts"] == {"foo": "bar"}
        # ...without mutating the dict that was in the input state (bug #4).
        assert original_artifacts == {}
        assert out["artifacts"] is not original_artifacts

    def test_malformed_tool_call_is_ignored(self, monkeypatch):
        class FakeToolNode:
            def __init__(self, tools):
                pass
            def invoke(self, state):
                return {"messages": [ToolMessage(content="x", tool_call_id="1")]}
        monkeypatch.setattr(assistants, "ToolNode", FakeToolNode)

        # save_artifact call missing the 'content' arg must not raise.
        ai = AIMessage(content="", tool_calls=[
            {"name": "save_artifact", "args": {"name": "foo"}, "id": "1", "type": "tool_call"}
        ])
        state = {"messages": [ai], "artifacts": {}, "iteration": 0}
        out = assistants.tools_node(state)
        assert out["artifacts"] == {}


# --------------------------------------------------------------------------- #
# simple_multi_ai.py                                                          #
# --------------------------------------------------------------------------- #
class TestSimpleMultiAiRouter:
    def test_sequential_progression(self):
        assert simple_multi_ai.router({"messages": [HumanMessage(content="Design something")],
                                       "agent_chain": [], "iteration": 0}) == "creative"
        assert simple_multi_ai.router({"messages": [AIMessage(content="idea")],
                                       "agent_chain": ["creative"], "iteration": 1}) == "analytical"
        assert simple_multi_ai.router({"messages": [AIMessage(content="analysis")],
                                       "agent_chain": ["creative", "analytical"], "iteration": 2}) == "practical"
        assert simple_multi_ai.router({"messages": [AIMessage(content="plan")],
                                       "agent_chain": ["creative", "analytical", "practical"], "iteration": 3}) == "end"

    def test_tool_calls_route_to_tools(self):
        state = {"messages": [_ai_with_tool("search_methods", {"query": "x"})],
                 "agent_chain": ["creative"], "iteration": 1}
        assert simple_multi_ai.router(state) == "tools"

    def test_iteration_cap(self):
        state = {"messages": [AIMessage(content="x")], "agent_chain": ["creative"], "iteration": 13}
        assert simple_multi_ai.router(state) == "end"


# --------------------------------------------------------------------------- #
# multi_assistants.py                                                         #
# --------------------------------------------------------------------------- #
class TestMultiAssistantsSupervisor:
    def test_routing_by_keyword(self):
        cases = {
            "Design a secure REST api": "backend_dev",
            "Build a react frontend interface": "frontend_dev",
            "deploy with kubernetes": "devops",
            "Deploy to production": "devops",
            "Build CI/CD pipelines": "devops",
            "Review the latest security alert": "security_expert",
            "Update the UI": "frontend_dev",
            "run security vulnerability scan": "security_expert",
            "write qa test cases": "qa_engineer",
            "train a neural network model": "ml_researcher",
            "do data analysis on the dataset": "data_scientist",
            "define product requirements": "product_manager",
            "make an architecture decision": "tech_lead",
        }
        for text, expected in cases.items():
            state = {"messages": [HumanMessage(content=text)], "completed_by": [], "iteration": 0}
            assert multi_assistants.supervisor(state) == expected, text

    def test_tool_calls_route_to_tools(self):
        state = {"messages": [_ai_with_tool("search_knowledge", {"query": "x"})],
                 "completed_by": ["backend_dev"], "iteration": 1}
        assert multi_assistants.supervisor(state) == "tools"

    def test_finished_agent_ends(self):
        state = {"messages": [AIMessage(content="Final answer")],
                 "completed_by": ["backend_dev"], "iteration": 2}
        assert multi_assistants.supervisor(state) == "end"

    def test_tool_result_does_not_end(self):
        # After tools run, the last message is a ToolMessage; we must not end here.
        state = {"messages": [ToolMessage(content="result", tool_call_id="1")],
                 "completed_by": ["backend_dev", "tools"], "iteration": 3}
        assert multi_assistants.supervisor(state) != "end"

    def test_iteration_cap(self):
        state = {"messages": [AIMessage(content="x")], "completed_by": ["backend_dev"], "iteration": 7}
        assert multi_assistants.supervisor(state) == "end"


class TestMultiAssistantsAfterTools:
    def test_handoff_routing(self):
        state = {"handoff_to": "security", "completed_by": ["backend_dev", "tools"]}
        assert multi_assistants.after_tools(state) == "security_expert"

    def test_returns_last_agent_without_handoff(self):
        state = {"handoff_to": "", "completed_by": ["backend_dev", "tools"]}
        assert multi_assistants.after_tools(state) == "backend_dev"

    def test_tools_node_extracts_handoff(self, monkeypatch):
        class FakeToolNode:
            def __init__(self, tools):
                pass
            def invoke(self, state):
                return {"messages": [ToolMessage(content="Handed off", tool_call_id="1")]}
        monkeypatch.setattr(multi_assistants, "ToolNode", FakeToolNode)

        ai = _ai_with_tool("handoff_task", {"agent": "qa", "reason": "need tests"})
        state = {"messages": [ai], "completed_by": ["backend_dev"], "iteration": 0}
        out = multi_assistants.tools_node(state)
        assert out["handoff_to"] == "qa"

    def test_tools_node_malformed_handoff_is_safe(self, monkeypatch):
        class FakeToolNode:
            def __init__(self, tools):
                pass
            def invoke(self, state):
                return {"messages": [ToolMessage(content="x", tool_call_id="1")]}
        monkeypatch.setattr(multi_assistants, "ToolNode", FakeToolNode)

        # handoff_task with no 'agent' arg must not raise and yields empty handoff.
        ai = AIMessage(content="", tool_calls=[
            {"name": "handoff_task", "args": {}, "id": "1", "type": "tool_call"}
        ])
        state = {"messages": [ai], "completed_by": ["backend_dev"], "iteration": 0}
        out = multi_assistants.tools_node(state)
        assert out["handoff_to"] == ""


# --------------------------------------------------------------------------- #
# agent.py — SSRF helper                                                      #
# --------------------------------------------------------------------------- #
class TestSsrfHelper:
    def test_blocks_loopback(self):
        assert agent._is_blocked_ip("127.0.0.1") is True

    def test_blocks_private(self):
        assert agent._is_blocked_ip("10.0.0.5") is True
        assert agent._is_blocked_ip("192.168.1.1") is True

    def test_blocks_link_local_metadata(self):
        # AWS/GCP metadata endpoint.
        assert agent._is_blocked_ip("169.254.169.254") is True

    def test_blocks_ipv6_loopback(self):
        assert agent._is_blocked_ip("::1") is True

    def test_allows_public(self):
        assert agent._is_blocked_ip("8.8.8.8") is False

    def test_fetch_url_rejects_bad_scheme(self):
        assert "Invalid URL" in agent.fetch_url.invoke({"url": "ftp://example.com"})

    def test_fetch_url_blocks_localhost(self):
        # localhost resolves to a loopback address -> access denied.
        assert "Access denied" in agent.fetch_url.invoke({"url": "http://localhost/"})
