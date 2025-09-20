import pytest
from unittest.mock import AsyncMock, MagicMock
from google.genai.types import Content, Part
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.artifacts import InMemoryArtifactService
from backend.multi_tool_agent.agent import root_agent
from backend.utils.agent_runner_manager import AgentRunnerManager


@pytest.fixture
def agent_runner_manager():
    """Fixture to provide a clean AgentRunnerManager instance for each test."""
    # Reset the global services for isolation between tests if necessary,
    # though InMemory services are usually fine for this.
    AgentRunnerManager._global_artifact_service = InMemoryArtifactService()
    AgentRunnerManager._global_session_service = InMemorySessionService()
    return AgentRunnerManager()


@pytest.mark.asyncio
async def test_init_runner_new_session(agent_runner_manager):
    """Test that init_runner creates a new Runner and session if one doesn't exist."""
    user_id = "test_user_1"
    session_id = "test_session_1"

    runner = await agent_runner_manager.init_runner(user_id, session_id)

    assert isinstance(runner, Runner)
    assert session_id in agent_runner_manager._user_runners
    # Verify a session was created in the global service
    session = await agent_runner_manager._global_session_service.get_session(
        app_name=AgentRunnerManager.APP_NAME, user_id=user_id, session_id=session_id
    )
    assert session is not None


@pytest.mark.asyncio
async def test_init_runner_existing_session(agent_runner_manager):
    """Test that init_runner returns an existing Runner for the same session."""
    user_id = "test_user_2"
    session_id = "test_session_2"

    first_runner = await agent_runner_manager.init_runner(user_id, session_id)
    second_runner = await agent_runner_manager.init_runner(user_id, session_id)

    assert first_runner is second_runner  # Should be the same instance
    assert session_id in agent_runner_manager._user_runners


@pytest.mark.asyncio
async def test_run_agent_interaction_final_response(agent_runner_manager):
    """Test run_agent_interaction with a mock runner that produces a final response."""
    user_id = "test_user_3"
    session_id = "test_session_3"
    query_content = Content(parts=[Part(text="Hello agent")])
    expected_response = "Agent says hi back!"

    # Create a mock runner
    mock_runner = MagicMock(spec=Runner)

    # Configure the run_async method of the mock runner to yield events
    async def mock_run_async(*args, **kwargs):
        # Simulate intermediate events and then a final response
        yield MagicMock(
            is_final_response=lambda: False, content=None
        )  # A non-final event
        yield MagicMock(
            is_final_response=lambda: True,
            content=Content(parts=[Part(text=expected_response)]),
        )

    mock_runner.run_async = mock_run_async

    # Manually add the mock_runner to the manager's cache for this test
    # (or you could mock init_runner to return it, but this is simpler for testing run_agent_interaction directly)
    await agent_runner_manager._global_session_service.create_session(
        app_name=AgentRunnerManager.APP_NAME, user_id=user_id, session_id=session_id
    )
    agent_runner_manager._user_runners[session_id] = mock_runner

    response = await agent_runner_manager.run_agent_interaction(
        mock_runner, user_id, session_id, query_content
    )

    assert response == expected_response


@pytest.mark.asyncio
async def test_run_agent_interaction_no_final_response(agent_runner_manager):
    """Test run_agent_interaction when the agent does not produce a final response."""
    user_id = "test_user_4"
    session_id = "test_session_4"
    query_content = Content(parts=[Part(text="Long running task")])

    mock_runner = MagicMock(spec=Runner)

    async def mock_run_async_no_final(*args, **kwargs):
        yield MagicMock(is_final_response=lambda: False, content=None)
        yield MagicMock(
            is_final_response=lambda: False,
            content=Content(parts=[Part(text="Still thinking...")]),
        )
        # No final response yielded

    mock_runner.run_async = mock_run_async_no_final

    await agent_runner_manager._global_session_service.create_session(
        app_name=AgentRunnerManager.APP_NAME, user_id=user_id, session_id=session_id
    )
    agent_runner_manager._user_runners[session_id] = mock_runner

    response = await agent_runner_manager.run_agent_interaction(
        mock_runner, user_id, session_id, query_content
    )

    assert response == "Agent did not produce a final response."


@pytest.mark.asyncio
async def test_run_query_integration(agent_runner_manager):
    """
    Test the high-level run_query method, verifying it calls init_runner
    and then run_agent_interaction.
    """
    user_id = "test_user_5"
    session_id = "test_session_5"
    query_content = Content(parts=[Part(text="Integrated query")])
    expected_response = "Integrated response!"

    # Mock run_agent_interaction directly on the manager instance
    # This prevents needing to mock the Runner's internal behavior for this test
    agent_runner_manager.run_agent_interaction = AsyncMock(
        return_value=expected_response
    )

    response = await agent_runner_manager.run_query(user_id, session_id, query_content)

    assert response == expected_response

    # Verify init_runner was called
    runner = await agent_runner_manager.init_runner(
        user_id, session_id
    )  # Call to retrieve the actual runner created
    assert (
        session_id in agent_runner_manager._user_runners
    )  # Ensure runner was created/retrieved

    # Verify run_agent_interaction was called with the correct arguments
    agent_runner_manager.run_agent_interaction.assert_awaited_once_with(
        runner, user_id, session_id, query_content
    )


@pytest.mark.asyncio
async def test_global_services_shared(agent_runner_manager):
    """Verify that all runners share the same global session and artifact services."""
    user_id_1 = "userA"
    session_id_1 = "sessionA"
    user_id_2 = "userB"
    session_id_2 = "sessionB"

    runner_1 = await agent_runner_manager.init_runner(user_id_1, session_id_1)
    runner_2 = await agent_runner_manager.init_runner(user_id_2, session_id_2)

    assert runner_1.session_service is agent_runner_manager._global_session_service
    assert runner_2.session_service is agent_runner_manager._global_session_service
    assert runner_1.artifact_service is agent_runner_manager._global_artifact_service
    assert runner_2.artifact_service is agent_runner_manager._global_artifact_service
    assert runner_1.session_service is runner_2.session_service
    assert runner_1.artifact_service is runner_2.artifact_service
