from typing import Dict

from google.genai.types import Content
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.artifacts import InMemoryArtifactService
from backend.multi_tool_agent.agent import root_agent


class AgentRunnerManager:
    """
    Manages Runner instances and agent interactions for users and sessions.

    Responsibilities:
      - Cache and provide Runner instances tied to specific sessions.
      - Orchestrate agent interactions and return the final response.
      - Share single in-memory SessionService and ArtifactService across all Runners.

    TODO:
      - Add cleanup mechanism for expired or excessive sessions (LRU/TTL).
    """

    APP_NAME = "multimodal_app"
    _global_artifact_service = InMemoryArtifactService()
    _global_session_service = InMemorySessionService()

    def __init__(self):
        # Per-session Runner cache
        self._user_runners: Dict[str, Runner] = {}

    async def init_runner(self, user_id: str, session_id: str) -> Runner:
        """
        Retrieve or create a cached Runner instance for the given user and session.
        """
        if session_id not in self._user_runners:
            print(f"Creating new runner for session '{session_id}'.")
            session = await self._global_session_service.get_session(
                app_name=self.APP_NAME, user_id=user_id, session_id=session_id
            )
            if not session:
                await self._global_session_service.create_session(
                    app_name=self.APP_NAME, user_id=user_id, session_id=session_id
                )

            runner = Runner(
                agent=root_agent,
                app_name=self.APP_NAME,
                session_service=self._global_session_service,
                artifact_service=self._global_artifact_service,
            )
            self._user_runners[session_id] = runner

        return self._user_runners[session_id]

    async def run_agent_interaction(
        self, runner: Runner, user_id: str, session_id: str, query_content: Content
    ) -> str:
        """
        Run the agent interaction loop for a given query and return the final response text.
        """
        final_response_text = "Agent did not produce a final response."
        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=query_content
        ):
            if event.is_final_response():
                if event.content and event.content.parts:
                    final_response_text = event.content.parts[0].text
                break
        return final_response_text

    async def run_query(
        self, user_id: str, session_id: str, query_content: Content
    ) -> str:
        """
        High-level API: Retrieve the Runner for the session and execute the query.
        """
        runner = await self.init_runner(user_id, session_id)
        return await self.run_agent_interaction(
            runner, user_id, session_id, query_content
        )
