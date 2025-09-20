from fastapi import APIRouter, HTTPException, status, Body, Header
from fastapi.responses import JSONResponse
from typing import List, Annotated

from google.genai.types import Part, Content
from backend.utils.agent_runner_manager import AgentRunnerManager


class APIRoutes:
    """
    Defines the API routes. Business logic is delegated to AgentRunnerManager.
    """

    def __init__(self, agent_runner_manager: AgentRunnerManager):
        self.router = APIRouter(tags=["Agent Interaction"], prefix="/api")
        self.agent_runner_manager = agent_runner_manager

        # Register routes
        self.router.post(
            "/send_message",
            summary="Send a list of parts (text or file) to the agent",
            response_description="Returns the text response from the agent",
        )(self.send_message)

    async def send_message(
        self,
        user_id: Annotated[str, Header(description="The user's unique identifier.")],
        session_id: Annotated[
            str, Header(description="The session's unique identifier.")
        ],
        tList: List[Part] = Body(
            ...,
            description="A list of parts, where each part can be text or a file.",
            examples=[
                {"text": "Hello, what is it?"},
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": "base64-encoded-image-data",
                    }
                },
            ],
        ),
    ) -> JSONResponse:
        """
        API endpoint: Send a list of message parts to the agent.
        """
        try:
            if not tList:
                raise ValueError("At least one input is required")

            query_content = Content(role="user", parts=tList)

            agent_response_text = await self.agent_runner_manager.run_query(
                user_id=user_id, session_id=session_id, query_content=query_content
            )

            return JSONResponse(
                content={"agent_response": agent_response_text},
                status_code=status.HTTP_200_OK,
            )

        except ValueError as ve:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(ve),
            )
        except Exception as e:
            print(f"Failed to process message: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process message: {str(e)}",
            )
