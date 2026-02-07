import json
from typing import Optional

import httpx
from aidial_sdk.chat_completion import Role, Request, Message, Stage, Choice
from pydantic import StrictStr


_UMS_CONVERSATION_ID = "ums_conversation_id"


class UMSAgentGateway:

    def __init__(self, ums_agent_endpoint: str):
        self.ums_agent_endpoint = ums_agent_endpoint

    async def response(
            self,
            choice: Choice,
            stage: Stage,
            request: Request,
            additional_instructions: Optional[str]
    ) -> Message:
        # 1. Get UMS conversation id from message history
        conversation_id = self.__get_ums_conversation_id(request)

        # 2. If no conversation id found then create new conversation
        if conversation_id is None:
            conversation_id = await self.__create_ums_conversation()
            choice.set_state({_UMS_CONVERSATION_ID: conversation_id})

        # 3. Get last message and make augmentation with additional instructions
        last_message = request.messages[-1].content
        if additional_instructions:
            last_message = f"{last_message}\n\nAdditional instructions: {additional_instructions}"

        # 4. Call UMS Agent
        response_content = await self.__call_ums_agent(conversation_id, last_message, stage)

        # 5. Return assistant message
        return Message(role=Role.ASSISTANT, content=StrictStr(response_content))

    def __get_ums_conversation_id(self, request: Request) -> Optional[str]:
        """Extract UMS conversation ID from previous messages if it exists"""
        for msg in request.messages:
            if msg.custom_content and msg.custom_content.state:
                state = msg.custom_content.state
                if isinstance(state, dict) and _UMS_CONVERSATION_ID in state:
                    return state[_UMS_CONVERSATION_ID]
        return None

    async def __create_ums_conversation(self) -> str:
        """Create a new conversation on UMS agent side"""
        async with httpx.AsyncClient() as client:
            response = await client.post(f"{self.ums_agent_endpoint}/conversations")
            data = response.json()
            return data["id"]

    async def __call_ums_agent(
            self,
            conversation_id: str,
            user_message: str,
            stage: Stage
    ) -> str:
        """Call UMS agent and stream the response"""
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{self.ums_agent_endpoint}/conversations/{conversation_id}/chat",
                json={
                    "message": {"role": "user", "content": user_message},
                    "stream": True
                }
            ) as response:
                content = ""
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]  # Remove "data: " prefix
                    if data.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        if "choices" in chunk:
                            delta_content = chunk["choices"][0]["delta"].get("content", "")
                            if delta_content:
                                content += delta_content
                                stage.append_content(delta_content)
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
                return content
