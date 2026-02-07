import json
from copy import deepcopy
from typing import Any

from aidial_client import AsyncDial
from aidial_sdk.chat_completion import Role, Choice, Request, Message, Stage
from pydantic import StrictStr

from task.coordination.gpa import GPAGateway
from task.coordination.ums_agent import UMSAgentGateway
from task.logging_config import get_logger
from task.models import CoordinationRequest, AgentName
from task.prompts import COORDINATION_REQUEST_SYSTEM_PROMPT, FINAL_RESPONSE_SYSTEM_PROMPT
from task.stage_util import StageProcessor

logger = get_logger(__name__)


class MASCoordinator:

    def __init__(self, endpoint: str, deployment_name: str, ums_agent_endpoint: str):
        self.endpoint = endpoint
        self.deployment_name = deployment_name
        self.ums_agent_endpoint = ums_agent_endpoint

    async def handle_request(self, choice: Choice, request: Request) -> Message:
        # 1. Create AsyncDial client
        client = AsyncDial(base_url=self.endpoint, api_key="dial_api_key", api_version='2025-01-01-preview')

        # 2. Open stage for Coordination Request
        coordination_stage = StageProcessor.open_stage(choice, "Coordination Request")

        # 3. Prepare coordination request
        coordination_request = await self.__prepare_coordination_request(client, request)

        # 4. Add to the stage generated coordination request and close the stage
        coordination_stage.append_content(
            f"Agent: {coordination_request.agent_name}\n"
            f"Additional instructions: {coordination_request.additional_instructions}"
        )
        StageProcessor.close_stage_safely(coordination_stage)

        # 5. Handle coordination request
        agent_stage = StageProcessor.open_stage(choice, f"{coordination_request.agent_name} Agent Response")
        agent_message = await self.__handle_coordination_request(
            coordination_request, choice, agent_stage, request
        )
        StageProcessor.close_stage_safely(agent_stage)

        # 6. Generate final response based on the message from called agent
        final_message = await self.__final_response(client, choice, request, agent_message)
        return final_message

    async def __prepare_coordination_request(self, client: AsyncDial, request: Request) -> CoordinationRequest:
        # 1. Make call to LLM with prepared messages and COORDINATION_REQUEST_SYSTEM_PROMPT
        messages = self.__prepare_messages(request, COORDINATION_REQUEST_SYSTEM_PROMPT)
        response = await client.chat.completions.create(
            model=self.deployment_name,
            messages=messages,
            extra_body={
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response",
                        "schema": CoordinationRequest.model_json_schema()
                    }
                }
            }
        )

        # 2. Get content from response -> choice -> message -> content
        content = response.choices[0].message.content

        # 3. Load as dict
        result = json.loads(content)

        # 4. Create CoordinationRequest from result
        return CoordinationRequest.model_validate(result)

    def __prepare_messages(self, request: Request, system_prompt: str) -> list[dict[str, Any]]:
        # 1. Create array with messages, first message is system prompt
        messages = [{"role": "system", "content": system_prompt}]

        # 2. Iterate through messages from request
        for msg in request.messages:
            if msg.role == Role.USER and msg.custom_content:
                # User message with custom content - skip custom_content
                messages.append({"role": "user", "content": msg.content})
            else:
                # Otherwise append as dict with excluded none fields
                messages.append(msg.dict(exclude_none=True))

        return messages

    async def __handle_coordination_request(
            self,
            coordination_request: CoordinationRequest,
            choice: Choice,
            stage: Stage,
            request: Request
    ) -> Message:
        # Make appropriate coordination requests to proper agents and return the result
        if coordination_request.agent_name == AgentName.UMS:
            ums_gateway = UMSAgentGateway(self.ums_agent_endpoint)
            return await ums_gateway.response(choice, stage, request, coordination_request.additional_instructions)
        else:
            gpa_gateway = GPAGateway(self.endpoint)
            return await gpa_gateway.response(choice, stage, request, coordination_request.additional_instructions)

    async def __final_response(
            self, client: AsyncDial,
            choice: Choice,
            request: Request,
            agent_message: Message
    ) -> Message:
        # 1. Prepare messages with FINAL_RESPONSE_SYSTEM_PROMPT
        messages = self.__prepare_messages(request, FINAL_RESPONSE_SYSTEM_PROMPT)

        # 2. Make augmentation of retrieved agent response (as context) with user request (as user request)
        last_msg = messages[-1]
        augmented_content = (
            f"Context from agent response:\n{agent_message.content}\n\n"
            f"User request:\n{last_msg['content']}"
        )

        # 3. Update last message content with augmented prompt
        messages[-1] = {**last_msg, "content": augmented_content}

        # 4. Call LLM with streaming
        response = await client.chat.completions.create(
            model=self.deployment_name,
            messages=messages,
            stream=True
        )

        # 5. Stream final response to choice
        content = ""
        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                delta_content = chunk.choices[0].delta.content
                content += delta_content
                choice.append_content(delta_content)

        return Message(role=Role.ASSISTANT, content=StrictStr(content))
