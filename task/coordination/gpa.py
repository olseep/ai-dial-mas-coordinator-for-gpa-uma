from copy import deepcopy
from typing import Optional, Any

from aidial_client import AsyncDial
from aidial_sdk.chat_completion import Role, Choice, Request, Message, CustomContent, Stage, Attachment
from pydantic import StrictStr

from task.stage_util import StageProcessor

_IS_GPA = "is_gpa"
_GPA_MESSAGES = "gpa_messages"


class GPAGateway:

    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    async def response(
            self,
            choice: Choice,
            stage: Stage,
            request: Request,
            additional_instructions: Optional[str]
    ) -> Message:
        # 1. Create AsyncDial
        client = AsyncDial(base_url=self.endpoint, api_key="dial_api_key", api_version='2025-01-01-preview')

        # 2. Make call with streaming
        messages = self.__prepare_gpa_messages(request, additional_instructions)
        response = await client.chat.completions.create(
            model="general-purpose-agent",
            messages=messages,
            stream=True,
            extra_headers={'x-conversation-id': request.headers.get('x-conversation-id')}
        )

        # 3. Create variables to collect data
        content = ""
        result_custom_content = CustomContent(attachments=[])
        stages_map: dict[int, Stage] = {}

        # 4. Async loop through chunks
        async for chunk in response:
            delta = chunk.choices[0].delta
            print(f"Delta: {delta}")

            # If delta has content, append to stage
            if delta.content:
                content += delta.content
                stage.append_content(delta.content)

            # If delta has custom_content
            if delta.custom_content:
                # Attachments
                if delta.custom_content.attachments:
                    result_custom_content.attachments.extend(delta.custom_content.attachments)

                # State
                if delta.custom_content.state:
                    result_custom_content.state = delta.custom_content.state

                # Stages propagation
                cc_dict = delta.custom_content.dict(exclude_none=True)
                if 'stages' in cc_dict:
                    for stg in cc_dict['stages']:
                        idx = stg['index']
                        if idx in stages_map:
                            if 'content' in stg:
                                stages_map[idx].append_content(stg['content'])
                            if 'attachments' in stg:
                                for att in stg['attachments']:
                                    stages_map[idx].add_attachment(**att)
                            if 'status' in stg and stg['status'] == 'completed':
                                StageProcessor.close_stage_safely(stages_map[idx])
                        else:
                            new_stage = StageProcessor.open_stage(choice, stg.get('name'))
                            stages_map[idx] = new_stage
                            if 'content' in stg:
                                new_stage.append_content(stg['content'])

        # 5. Propagate result_custom_content to choice
        if result_custom_content.attachments:
            for attachment in result_custom_content.attachments:
                sdk_att = Attachment(**attachment.dict(exclude_none=True))
                choice.add_attachment(**sdk_att.dict(exclude_none=True))

        # 6. Save GPA state to choice
        choice.set_state({_IS_GPA: True, _GPA_MESSAGES: result_custom_content.state})

        # 7. Return assistant message with content
        return Message(role=Role.ASSISTANT, content=StrictStr(content))

    def __prepare_gpa_messages(self, request: Request, additional_instructions: Optional[str]) -> list[dict[str, Any]]:
        # 1. Create res_messages empty array
        res_messages = []

        # 2. Loop through request messages
        for i in range(len(request.messages)):
            msg = request.messages[i]
            if msg.role == Role.ASSISTANT:
                if msg.custom_content and msg.custom_content.state:
                    state = msg.custom_content.state
                    if isinstance(state, dict) and state.get(_IS_GPA) is True:
                        # Add user message before this assistant message
                        res_messages.append(request.messages[i - 1].dict(exclude_none=True))
                        # Add assistant message with restored GPA state
                        msg_copy = deepcopy(msg)
                        msg_copy.custom_content.state = state.get(_GPA_MESSAGES)
                        res_messages.append(msg_copy.dict(exclude_none=True))

        # 3. Add last message (user message) as dict with none excluded
        res_messages.append(request.messages[-1].dict(exclude_none=True))

        # 4. Augment with additional instructions if present
        if additional_instructions:
            res_messages[-1]["content"] = f"{res_messages[-1]['content']}\n\nAdditional instructions: {additional_instructions}"

        # 5. Return res_messages
        return res_messages
