"""Read-only conversational intake; actual tasks still use the existing run API."""
import asyncio
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.app.agent.provider import ProviderError, get_default_provider
from backend.app.conversation import ConversationDecision, conversation_prompt

router = APIRouter(prefix='/api/conversation', tags=['conversation'])
logger = logging.getLogger(__name__)
INTAKE_TIMEOUT_SECONDS = 90


class ConversationRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=4000)


@router.post('')
async def converse(payload: ConversationRequest):
    try:
        provider = get_default_provider()
        async with asyncio.timeout(INTAKE_TIMEOUT_SECONDS):
            decision, metadata = await provider.generate_structured(
                conversation_prompt(payload.message), ConversationDecision)
    except ProviderError as error:
        logger.warning('Conversation provider failed: %s', error.code or 'provider_error')
        if error.notice:
            status = 429 if error.code in ('daily_quota', 'rate_limit') else 504 if error.code == 'provider_timeout' else 503
            return JSONResponse(status_code=status, content={
                'detail': error.user_message + ' No task was started.', 'provider_error': error.notice})
        raise HTTPException(503, 'I could not process the request. No task was started. Please try again.') from None
    except TimeoutError:
        message = 'The AI provider took too long to respond. Please try again.'
        return JSONResponse(status_code=504, content={
            'detail': message + ' No task was started.',
            'provider_error': {'code': 'provider_timeout', 'message': message}})
    except ValueError:
        logger.warning('Conversation intake failed; no task was started')
        raise HTTPException(503, 'I could not process the request. No task was started. Please try again.') from None
    usage = provider.usage_snapshot() or {}
    return {
        **decision.model_dump(),
        'provider': metadata.get('provider', type(provider).__name__),
        'model': metadata.get('model', getattr(provider, 'model', '')),
        'usage': {key: usage[key] for key in ('requests', 'prompt_tokens', 'completion_tokens', 'total_tokens', 'incomplete')
                  if key in usage},
    }
