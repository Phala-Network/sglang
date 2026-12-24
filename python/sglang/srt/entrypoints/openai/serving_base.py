from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Union

import anyio
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from sglang.srt.constants import ROUTING_KEY_HEADER
from sglang.srt.entrypoints.openai.encoding_dsv32 import DS32EncodingError
from sglang.srt.entrypoints.openai.protocol import ErrorResponse, OpenAIServingRequest
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.observability.req_time_stats import monotonic_time
from sglang.srt.runtime_context import get_observability, get_serving, get_spec
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dfly_validation import resolve_hy4_dfly_sampling_defaults
from sglang.srt.utils.framework_log_privacy import safe_exception_type
from sglang.srt.utils.json_response import ORJSONResponse, loads_json

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)


class GenerationStreamingResponse(StreamingResponse):
    """Close owned generators even if ASGI send fails while they are at yield."""

    def __init__(self, content, *, generation=None, **kwargs):
        super().__init__(content, **kwargs)
        self.generation = generation

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._close_generators()

    async def stream_response(self, send):
        try:
            await super().stream_response(send)
        finally:
            # Release generation before Starlette runs delayed background tasks.
            await self._close_generators()

    async def _close_generators(self):
        # Starlette may cancel the stream's AnyIO scope on disconnect.
        # Shield awaited cleanup from that scope, then propagate cancellation.
        with anyio.CancelScope(shield=True):
            async with AsyncExitStack() as stack:
                # Close events before generation, even if one close fails or
                # streaming never starts (for example response.start fails).
                if self.generation is not None:
                    stack.push_async_callback(self.generation.aclose)
                stack.push_async_callback(self.body_iterator.aclose)


def request_chat_template_error(
    chat_template_kwargs: Optional[dict],
    default_chat_template_kwargs: Optional[dict],
) -> Optional[str]:
    """Why a request's ``chat_template_kwargs`` may not be rendered, or None.

    ``apply_chat_template`` compiles a ``chat_template`` kwarg in place of the
    server's template, so a request may carry the key only when the server runs
    with --trust-request-chat-template, or with the value
    --default-chat-template-kwargs sets: the server merges that value into
    requests itself, and it renders nothing new. Every route that merges
    request kwargs into render kwargs calls this first.
    """
    if not chat_template_kwargs or "chat_template" not in chat_template_kwargs:
        return None
    defaults = default_chat_template_kwargs or {}
    if (
        "chat_template" in defaults
        and chat_template_kwargs["chat_template"] == defaults["chat_template"]
    ):
        return None
    if get_serving().trust_request_chat_template:
        return None
    return (
        "Request-supplied chat_template is not allowed. Start the server "
        "with --trust-request-chat-template to permit it."
    )


def split_model_parameter(model: str, served: str) -> Tuple[str, Optional[str]]:
    # Match the full name first because object-storage URIs contain colons.
    if model == served or ":" not in model:
        return model, None
    if model.startswith(f"{served}:"):
        return served, model[len(served) + 1 :]
    base, _, suffix = model.partition(":")
    return base, suffix


class OpenAIServingBase(ABC):
    """Abstract base class for OpenAI endpoint handlers"""

    def __init__(self, tokenizer_manager: TokenizerManager):
        self.tokenizer_manager = tokenizer_manager
        self.allowed_custom_labels = (
            set(get_observability().tokenizer_metrics_allowed_custom_labels)
            if isinstance(self.tokenizer_manager.server_args, ServerArgs)
            and get_observability().tokenizer_metrics_allowed_custom_labels
            else None
        )

    def _resolve_speculative_sampling_defaults(self, request, sampling_params):
        if get_spec().speculative_algorithm != "DFLY":
            return sampling_params
        return resolve_hy4_dfly_sampling_defaults(
            sampling_params,
            request_sampling=request.model_dump(
                include={"temperature", "top_k", "top_p", "min_p"},
                exclude_unset=True,
            ),
            architectures=self.tokenizer_manager.model_config.hf_config.architectures,
        )

    def _parse_model_parameter(self, model: str) -> Tuple[str, Optional[str]]:
        base, suffix = split_model_parameter(
            model, self.tokenizer_manager.served_model_name
        )
        if suffix is None:
            return base, None
        return base.strip(), suffix.strip() or None

    def _resolve_lora_path(
        self,
        request_model: str,
        explicit_lora_path: Optional[Union[str, List[Optional[str]]]],
    ) -> Optional[Union[str, List[Optional[str]]]]:
        """Resolve LoRA adapter with priority: model parameter > explicit lora_path.

        Returns adapter name or None. Supports both single values and lists (batches).
        """
        _, adapter_from_model = self._parse_model_parameter(request_model)

        # Model parameter adapter takes precedence
        if adapter_from_model is not None:
            return adapter_from_model

        # Fall back to explicit lora_path
        return explicit_lora_path

    async def handle_request(
        self, request: OpenAIServingRequest, raw_request: Request
    ) -> Union[Any, StreamingResponse, ErrorResponse]:
        """Handle the specific request type with common pattern
        If you want to override this method, you should be careful to record the validation time.
        """
        received_time = monotonic_time()

        try:
            # Validate request
            error_msg = self._validate_request(request)
            if error_msg:
                return self.create_error_response(error_msg)

            # Log the raw OpenAI request payload before conversion to tokenized form.
            request_logger = self.tokenizer_manager.request_logger
            if request_logger.log_requests and request_logger.log_requests_level >= 2:
                request_logger.log_openai_received_request(request, request=raw_request)

            # Convert off-loop: jinja render + full-prompt tokenization blocks
            # the loop on long prompts, and the rust tokenizer releases the GIL.
            loop = asyncio.get_running_loop()
            adapted_request, processed_request = await loop.run_in_executor(
                None, self._convert_to_internal_request, request, raw_request
            )

            if isinstance(adapted_request, (GenerateReqInput, EmbeddingReqInput)):
                # Only set timing fields if adapted_request supports them
                adapted_request.received_time = received_time

            # Note(Xinyuan): raw_request below is only used for detecting the connection of the client
            if hasattr(request, "stream") and request.stream:
                return await self._handle_streaming_request(
                    adapted_request, processed_request, raw_request
                )
            else:
                return await self._handle_non_streaming_request(
                    adapted_request, processed_request, raw_request
                )
        except HTTPException as e:
            return self.create_error_response(
                message=e.detail, err_type=str(e.status_code), status_code=e.status_code
            )
        except ValueError as e:
            return self.create_error_response(
                message=str(e),
                err_type="BadRequest",
                status_code=400,
            )
        except DS32EncodingError:
            logger.info("DS32EncodingError")
            return self.create_error_response(
                message="Invalid message encoding",
                err_type="BadRequest",
                status_code=400,
            )
        except Exception as e:
            logger.error("OpenAI request failed (type=%s)", safe_exception_type(e))
            return self.create_error_response(
                message="Internal server error",
                err_type="InternalServerError",
                status_code=500,
            )

    @abstractmethod
    def _request_id_prefix(self) -> str:
        """Generate request ID based on request type"""
        pass

    @abstractmethod
    def _convert_to_internal_request(
        self,
        request: OpenAIServingRequest,
        raw_request: Request = None,
    ) -> tuple[GenerateReqInput, OpenAIServingRequest]:
        """Convert OpenAI request to internal format"""
        pass

    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[StreamingResponse, ErrorResponse, ORJSONResponse]:
        """Handle streaming request

        Override this method in child classes that support streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    async def _handle_non_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[Any, ErrorResponse, ORJSONResponse]:
        """Handle non-streaming request

        Override this method in child classes that support non-streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support non-streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    def _validate_request(self, _: OpenAIServingRequest) -> Optional[str]:
        """Validate request"""
        pass

    def _top_logprobs_error(self, field: str, value: Optional[int]) -> Optional[str]:
        vocab_size = self.tokenizer_manager.model_config.vocab_size
        if value is not None and not 0 <= value <= vocab_size:
            return f"{field} must be in [0, {vocab_size}], got {value}."
        return None

    def create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
        param: Optional[str] = None,
    ) -> ORJSONResponse:
        """Create an error response"""
        # TODO: remove fastapi dependency in openai and move response handling to the entrypoint
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=param,
            code=status_code,
        )
        return ORJSONResponse(content=error.model_dump(), status_code=status_code)

    def create_streaming_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
    ) -> str:
        """Create a streaming error response"""
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=None,
            code=status_code,
        )
        return json.dumps({"error": error.model_dump()})

    def extract_custom_labels(self, raw_request):
        if (
            not self.allowed_custom_labels
            or not get_observability().tokenizer_metrics_custom_labels_header
        ):
            return None

        custom_labels = None
        header = get_observability().tokenizer_metrics_custom_labels_header
        try:
            raw_labels = (
                loads_json(raw_request.headers.get(header))
                if raw_request and raw_request.headers.get(header)
                else None
            )
        except json.JSONDecodeError as e:
            logger.warning("Invalid custom labels (%s)", safe_exception_type(e))
            raw_labels = None

        if isinstance(raw_labels, dict):
            custom_labels = {
                label: value
                for label, value in raw_labels.items()
                if label in self.allowed_custom_labels
            }
        return custom_labels

    def extract_routing_key(self, raw_request):
        if raw_request is None:
            return None
        return raw_request.headers.get(ROUTING_KEY_HEADER)

    def extract_routed_dp_rank_from_header(
        self, raw_request: Request, body_routed_dp_rank: Optional[int] = None
    ) -> Optional[int]:
        """Extract routed_dp_rank from HTTP header, with higher priority than routed_dp_rank in body.

        Header name: X-Data-Parallel-Rank (case-insensitive in HTTP/1.1/2)
        """
        if raw_request is None:
            return body_routed_dp_rank

        header_value = raw_request.headers.get("x-data-parallel-rank")
        if header_value is not None:
            try:
                header_dp_rank = int(header_value)
                if (
                    body_routed_dp_rank is not None
                    and header_dp_rank != body_routed_dp_rank
                ):
                    logger.debug(
                        f"X-Data-Parallel-Rank header ({header_dp_rank}) overrides "
                        f"body routed_dp_rank ({body_routed_dp_rank})"
                    )
                return header_dp_rank
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid X-Data-Parallel-Rank header: must be an integer, got '{header_value}'",
                )

        return body_routed_dp_rank
