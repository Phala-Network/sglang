# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The base class of a backend for grammar-guided constrained decoding."""

import json
import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_parallel,
    get_serving,
)
from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

GRAMMAR_BACKEND_REGISTRY = {}


@dataclass
class GrammarStats:
    compilation_time: Optional[float] = None
    schema_count: Optional[int] = None
    ebnf_size: Optional[int] = None
    is_cache_hit: bool = False
    is_grammar_aborted: bool = False
    tree_traversal_time: List[float] = field(default_factory=list)
    dispatch_type: Optional[str] = None
    num_timeout: int = 0


class GrammarRow(NamedTuple):
    """Grammar and destination row for a batched vocab-mask fill."""

    row: int
    grammar: "BaseGrammarObject"


class BaseGrammarObject:
    def __init__(self):
        self._finished = False
        self.grammar_stats = None
        self.current_token = None

    def __repr__(self):
        # Req.__repr__ prints the grammar, and rank consensus checks compare
        # those reprs across ranks; the default repr carries a per-process address.
        return f"{type(self).__name__}()"

    def maybe_init_reasoning(self, reasoning: bool):
        pass

    def accept_token(self, token: int) -> None:
        """
        Accept a token in the grammar.
        """
        raise NotImplementedError()

    def rollback(self, k: int):
        raise NotImplementedError()

    def try_accept_tokens(self, tokens: List[int]) -> bool:
        """Accept all of ``tokens`` if the grammar allows them; otherwise leave the
        state untouched and return False. Backends that cannot probe return False."""
        return False

    def is_terminated(self):
        return False

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        raise NotImplementedError()

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        raise NotImplementedError()

    @staticmethod
    def fill_vocab_mask_batched(
        entries: List[GrammarRow], vocab_mask: torch.Tensor
    ) -> None:
        """Fill listed rows, leaving unlisted rows untouched."""
        for entry in entries:
            entry.grammar.fill_vocab_mask(vocab_mask, entry.row)

    @staticmethod
    def reset_vocab_mask(vocab_mask: torch.Tensor) -> None:
        """Restore a reusable mask to the backend's unconstrained state."""
        raise NotImplementedError()

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        raise NotImplementedError()

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        raise NotImplementedError()

    def copy(self) -> "BaseGrammarObject":
        return self

    def memory_size_bytes(self) -> Optional[int]:
        """Approximate host memory held by the compiled artifact behind this
        grammar, or None when the backend cannot report it (the cache then
        charges ``BaseGrammarBackend.NOMINAL_GRAMMAR_BYTES``)."""
        return None

    @property
    def finished(self):
        return self._finished

    @finished.setter
    def finished(self, finished):
        self._finished = finished


class GrammarMask(NamedTuple):
    """A filled vocab_mask plus the backend that applies it.

    The grammar is any one of the batch's -- a handle, not per-request state.
    """

    grammar: BaseGrammarObject
    vocab_mask: torch.Tensor

    def apply(self, logits: torch.Tensor) -> None:
        self.grammar.apply_vocab_mask(logits=logits, vocab_mask=self.vocab_mask)


def _grammar_key_contains_nul(key_type: str, key_string: str) -> bool:
    """A NUL in a spec segfaults xgrammar's regex converter, which a JSON schema
    also reaches through `pattern` (possibly escaped). Drop once the upstream fix
    https://github.com/mlc-ai/xgrammar/pull/850 is in our pinned version.
    """
    if "\x00" in key_string:
        return True
    if key_type not in ("json", "structural_tag"):
        return False
    try:
        decoded = json.loads(key_string)
    except ValueError:
        # Malformed JSON: the backend's own parse reports it as a normal error.
        return False

    stack = [decoded]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            if "\x00" in node:
                return True
        elif isinstance(node, dict):
            stack.extend(node.keys())
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return False


class InvalidGrammarObject(BaseGrammarObject):
    """Represents a grammar that failed to compile, carrying the original error message."""

    def __init__(
        self,
        error_message: str = "Unknown grammar error",
        status_code: int = 400,
        error_type: str = "BadRequestError",
    ):
        super().__init__()
        self.error_message = error_message
        # Only a 400 is a property of the grammar; other codes are not cached.
        self.status_code = status_code
        self.error_type = error_type

    def __repr__(self):
        return f"InvalidGrammarObject(error_message={self.error_message!r})"

    def memory_size_bytes(self) -> int:
        # The scheduler caches failed compilations too, so a stream of distinct
        # invalid grammars must still count against the budget.
        return len(self.error_message.encode("utf-8", "replace"))


class BaseGrammarBackend:
    _enable_strict_thinking: bool = False

    # Compiled grammars are kept in an LRU cache bounded by host memory. Each
    # compiled grammar holds per-vocabulary token tables, so an unbounded cache
    # leaks host memory whenever clients send a different json_schema / regex /
    # EBNF per request. The bounds are fixed: 1 GiB and 4096 entries; failed
    # compilations have their own, smaller bounds inside those, so a stream of
    # distinct invalid schemas cannot flush the valid ones. Backends and tests
    # can still pass ``cache_limit_bytes`` to the constructor. Entries are
    # charged what the backend reports, and xgrammar's ``memory_size_bytes``
    # undercounts the RSS a compiled grammar adds, so the real footprint can
    # exceed the budget by a few times; the entry bound caps that.
    # In-flight requests keep their own ``copy()`` of a grammar, so evicting an
    # entry is safe.
    DEFAULT_CACHE_LIMIT_BYTES = 1 << 30
    CACHE_MAX_ENTRIES = 4096
    INVALID_CACHE_MAX_BYTES = 4 << 20
    INVALID_CACHE_MAX_ENTRIES = 256
    COMPILER_WORKERS = 2
    # Requests whose grammar is compiling or not yet consumed; past either
    # bound a request gets an uncached 503.
    MAX_PENDING_COMPILES = 32
    MAX_PENDING_BYTES = 16 << 20
    # Charged per entry when the backend has no size API (outlines, llguidance).
    NOMINAL_GRAMMAR_BYTES = 1 << 20

    def __init__(self, cache_limit_bytes: Optional[int] = None):
        self.executor = ThreadPoolExecutor(
            max_workers=self.COMPILER_WORKERS, thread_name_prefix="grammar"
        )
        if cache_limit_bytes is None:
            cache_limit_bytes = self.DEFAULT_CACHE_LIMIT_BYTES
        # <= 0 disables a bound.
        self.cache_limit_bytes = int(cache_limit_bytes)
        self.cache_max_entries = self.CACHE_MAX_ENTRIES
        self.invalid_cache_max_bytes = self.INVALID_CACHE_MAX_BYTES
        self.invalid_cache_max_entries = self.INVALID_CACHE_MAX_ENTRIES
        self.cache: OrderedDict[Tuple[str, str], BaseGrammarObject] = OrderedDict()
        self._cache_entry_bytes: Dict[Tuple[str, str], int] = {}
        self.cache_size_bytes = 0
        self._invalid_keys: OrderedDict[Tuple[str, str], None] = OrderedDict()
        self._invalid_cache_bytes = 0

        # Concurrent requests for one key share one compile (a flight). Every
        # request owns a waiter future and a pending slot (its key's bytes)
        # from submission until the compile finishes and the request released
        # it, so an aborted request still holds its slot while its compile
        # runs or waits. A rejection here is rank-local, which PP stages cannot
        # agree on, so PP > 1 has no pending limit.
        self._lock = threading.RLock()
        self._inflight: Dict[Tuple[str, str], Future] = {}
        self._pending: Dict[Future, List] = {}  # waiter -> [bytes, released]
        self._pending_bytes = 0
        try:
            pp_size = get_parallel().pp_size
        except ValueError:  # not published: direct use, e.g. in tests
            pp_size = 1
        self.max_pending_compiles = self.MAX_PENDING_COMPILES if pp_size == 1 else 0
        self.max_pending_bytes = self.MAX_PENDING_BYTES
        # Lifetime counters for budget_snapshot; a reset keeps them.
        self._observations = dict.fromkeys(
            (
                "cache_lookup_hits",
                "cache_lookup_misses",
                "capacity_rejections",
                "compiles_started",
                "compiles_finished",
            ),
            0,
        )
        self._observations.update(compile_queue_seconds=0.0, compile_wall_seconds=0.0)

    def _not_supported(self, key_type: str, key_string: str) -> BaseGrammarObject:
        logger.warning(f"Skip unsupported {key_type=}, {key_string=}")
        return InvalidGrammarObject()

    @property
    def enable_strict_thinking(self):
        return self._enable_strict_thinking

    def get_request_grammar_key(
        self,
        key: Tuple[str, str],
        *,
        input_ids: Sequence[int],
        thinking_budget: Optional[int],
        require_reasoning: bool = False,
    ) -> Tuple[str, str]:
        """Cache key for this request's grammar; may depend on how the prompt ends,
        on the request's thinking budget and on whether it reasons."""
        return key

    def reserve_framing_tokens(self, token_ids: Sequence[int]) -> None:
        """Let ``token_ids`` match only token-level framing, never grammar text."""

    def compile_framed_grammar(
        self, grammar: BaseGrammarObject, frame: Callable[[dict], dict]
    ) -> Optional[BaseGrammarObject]:
        """Compile ``frame(content)``, an XGrammar structural tag embedding ``grammar``
        as content; None if the backend cannot embed it."""
        return None

    @property
    def is_support_token_filter(self):
        return False

    def set_token_filter(
        self, vocab_mask, token_ids, batch_idx, is_allowed=True, reset_vocab_mask=True
    ):
        """Set or clear specific tokens in the vocab mask. No-op by default."""
        pass

    def init_strict_reasoning_grammar(self, reasoning: bool):
        """Create a grammar object for strict token filtering only. Returns None by default."""
        return None

    def dispatch_fallback(self, key_type: str, key_string: str) -> BaseGrammarObject:
        """
        This function should not be reached in any case.
        """
        raise ValueError(f"Invalid key_type: {key_type}={key_string}")

    def dispatch_json(self, key_string: str) -> BaseGrammarObject:
        return self._not_supported("json", key_string)

    def dispatch_regex(self, key_string: str) -> BaseGrammarObject:
        return self._not_supported("regex", key_string)

    def dispatch_ebnf(self, key_string: str) -> BaseGrammarObject:
        return self._not_supported("ebnf", key_string)

    def dispatch_structural_tag(self, key_string: str) -> BaseGrammarObject:
        return self._not_supported("structural_tag", key_string)

    def _init_value_dispatch(
        self, key: Tuple[str, str], require_reasoning: bool
    ) -> BaseGrammarObject:
        s = time.perf_counter()
        key_type, key_string = key
        if _grammar_key_contains_nul(key_type, key_string):
            logger.error(f"Rejecting {key_type} grammar containing a NUL byte")
            return InvalidGrammarObject(
                f"Invalid {key_type}: NUL bytes (\\u0000) are not allowed"
            )
        if key_type == "json":
            grammar = self.dispatch_json(key_string)
        elif key_type == "regex":
            grammar = self.dispatch_regex(key_string)
        elif key_type in ("ebnf", "full_assistant_ebnf"):
            grammar = self.dispatch_ebnf(key_string)
        elif key_type == "structural_tag":
            grammar = self.dispatch_structural_tag(key_string)
        else:
            grammar = self.dispatch_fallback(key_type, key_string)

        if grammar is not None and grammar.grammar_stats is not None:
            grammar.grammar_stats.compilation_time = time.perf_counter() - s
        return grammar

    def get_cached_or_future_value(
        self, key: Tuple[str, str], require_reasoning: bool
    ) -> Tuple[BaseGrammarObject | Future[BaseGrammarObject], bool]:
        with self._lock:
            value = self.cache.get(key)
            if value is not None:
                self.cache.move_to_end(key)  # mark as most recently used
                self._observations["cache_lookup_hits"] += 1
            else:
                self._observations["cache_lookup_misses"] += 1
        if value is not None:
            copied_value = value.copy()
            copied_value.maybe_init_reasoning(require_reasoning)
            return copied_value, True

        future = Future()
        weight = self.key_bytes(key)
        with self._lock:
            if 0 < self.max_pending_compiles and (
                len(self._pending) >= self.max_pending_compiles
                or 0 < self.max_pending_bytes < self._pending_bytes + weight
            ):
                self._observations["capacity_rejections"] += 1
                future.set_result(
                    InvalidGrammarObject(
                        "Grammar compilation capacity exhausted; retry later",
                        status_code=503,
                        error_type="ServiceUnavailableError",
                    )
                )
                return future, False
            source = self._inflight.get(key)
            is_new = source is None
            if is_new:
                waiters = []
                source = self.executor.submit(
                    self._run_compile,
                    key,
                    waiters,
                    require_reasoning,
                    time.perf_counter(),
                )
                source._grammar_waiters = waiters
                self._inflight[key] = source
            source._grammar_waiters.append(future)
            future._grammar_source = source
            future._grammar_require_reasoning = require_reasoning
            self._pending[future] = [weight, False]
            self._pending_bytes += weight
            if is_new:
                source.add_done_callback(
                    lambda done, key=key: self._complete_compile(key, done)
                )
        return future, False

    def _run_compile(
        self,
        key: Tuple[str, str],
        waiters: List[Future],
        require_reasoning: bool,
        submitted: float,
    ) -> Optional[BaseGrammarObject]:
        with self._lock:
            # Every request that wanted this compile was aborted or timed out.
            if all(
                waiter.cancelled() or self._pending.get(waiter, (0, True))[1]
                for waiter in waiters
            ):
                source = self._inflight.get(key)
                if source is not None and source._grammar_waiters is waiters:
                    del self._inflight[key]
                return None
            started = time.perf_counter()
            self._observations["compiles_started"] += 1
            self._observations["compile_queue_seconds"] += started - submitted
        try:
            return self._init_value_dispatch(key, require_reasoning)
        finally:
            with self._lock:
                self._observations["compiles_finished"] += 1
                self._observations["compile_wall_seconds"] += (
                    time.perf_counter() - started
                )

    def budget_snapshot(self) -> dict:
        """Fixed-size cache and compile-admission figures; never blocks on the
        compile lock and never reads keys. Cache bytes are the approximate
        admission charge, not RSS; pending bytes cover input keys only."""
        if not self._lock.acquire(blocking=False):
            return {"available": False, "reason": "busy"}
        try:
            return {
                "available": True,
                "cache_entries": len(self.cache),
                "approx_cache_bytes": self.cache_size_bytes,
                "cache_limit_bytes": self.cache_limit_bytes,
                "pending_requests": len(self._pending),
                "pending_input_bytes": self._pending_bytes,
                "inflight_compiles": len(self._inflight),
                **self._observations,
            }
        finally:
            self._lock.release()

    def _complete_compile(self, key: Tuple[str, str], source: Future) -> None:
        with self._lock:
            if self._inflight.get(key) is source:
                del self._inflight[key]
            # Break the source <-> waiter cycle so the compiled grammar is freed
            # by refcount (the scheduler freezes the cyclic gc).
            waiters = source.__dict__.pop("_grammar_waiters")
            for waiter in waiters:
                if waiter.set_running_or_notify_cancel():
                    # Each request owns its matcher; only the compiled ctx is shared.
                    try:
                        value = source.result()
                        if value is not None:
                            value = value.copy()
                            if value.grammar_stats is not None:
                                value.grammar_stats.is_cache_hit = False
                            value.maybe_init_reasoning(
                                waiter._grammar_require_reasoning
                            )
                    except Exception as e:
                        waiter.set_exception(e)
                    else:
                        waiter.set_result(value)
                entry = self._pending.get(waiter)
                if entry is not None and entry[1]:
                    self._drop_pending(waiter)

    def release_future(self, future: Future) -> None:
        """The request no longer needs ``future``: its pending slot is freed once
        its compile has finished."""
        with self._lock:
            entry = self._pending.get(future)
            if entry is None:
                return
            if future._grammar_source.done():
                self._drop_pending(future)
            else:
                entry[1] = True

    def _drop_pending(self, future: Future) -> None:
        self._pending_bytes -= self._pending.pop(future)[0]

    @staticmethod
    def key_bytes(key: Tuple[str, str]) -> int:
        """Bytes the cache holds for the key itself (the schema / regex /
        EBNF text); for an InvalidGrammarObject this is most of the entry."""
        return sum(len(str(part).encode("utf-8", "replace")) for part in key)

    def _charge_bytes(self, key: Tuple[str, str], value: BaseGrammarObject) -> int:
        size = value.memory_size_bytes()
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            size = self.NOMINAL_GRAMMAR_BYTES
        return size + self.key_bytes(key)

    def _over_budget(self) -> bool:
        return 0 < self.cache_limit_bytes < self.cache_size_bytes

    def set_cache(self, key: Tuple[str, str], value: BaseGrammarObject):
        invalid = isinstance(value, InvalidGrammarObject)
        if invalid and value.status_code != 400:
            return  # capacity or server failure, not a property of the grammar
        with self._lock:
            self.discard_cache(key)
            self.cache[key] = value
            size = self._charge_bytes(key, value)
            self._cache_entry_bytes[key] = size
            self.cache_size_bytes += size
            if invalid:
                self._invalid_keys[key] = None
                self._invalid_cache_bytes += size
                while self._invalid_keys and (
                    0 < self.invalid_cache_max_entries < len(self._invalid_keys)
                    or 0 < self.invalid_cache_max_bytes < self._invalid_cache_bytes
                ):
                    self.discard_cache(next(iter(self._invalid_keys)))
            # The entry just inserted always stays, so an immediately repeated
            # grammar still hits even when it alone exceeds the budget.
            while len(self.cache) > 1 and (
                self._over_budget() or 0 < self.cache_max_entries < len(self.cache)
            ):
                evicted_key = next(iter(self.cache))
                self.discard_cache(evicted_key)
                logger.debug(
                    "Grammar cache over budget (%d bytes, %d entries); evicted %s grammar",
                    self.cache_limit_bytes,
                    self.cache_max_entries,
                    evicted_key[0],
                )

    def discard_cache(self, key: Tuple[str, str]) -> None:
        """Drop one entry (if present) and release its share of the budget."""
        with self._lock:
            if key not in self.cache:
                return
            del self.cache[key]
            size = self._cache_entry_bytes.pop(key, 0)
            self.cache_size_bytes -= size
            if key in self._invalid_keys:
                del self._invalid_keys[key]
                self._invalid_cache_bytes -= size

    def reset(self):
        with self._lock:
            self.cache.clear()
            self._cache_entry_bytes.clear()
            self.cache_size_bytes = 0
            self._invalid_keys.clear()
            self._invalid_cache_bytes = 0


def register_grammar_backend(name, init_func):
    GRAMMAR_BACKEND_REGISTRY[name] = init_func


def grammar_stop_token_ids(tokenizer, eos_token_ids=None) -> Optional[set]:
    """Stop tokens known at startup: config EOS, tokenizer EOS and additional
    stop tokens. A stop token missing here is ordinary text to the grammar, so a
    constrained request could end on it before the grammar is complete."""
    ids = set(eos_token_ids or ())
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None:
        ids.add(eos_token_id)
    ids.update(getattr(tokenizer, "additional_stop_token_ids", None) or ())
    return ids or None


def create_grammar_backend(
    server_args: ServerArgs,
    tokenizer,
    vocab_size: int,
    eos_token_ids: Optional[set] = None,
    think_end_ids: Optional[List[int]] = None,
) -> Optional[BaseGrammarBackend]:
    name = get_exec().kernel.grammar_backend
    eos_token_ids = grammar_stop_token_ids(tokenizer, eos_token_ids)

    # Custom grammar backend has the highest priority
    if name in GRAMMAR_BACKEND_REGISTRY:
        return GRAMMAR_BACKEND_REGISTRY[name](
            server_args, tokenizer, vocab_size, eos_token_ids
        )

    # Default grammar backends
    if name == "outlines":
        from sglang.srt.constrained.outlines_backend import OutlinesGrammarBackend

        grammar_backend = OutlinesGrammarBackend(
            tokenizer,
            whitespace_pattern=get_serving().constrained_json_whitespace_pattern,
        )
    elif name == "xgrammar":
        from sglang.srt.constrained.xgrammar_backend import (
            TokenizerNotSupportedError,
            XGrammarGrammarBackend,
        )

        # Convert Set[int] to List[int] if needed
        eos_list = list(eos_token_ids) if eos_token_ids else None

        try:
            grammar_backend = XGrammarGrammarBackend(
                tokenizer,
                vocab_size=vocab_size,
                model_eos_token_ids=eos_list,
                any_whitespace=not get_serving().constrained_json_disable_any_whitespace,
                max_whitespace_cnt=get_serving().constrained_json_max_whitespace_cnt,
            )
        except TokenizerNotSupportedError as e:
            if get_serving().enable_strict_thinking:
                raise ValueError(
                    f"--enable-strict-thinking requires a grammar backend with "
                    f"token filtering support, but XGrammar failed to initialize: "
                    f"{e}. Cannot fall back to grammar_backend='none' with strict "
                    f"thinking enabled."
                ) from e
            logger.warning(
                f"Grammar backend disabled because tokenizer is not supported by XGrammar: {e}. "
                "Falling back to grammar_backend='none'. "
                "Structured outputs (JSON schema, regex, EBNF) will not be available."
            )
            get_context().override("grammar.import_fallback", grammar_backend="none")
            return None
    elif name == "llguidance":
        from sglang.srt.constrained.llguidance_backend import GuidanceBackend

        grammar_backend = GuidanceBackend(
            tokenizer=tokenizer,
            any_whitespace=not get_serving().constrained_json_disable_any_whitespace,
            whitespace_pattern=get_serving().constrained_json_whitespace_pattern,
            n_vocab=vocab_size,
            eos_token_ids=eos_token_ids,
        )
    elif name == "none":
        if get_serving().enable_strict_thinking:
            raise ValueError(
                "--enable-strict-thinking requires a grammar backend that supports "
                "token filtering, but grammar_backend='none' was specified. Use "
                "--grammar-backend xgrammar or another backend that supports token "
                "filtering."
            )
        return None
    else:
        raise ValueError(f"Invalid grammar backend: {name}")

    if get_serving().reasoning_parser and think_end_ids:
        from sglang.srt.constrained.reasoner_grammar_backend import (
            ReasonerGrammarBackend,
        )

        reasoning_parser = ReasoningParser(
            model_type=get_serving().reasoning_parser,
            stream_reasoning=False,
            tokenizer=tokenizer,
        )

        grammar_backend = ReasonerGrammarBackend(
            grammar_backend,
            reasoning_parser,
            tokenizer,
            enable_strict_thinking=get_serving().enable_strict_thinking,
        )

    return grammar_backend
