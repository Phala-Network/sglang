import pytest
from k3_serving import make_chat

from sglang.srt.runtime_context import reset_context


@pytest.fixture
def chat():
    yield make_chat()
    reset_context()
