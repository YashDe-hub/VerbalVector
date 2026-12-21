"""Guards the zero-network rule: pyproject's pytest addopts must keep sockets disabled."""

import socket

import pytest
from pytest_socket import SocketBlockedError


# pytest-socket warns each time it blocks; here the block is the expected outcome.
@pytest.mark.filterwarnings("ignore:A test tried to use socket.socket")
def test_inet_sockets_are_blocked() -> None:
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
