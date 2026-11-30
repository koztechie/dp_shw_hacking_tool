"""SSRF-валідація URL: розширений набір (етап 11 PLAN_64).

Базові випадки (https/IDN/чужі домени) уже покриті в
`tests/unit/test_predictor.py::TestURLValidation`. Тут — ті гілки, які раніше
не перевірялись зовсім, і саме критичні для безпеки:

  * DNS rebinding (домен резолвиться в приватну мережу);
  * обхід через шлях (`..`, `//`);
  * перевищення лімітів довжини;
  * небезпечні символи;
  * збій DNS.

Весь DNS замоканий `monkeypatch` — тести детерміновані й не ходять у мережу.
"""
import socket

import pytest

from src.api.routes_analyze import is_safe_devpost_url

# Публічна IP-адреса (TEST-NET-1, за RFC 5737) — «нормальний» резолв
PUBLIC_IP = "93.184.216.34"
PRIVATE_IPS = ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1"]


def _fake_dns(ip: str):
    """Підроблений getaddrinfo: домен завжди резолвиться в `ip`."""

    def _impl(host, port=None, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 80))]

    return _impl


# ── DNS rebinding: найважливіша непокрита гілка ─────────────────────────


@pytest.mark.parametrize("ip", PRIVATE_IPS)
def test_dns_rebinding_to_private_ip_blocked(monkeypatch, ip):
    """Домен дозволений, але резолвиться в приватну/loopback мережу -> блок."""
    monkeypatch.setattr(socket, "getaddrinfo", _fake_dns(ip))
    assert is_safe_devpost_url("https://devpost.com/hackathon") is False


def test_dns_rebinding_to_public_ip_allowed(monkeypatch):
    """Той самий домен з публічним IP -> дозволений (інакше всі були б заблоковані)."""
    monkeypatch.setattr(socket, "getaddrinfo", _fake_dns(PUBLIC_IP))
    assert is_safe_devpost_url("https://devpost.com/hackathon") is True


def test_dns_failure_blocks_url(monkeypatch):
    """Збій DNS (gaierror) -> False, а не «пропустити спробуймо»."""
    def _boom(*args, **kwargs):
        raise socket.gaierror("name resolution failed")

    monkeypatch.setattr(socket, "getaddrinfo", _boom)
    assert is_safe_devpost_url("https://devpost.com/") is False


# ── Обхід через шлях ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "https://devpost.com/../etc/passwd",
        "https://devpost.com/..%2fetc",
        "https://devpost.com//evil.example/path",
        "https://devpost.com/hack//admin",
    ],
)
def test_path_traversal_and_double_slash_blocked(url):
    assert is_safe_devpost_url(url) is False


# ── Ліміти довжини ─────────────────────────────────────────────────────


def test_oversized_url_blocked():
    """URL довше 2048 символів -> False (ще до DNS)."""
    url = "https://devpost.com/" + "a" * 2100
    assert len(url) > 2048
    assert is_safe_devpost_url(url) is False


def test_oversized_query_blocked(monkeypatch):
    """Query довше 1024 символів -> False."""
    monkeypatch.setattr(socket, "getaddrinfo", _fake_dns(PUBLIC_IP))
    url = "https://devpost.com/page?" + "q=" + "b" * 1100
    assert is_safe_devpost_url(url) is False


# ── Небезпечні символи та схеми ─────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "https://devpost.com/<script>alert(1)</script>",
        'https://devpost.com/?q="onerror',
        "https://devpost.com/path|id",
        "https://devpost.com/path`id`",
    ],
)
def test_dangerous_characters_blocked(url):
    assert is_safe_devpost_url(url) is False


@pytest.mark.parametrize("scheme", ["ftp://", "file://", "http://", "javascript:", "gopher://"])
def test_non_https_schemes_blocked(scheme):
    assert is_safe_devpost_url(f"{scheme}devpost.com/") is False


def test_empty_and_garbage_input_blocked():
    """Винятки не мають пробивати гард: функція повертає False, а не кидає."""
    for bad in ("", None, "not a url", "https://", "://" * 50):
        assert is_safe_devpost_url(bad) is False
