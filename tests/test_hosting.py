import hashlib
import io
from unittest.mock import patch

import pytest

from src.inspectiq.hosting import SecureRedirect, fetch_bundle

URL = "https://huggingface.co/example/private/resolve/main/bundle.pt"


def test_download():
    digest = hashlib.sha256(b"fixture").hexdigest()
    with patch("src.inspectiq.hosting.build_opener") as factory:
        opener = factory.return_value
        opener.open.return_value = io.BytesIO(b"fixture")
        assert fetch_bundle(URL, digest, "test") == b"fixture"
        req = opener.open.call_args.args[0]
        assert req.get_header("Authorization") == "Bearer test"

        def redirect(url):
            return SecureRedirect().redirect_request(req, None, 302, "", {}, url)

        assert redirect(URL).get_header("Authorization") == "Bearer test"
        assert not redirect("https://cdn.example.org/file").has_header("Authorization")
        with pytest.raises(ValueError):
            redirect("http://cdn.example.org/file")
        opener.open.return_value = io.BytesIO(b"changed")
        with pytest.raises(ValueError):
            fetch_bundle(URL, digest)


@pytest.mark.parametrize(
    "url",
    [
        "http://huggingface.co/x",
        "https://huggingface.co.evil.example/x",
        "https://huggingface.co@evil.example/x",
    ],
)
def test_never_send_token_elsewhere(url):
    with pytest.raises(ValueError):
        fetch_bundle(url, "", "test")
