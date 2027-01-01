"""Bounded, in-memory retrieval for private inference."""

import hashlib
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

LIMIT = 32 * 1024**2


def validate(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("HTTPS required")
    return parsed.netloc == "huggingface.co"


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        on_hub = validate(newurl)
        redirect = super().redirect_request(req, fp, code, msg, headers, newurl)
        # Hub may redirect to its own cache or a signed CDN URL.
        auth = req.get_header("Authorization")
        if redirect and on_hub and auth and validate(req.full_url):
            redirect.add_unredirected_header("Authorization", auth)
        return redirect


def fetch_bundle(url, expected, token=None):
    hub = validate(url)
    if token and not hub:
        raise ValueError("Bundle token requires huggingface.co")
    request = Request(url)
    if token:
        request.add_unredirected_header("Authorization", "Bearer " + token)
    with build_opener(SecureRedirect()).open(request, timeout=25) as response:
        blob = response.read(LIMIT + 1)
    if len(blob) > LIMIT or hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError("Bundle integrity failure")
    return blob
