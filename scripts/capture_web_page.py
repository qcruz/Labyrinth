"""Host-only capture. Example: python3 -m scripts.capture_web_page 0 https://example.org/"""
import argparse
import http.client
from pathlib import Path
from urllib.parse import urlsplit
from src.tools.web_encoder import capture, LIMIT


def fetch(url):
    # Only the operator supplies URLs. No browser cookies, redirects or subrequests.
    parts = urlsplit(url)
    if parts.scheme != 'https' or not parts.hostname or parts.username is not None or parts.port not in (None,443):
        raise ValueError('Expected an HTTPS page on port 443 without credentials')
    connection = http.client.HTTPSConnection(parts.hostname,timeout=8)
    try:
        path = (parts.path or '/') + ('?' + parts.query if parts.query else '')
        connection.request('GET',path,headers={'Accept':'text/html','Accept-Encoding':'identity'})
        response = connection.getresponse()
        if (response.status != 200 or response.headers.get_content_type() not in ('text/html','application/xhtml+xml')
                or response.getheader('Content-Encoding','identity') != 'identity'):
            raise ValueError('Expected uncompressed HTML with status 200')
        return response.read(LIMIT)
    finally:
        connection.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot',type=int,choices=range(3))
    parser.add_argument('source',help='HTTPS URL or local HTML file')
    args = parser.parse_args()
    if args.source.startswith('https://'):
        raw = fetch(args.source)
    else:
        with Path(args.source).open('rb') as f:
            raw = f.read(LIMIT)
    capture(args.slot,raw)
    print('Captured',len(raw),'bytes in slot',args.slot)
