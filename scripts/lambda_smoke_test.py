"""POST a Function-URL-shaped event to a running Lambda container (or a deployed URL).

python scripts/lambda_smoke_test.py http://localhost:9000/2015-03-31/functions/function/invocations
python scripts/lambda_smoke_test.py https://dxxxx.cloudfront.net --http
"""

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

TEXT = "The acting is superb, but the plot is not very interesting."


def post(url: str, payload: bytes, headers: dict[str, str]) -> dict:
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read())


def via_emulator(url: str) -> dict:
    body = json.dumps({"text": TEXT})
    event = {
        "version": "2.0",
        "routeKey": "$default",
        "rawPath": "/api/predict",
        "rawQueryString": "",
        "headers": {"content-type": "application/json", "host": "localhost"},
        "requestContext": {
            "http": {
                "method": "POST",
                "path": "/api/predict",
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "smoke",
            },
            "requestId": "smoke",
            "routeKey": "$default",
            "stage": "$default",
        },
        "body": body,
        "isBase64Encoded": False,
    }
    response = post(url, json.dumps(event).encode(), {"content-type": "application/json"})
    assert response["statusCode"] == 200, response
    return json.loads(response["body"])


def via_http(base: str) -> dict:
    body = json.dumps({"text": TEXT}).encode()
    return post(
        base.rstrip("/") + "/api/predict",
        body,
        {
            "content-type": "application/json",
            "x-amz-content-sha256": hashlib.sha256(body).hexdigest(),
        },
    )


def main() -> None:
    url, http = sys.argv[1], "--http" in sys.argv
    last: Exception | None = None
    for attempt in range(12):  # first call includes the cold start
        try:
            result = via_http(url) if http else via_emulator(url)
            break
        except (urllib.error.URLError, ConnectionError, AssertionError) as e:
            last = e
            time.sleep(5 + attempt * 2)
    else:
        raise SystemExit(f"smoke test failed: {last}")
    assert result["parser"] == "stanza", result["parser"]
    assert len(result["probabilities"]) == 5
    assert result["tree"]["text"].startswith("The acting is superb")
    print(f"ok: {result['label_name']} {result['probabilities']}")


if __name__ == "__main__":
    main()
