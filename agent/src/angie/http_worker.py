"""Disposable HTTP transport. Parent owns the hard deadline and reaps this process."""
import json
import sys
from urllib import request, error


def main():
    spec = json.load(sys.stdin)
    payload = spec.get("payload")
    req = request.Request(spec["url"],
                          data=None if payload is None else json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=spec["timeout"]) as response:
            result = {"data": json.load(response)}
    except error.HTTPError as exc:
        result = {"http_error": exc.code, "reason": str(exc.reason),
                  "body": exc.read(2048).decode("utf-8", errors="replace")}
    except (OSError, error.URLError) as exc:
        result = {"failure": "connection_error", "message": str(exc)}
    except (ValueError, TypeError) as exc:
        result = {"failure": "malformed_response", "message": str(exc)}
    json.dump(result, sys.stdout)


if __name__ == "__main__":
    main()
