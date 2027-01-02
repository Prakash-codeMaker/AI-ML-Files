"""Start the local SOVEREIGN ASR API."""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the local SOVEREIGN ASR HTTP API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--decoder", choices=("ctc", "rnnt"), default="ctc")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    try:
        import uvicorn
        from .api import create_app
        from .engine import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
    except ImportError as exc:
        print(
            'API dependencies missing. Install with: pip install -e ".[api]"',
            file=sys.stderr,
        )
        return 1

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            "WARNING: binding beyond localhost exposes a transcription service to "
            "your network. Use a firewall and add authentication before doing this.",
            file=sys.stderr,
        )

    app = create_app(
        model_id=args.model_id or DEFAULT_MODEL_ID,
        revision=args.revision or DEFAULT_MODEL_REVISION,
        device=args.device,
        decoder=args.decoder,
    )
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
