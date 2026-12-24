"""Single-user offline document QA. The former interface is in run_legacy.py."""

import argparse

import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    uvicorn.run("offline.server:app", host="127.0.0.1", port=parser.parse_args().port)
