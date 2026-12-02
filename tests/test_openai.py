"""Manual OpenAIHelper/NVIDIA NIM smoke test. Run: python tests/test_openai.py

Not collected as a pytest test so an ordinary unit-test run never calls the API.
"""
from backend.openai_helper import OpenAIHelper


def run_nvidia_connection_smoke_test():
    helper = OpenAIHelper()
    if not helper.test_connection():
        raise RuntimeError("NVIDIA NIM connection check failed")
    response = helper.get_completion("Reply with just: Yes")
    print("NVIDIA NIM response:", response)


if __name__ == "__main__":
    run_nvidia_connection_smoke_test()
