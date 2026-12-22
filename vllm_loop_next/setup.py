from setuptools import find_packages, setup

setup(
    name="dsv41-loop",
    version="0.1.0",
    description="Recurrent-depth loop, Phase-Gate, Halting-Head & LoopCD-Hidden plugin for DeepSeek-V4.1 in vLLM",
    python_requires=">=3.10",
    packages=find_packages(include=["dsv41_loop*"]),
    entry_points={
        "vllm.general_plugins": [
            "dsv41_loop = dsv41_loop.plugin:register",
        ],
    },
)
