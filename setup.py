from setuptools import setup, find_packages

setup(
    name="memorylm",
    version="0.1.0",
    description="A transformer language model with Persistent Neural Memory",
    author="MemoryLM Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
    ],
    entry_points={
        "console_scripts": [
            "memorylm-chat=memorylm.chat:main",
        ],
    },
)
