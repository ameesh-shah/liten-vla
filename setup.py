from setuptools import setup, find_packages

setup(
    name="liten",
    version="0.1.0",
    description="Learning from Inference-Time Execution.",
    packages=find_packages(),
    license="MIT",
    install_requires=[
        "numpy==1.24.3",
        "openai",
        "pillow",  # For image processing
        "opencv-python",
        "tqdm",  # For progress bars
        "pydantic",  # For data validation
        # Add any other dependencies here
        "typer",
    ],
)
