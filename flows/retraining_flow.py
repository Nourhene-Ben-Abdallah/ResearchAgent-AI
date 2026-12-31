import subprocess

from prefect import flow


@flow
def retraining_flow():
    subprocess.run(["dvc", "repro"], check=True)


if __name__ == "__main__":
    retraining_flow()
