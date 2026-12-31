from prefect import flow, task


@task(retries=2, retry_delay_seconds=30)
def run(module: str):
    import subprocess
    subprocess.run(["python", "-m", module], check=True)


@flow
def ingestion_flow():
    for step in ["collect", "parse", "chunk", "validate"]:
        run(f"researchagent.ingestion.{step}")


if __name__ == "__main__":
    ingestion_flow()
