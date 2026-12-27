"""One local Spark session for all tests that need it, and the import path of the Spark jobs."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# `common` is in docker/airflow and the jobs are in scripts/, as in the Airflow container
AIRFLOW = Path(__file__).parents[2] / 'docker' / 'airflow'
sys.path[:0] = [str(AIRFLOW / 'scripts'), str(AIRFLOW)]


def _java_version() -> int:
    java = shutil.which('java')
    if java is None:
        return 0
    text = subprocess.run([java, '-version'], capture_output=True, text=True).stderr  # noqa: S603
    major = re.search(r'version "(\d+)', text)
    return int(major[1]) if major else 0


@pytest.fixture(scope='session')
def spark():
    if _java_version() < 17:
        pytest.skip('Spark needs Java 17 or newer')
    from pyspark.sql import SparkSession

    os.environ.setdefault('PYSPARK_PYTHON', sys.executable)

    session = (
        SparkSession.builder.master('local[1]')
        .appName('quantum-pipeline-tests')
        .config('spark.sql.shuffle.partitions', '2')
        .config('spark.ui.enabled', 'false')
        .getOrCreate()
    )
    session.sparkContext.setLogLevel('ERROR')
    yield session
    session.stop()
