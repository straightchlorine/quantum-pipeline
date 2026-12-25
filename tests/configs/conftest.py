"""The command line as a user types it: real argv, real parser, in an empty folder."""

import pytest

from quantum_pipeline.configs.parsing.argparser import QuantumPipelineArgParser


@pytest.fixture
def command_line(monkeypatch, tmp_path):
    # the parser creates gen/ and run_configs/ in the current folder
    monkeypatch.chdir(tmp_path)

    def parser(*flags):
        monkeypatch.setattr('sys.argv', ['quantum-pipeline', '--file', 'molecules.json', *flags])
        return QuantumPipelineArgParser()

    return parser


@pytest.fixture
def parse(command_line):
    """The arguments after the checks across flags."""
    return lambda *flags: command_line(*flags).parse_args()


@pytest.fixture
def config(command_line):
    """The dictionary the CLI passes on."""
    return lambda *flags: command_line(*flags).get_config()
