"""Tests for the PDF report: what goes into it, and what ends up on the pages."""

from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import Paragraph, Spacer, Table

from quantum_pipeline.configs import settings
from quantum_pipeline.report.configuration import ReportConfiguration
from quantum_pipeline.report.content_builder import ReportContentBuilder
from quantum_pipeline.report.report_generator import ReportGenerator
from quantum_pipeline.structures.vqe_observation import VQEProcess


@pytest.fixture
def gen_dir(tmp_path, monkeypatch):
    """Reports and plots go to a temporary folder."""
    monkeypatch.setattr(settings, 'GEN_DIR', tmp_path)
    for name in (
        'MOLECULE_PLOT_DIR',
        'OPERATOR_COEFFS_PLOT_DIR',
        'OPERATOR_CPLX_COEFFS_PLOT_DIR',
        'ENERGY_CONVERGENCE_PLOT_DIR',
    ):
        monkeypatch.setattr(settings, name, tmp_path / name)

    yield tmp_path
    plt.close('all')


@pytest.fixture
def plot(tmp_path):
    path = tmp_path / 'plot.png'
    plt.imsave(path, np.zeros((4, 4)))
    return path


class TestContent:
    def test_items_keep_the_order_they_were_added_in(self):
        report = ReportGenerator()

        report.add_header('First')
        report.add_insight('Second', 'Third')
        report.new_page()
        report.add_header('Fourth')

        content = report.content_builder.get_content()
        texts = [item.text for item in content if isinstance(item, Paragraph)]
        assert texts == ['First', 'Second', 'Third', 'Fourth']
        assert content[-2] == ('new_page',)

    def test_titles_and_text_have_their_own_style(self):
        builder = ReportContentBuilder()

        builder.add_insight('Title', 'Text')

        title, _, text, _ = builder.get_content()
        assert (title.style.name, text.style.name) == ('CustomHeading', 'BodyText')

    def test_metrics_become_a_table_of_text(self):
        report = ReportGenerator()

        report.add_metrics({'Energy': -1.137, 'Steps': 20, 'nit': None})

        table, spacer = report.content_builder.get_content()
        header, *rows = table._cellvalues
        assert header == ['Metric', 'Value']
        assert [(name, value.text) for name, value in rows] == [
            ('Energy', '-1.137'),
            ('Steps', '20'),
            ('nit', 'None'),
        ]
        assert isinstance(spacer, Spacer)

    def test_table_has_the_configured_look(self):
        report = ReportGenerator()

        report.add_metrics({'a': 1})

        header, value = (row[0] for row in report.content_builder.get_content()[0]._cellStyles)
        assert (header.fontname, value.fontname) == ('Helvetica-Bold', 'Helvetica')

    def test_table_takes_custom_widths(self):
        report = ReportGenerator()

        report.add_table([['a', 'b', 'c']], col_widths=[10, 20, 30])

        assert report.content_builder.get_content()[0]._argW == [10, 20, 30]

    def test_missing_plot_file_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match=r'missing\.png'):
            ReportContentBuilder().append_plot_path(tmp_path / 'missing.png', (1, 1))

    def test_every_plot_is_drawn_and_has_its_configured_size(self, gen_dir):
        report = ReportGenerator()
        operator = [('ZZ', 0.5 + 0.1j)]
        run = [VQEProcess(iteration=1, parameters=np.zeros(1), result=-1.0, std=0.0)]

        report.add_molecule_plot(
            MoleculeInfo(symbols=['H', 'H'], coords=[(0, 0, 0), (0, 0, 0.74)], masses=[1.0, 1.0])
        )
        report.add_convergence_plot(run, ['H', 'H'])
        report.add_operator_coefficients_plot(operator, ['H', 'H'])
        report.add_complex_operator_coefficients_plot(operator, ['H', 'H'])

        folders = (
            'MOLECULE_PLOT_DIR',
            'ENERGY_CONVERGENCE_PLOT_DIR',
            'OPERATOR_COEFFS_PLOT_DIR',
            'OPERATOR_CPLX_COEFFS_PLOT_DIR',
        )
        content = report.content_builder.get_content()
        for (_, image, _), folder in zip(content, folders, strict=True):
            (saved,) = (gen_dir / folder).iterdir()
            assert image.getSize() == ImageReader(saved).getSize()

        config = ReportConfiguration()
        assert [size for *_, size in content] == [
            config.molecule_size,
            config.convergence_size,
            config.op_coeff_size,
            config.complex_op_coeff_size,
        ]


class TestPDF:
    def test_report_is_written_page_by_page(self, gen_dir, pdf_pages):
        report = ReportGenerator(report_name='run.pdf')
        report.add_insight('Energy analysis', 'Results')
        report.add_metrics({'Steps': 20})
        report.new_page()
        report.add_header('Operators')

        report.generate_report()

        first, second = pdf_pages(gen_dir / 'run.pdf')
        assert first.text == 'Energy analysis Results Metric Value Steps 20'
        assert second.text == 'Operators'

    def test_default_name(self, gen_dir):
        report = ReportGenerator()
        report.add_header('Title')

        report.generate_report()

        assert (gen_dir / 'quantum_report.pdf').exists()

    @pytest.mark.parametrize(('n_plots', 'pages'), [(1, 1), (2, 2), (3, 3)])
    def test_plot_that_does_not_fit_starts_a_page(self, gen_dir, pdf_pages, plot, n_plots, pages):
        report = ReportGenerator(report_name='plots.pdf')
        for _ in range(n_plots):
            report.content_builder.append_plot_path(plot, (500, 400))

        report.generate_report()

        drawn = pdf_pages(gen_dir / 'plots.pdf')
        assert [len(page.images) for page in drawn] == [1] * pages

    def test_plots_are_centred_between_the_edges_and_below_each_other(
        self, gen_dir, pdf_pages, plot
    ):
        config = ReportConfiguration()
        sizes = [config.op_coeff_size, config.complex_op_coeff_size, config.convergence_size]
        report = ReportGenerator(report_name='plots.pdf')
        for size in sizes:
            report.content_builder.append_plot_path(plot, size)

        report.generate_report()

        # Letter is 612 x 792; the third one no longer fits above the margin of 50
        first, second = pdf_pages(gen_dir / 'plots.pdf')
        assert first.images == [(98.5, 498, 415, 244), (96, 188, 420, 300)]
        assert second.images == [(6, 382, 600, 360)]

    def test_table_that_does_not_fit_starts_a_page(self, gen_dir, pdf_pages, plot):
        """The metrics table used to run off the page below the molecule plot."""
        report = ReportGenerator(report_name='table.pdf')
        report.content_builder.append_plot_path(plot, (500, 400))
        report.add_metrics({f'metric {i}': i for i in range(20)})
        report.content_builder.append_plot_path(plot, (100, 100))
        table_height = report.content_builder.get_content()[1].wrap(0, 0)[1]

        report.generate_report()

        first, second = pdf_pages(gen_dir / 'table.pdf')
        assert (len(first.images), first.text) == (1, '')
        assert second.text.startswith('Metric Value metric 0 0')
        assert second.text.endswith('metric 19 19')
        # the table starts at the top margin; 40 points of space follow it
        ((_, bottom, _, _),) = second.images
        assert bottom == pytest.approx(792 - 50 - table_height - 40 - 100, abs=0.01)

    def test_new_page_starts_at_the_top_margin(self, gen_dir, pdf_pages, plot):
        report = ReportGenerator(report_name='new.pdf')
        report.new_page()
        report.content_builder.append_plot_path(plot, (100, 100))

        report.generate_report()

        assert pdf_pages(gen_dir / 'new.pdf')[1].images == [(256, 792 - 50 - 100, 100, 100)]

    def test_long_values_stay_inside_the_table(self):
        message = ' '.join(['CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH'] * 3)
        report = ReportGenerator()

        report.add_metrics({'Energy offset (nuclear repulsion + frozen core)': message})

        table = report.content_builder.get_content()[0]
        name, value = table._cellvalues[1]
        name_width, value_width = table._argW
        assert stringWidth(name, 'Helvetica', 10) < name_width
        # the text is kept as it is and broken into lines that fit
        assert value.getPlainText() == message
        assert value.wrap(value_width - 12, 1000)[0] <= value_width
        assert len(value.blPara.lines) > 1

    def test_molecules_with_the_same_atoms_keep_their_own_picture(self, gen_dir):
        """Both plots are saved under one name; each page has to show the one drawn for it."""
        report = ReportGenerator(report_name='two.pdf')
        for distance in (0.74, 3.0):
            report.add_molecule_plot(
                MoleculeInfo(
                    symbols=['H', 'H'], coords=[(0, 0, 0), (0, 0, distance)], masses=[1.0, 1.0]
                )
            )

        first, second = (image for _, image, _ in report.content_builder.get_content())

        assert len(list((gen_dir / 'MOLECULE_PLOT_DIR').iterdir())) == 1
        assert first.getRGBData() != second.getRGBData()

    def test_items_are_stacked_from_the_top_margin(self, gen_dir):
        """Each item starts below the one before; nothing is drawn over something else."""
        report = ReportGenerator()
        report.add_insight('Title', 'Text')
        report.add_metrics({'a': 1})
        drawn = []

        def record(self, _canvas, x, y, *_args, **_kwargs):
            drawn.append((x, y, self.height if not isinstance(self, Table) else self._height))

        with (
            patch.object(Paragraph, 'drawOn', record),
            patch.object(Spacer, 'drawOn', record),
            patch.object(Table, 'drawOn', record),
        ):
            report.generate_report()

        config = ReportConfiguration()
        tops = [y + height for _, y, height in drawn]
        assert tops[0] == pytest.approx(config.page_size[1] - config.margin)
        assert drawn[0][0] == config.margin
        for (_, y, _), next_top in zip(drawn, tops[1:], strict=False):
            assert next_top <= y + 1e-6

    def test_custom_config_reaches_the_pages(self, gen_dir):
        config = ReportConfiguration()
        config.page_size = (300, 400)
        report = ReportGenerator(report_name='small.pdf', config=config)
        report.add_header('Title')

        report.generate_report()

        assert b'/MediaBox [ 0 0 300 400 ]' in (gen_dir / 'small.pdf').read_bytes()

    def test_failure_is_logged_and_raised(self, gen_dir, caplog):
        report = ReportGenerator()

        with (
            patch.object(report.pdf_renderer, 'render', side_effect=OSError('disk full')),
            pytest.raises(OSError, match='disk full'),
        ):
            report.generate_report()

        assert 'Report generation failed: disk full' in caplog.text
