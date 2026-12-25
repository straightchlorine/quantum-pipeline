"""The Kafka producer: what the client is given, the retries and the errors.

Only the client of kafka-python and the calls to the registry are replaced.
"""

from unittest.mock import Mock, call, create_autospec, patch

import pytest
from kafka import KafkaProducer
from kafka.errors import KafkaError, NoBrokersAvailable

from quantum_pipeline.configs.module.producer import ProducerConfig
from quantum_pipeline.stream.kafka_interface import KafkaProducerError, VQEKafkaProducer

MODULE = 'quantum_pipeline.stream.kafka_interface'
OK = Mock(name='sent')
LOST = Mock(name='lost', get=Mock(side_effect=KafkaError('broker gone')))


@pytest.fixture(autouse=True)
def client_class():
    with patch(f'{MODULE}.KafkaProducer') as mock:
        mock.return_value = create_autospec(KafkaProducer, instance=True)
        yield mock


@pytest.fixture(autouse=True)
def sleep():
    with patch(f'{MODULE}.sleep') as mock:
        yield mock


@pytest.fixture
def config():
    return ProducerConfig.from_dict({'topic': 'results', 'retries': 3, 'retry_delay': 7})


@pytest.fixture
def producer(config, registry):
    with patch(f'{MODULE}.SchemaRegistry', return_value=registry):
        return VQEKafkaProducer(config)


@pytest.fixture
def client(producer):
    producer.producer.send.return_value = OK
    return producer.producer


class TestConnection:
    def test_client_gets_the_settings(self, client_class):
        settings = {
            'servers': 'kafka:9092',
            'kafka_retries': 4,
            'acks': '1',
            'max_request_size': 4096,
            'buffer_memory': 8192,
        }

        VQEKafkaProducer(ProducerConfig.from_dict(settings))

        given = client_class.call_args.kwargs
        assert given.keys() <= KafkaProducer.DEFAULT_CONFIG.keys()
        assert given.pop('value_serializer')(b'bytes') == b'bytes'
        assert given == {
            'bootstrap_servers': 'kafka:9092',
            'retries': 4,
            'acks': '1',
            'max_request_size': 4096,
            'buffer_memory': 8192,
        }

    def test_client_gets_the_security_options(self, client_class):
        security = {'ssl': True, 'cert_config': {'ssl_dir': 'certs'}}

        VQEKafkaProducer(ProducerConfig.from_dict({'security': security}))

        given = client_class.call_args.kwargs
        assert (given['security_protocol'], given['ssl_cafile']) == ('SSL', 'certs/ca.crt')

    def test_default_limits_let_a_long_run_through(self):
        """A converged run is tens of MB; the client refuses it if either limit is too low."""
        config = ProducerConfig.from_dict({})

        assert config.max_request_size > KafkaProducer.DEFAULT_CONFIG['max_request_size']
        assert config.buffer_memory > KafkaProducer.DEFAULT_CONFIG['buffer_memory']
        assert config.buffer_memory >= config.max_request_size

    @pytest.mark.parametrize(
        ('error', 'message'),
        [(NoBrokersAvailable(), 'No brokers available'), (OSError('no route'), 'no route')],
    )
    def test_client_that_cannot_start_is_an_error(self, client_class, config, error, message):
        client_class.side_effect = error

        with pytest.raises(KafkaProducerError, match=message):
            VQEKafkaProducer(config)

    def test_incomplete_login_is_an_error(self, client_class):
        config = ProducerConfig.from_dict({'security': {'sasl_ssl': True}})

        with pytest.raises(KafkaProducerError, match='SASL mechanism is required'):
            VQEKafkaProducer(config)

        client_class.assert_not_called()


class TestSendResult:
    def test_result_is_sent_and_flushed(self, producer, client, decorated_result):
        producer.send_result(decorated_result)

        (topic, message), _ = client.send.call_args
        assert topic == 'results'
        assert producer.serializer.from_avro_bytes(message).molecule_id == 3
        OK.get.assert_called_with(timeout=10)
        assert [name for name, _, _ in client.mock_calls if '.' not in name] == ['send', 'flush']

    def test_lost_message_is_sent_again(self, producer, client, sleep, decorated_result):
        client.send.side_effect = [LOST, LOST, OK]

        producer.send_result(decorated_result)

        assert client.send.call_count == 3
        assert len({args for args, _ in client.send.call_args_list}) == 1
        assert sleep.call_args_list == [call(7), call(7)]

    def test_gives_up_after_the_last_try(self, producer, client, sleep, decorated_result):
        client.send.return_value = LOST

        with pytest.raises(KafkaProducerError, match=r'Failed after 3 retries: .*broker gone'):
            producer.send_result(decorated_result)

        assert (client.send.call_count, sleep.call_count) == (3, 2)
        client.flush.assert_not_called()

    def test_other_errors_are_not_tried_again(self, producer, client, decorated_result):
        client.send.side_effect = TypeError('not bytes')

        with pytest.raises(KafkaProducerError, match='not bytes'):
            producer.send_result(decorated_result)

        client.send.assert_called_once()

    def test_failed_flush_is_an_error(self, producer, client, decorated_result):
        client.flush.side_effect = KafkaError('timed out')

        with pytest.raises(KafkaProducerError, match='timed out'):
            producer.send_result(decorated_result)

    def test_nothing_is_sent_without_the_registry(
        self, producer, client, registry, decorated_result
    ):
        with (
            patch.object(registry, 'publish_schema', return_value=False),
            pytest.raises(KafkaProducerError, match=r'Schema Registry .* is unreachable'),
        ):
            producer.send_result(decorated_result)

        client.send.assert_not_called()

    def test_needs_a_client(self, producer, decorated_result):
        producer.producer = None

        with pytest.raises(KafkaProducerError, match='not initialized'):
            producer.send_result(decorated_result)

        producer.close()  # nothing to close, no error


class TestClose:
    def test_with_block_closes_the_client_also_after_an_error(self, producer, client):
        with pytest.raises(RuntimeError, match='run failed'), producer as entered:
            assert entered is producer
            raise RuntimeError('run failed')

        client.close.assert_called_once_with()

    def test_failed_close_is_an_error(self, producer, client):
        client.close.side_effect = OSError('socket')

        with pytest.raises(KafkaProducerError, match='socket'):
            producer.close()
