"""The config dataclasses: what a dictionary with missing keys becomes, and the way back."""

from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.configs.module.producer import ProducerConfig
from quantum_pipeline.configs.module.security import CertConfig, SaslSslOpts, SecurityConfig

SECURITY = SecurityConfig(
    ssl=True,
    sasl_ssl=True,
    ssl_check_hostname=False,
    cert_config=CertConfig('dir', 'ca', 'cert', 'key', 'secret', 'crl', 'HIGH'),
    sasl_opts=SaslSslOpts('PLAIN', 'user', 'pass', 'kafka', 'example.com'),
)


def test_no_field_is_lost_on_the_way_through_a_dictionary():
    backend = BackendConfig(
        local=False,
        gpu=True,
        optimization_level=0,
        min_num_qubits=5,
        filters=None,
        simulation_method='automatic',
        gpu_opts={'device': 'GPU'},
        noise='ibm_brisbane',
    )
    producer = ProducerConfig('b:9092', 'topic', SECURITY, 4, 1, 2, '0', 11, 100, 200)

    assert BackendConfig.from_dict(backend.to_dict()) == backend
    assert ProducerConfig.from_dict(producer.to_dict()) == producer


def test_missing_backend_fields_stay_unset():
    """None means "not asked for"; the analytic path for example needs local to be True."""
    assert set(BackendConfig.from_dict({}).to_dict().values()) == {None}


def test_missing_producer_fields_get_the_defaults():
    config, defaults = ProducerConfig.from_dict({}), DEFAULTS['kafka']

    assert (config.servers, config.topic) == ('localhost:9092', 'experiment.vqe')
    assert (config.retries, config.retry_delay, config.kafka_retries) == (3, 2, 0)
    assert (config.acks, config.timeout) == ('all', 10)
    assert config.max_request_size == defaults['max_request_size']
    assert config.buffer_memory == defaults['buffer_memory']


def test_missing_security_fields_are_safe():
    """Encryption is off by default, but whoever turns it on gets the host name checked."""
    config = SecurityConfig.from_dict({})

    assert (config.ssl, config.sasl_ssl) == (False, False)
    assert config.ssl_check_hostname is True
    certs = config.cert_config
    assert (certs.ssl_cafile, certs.ssl_certfile) == ('ca.crt', 'client.crt')
    assert (certs.ssl_keyfile, certs.ssl_password) == ('client.key', None)


def test_default_security_is_off():
    config = SecurityConfig.get_default()

    assert (config.ssl, config.sasl_ssl, config.ssl_check_hostname) == (False, False, True)
