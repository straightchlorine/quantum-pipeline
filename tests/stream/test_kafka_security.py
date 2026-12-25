"""The security settings handed to the Kafka client."""

import pytest
from kafka import KafkaProducer

from quantum_pipeline.configs.module.producer import ProducerConfig
from quantum_pipeline.stream.kafka_security import KafkaSecurity

CERTS = {'ssl_dir': 'certs', 'ssl_password': 'secret', 'ssl_ciphers': 'HIGH'}
CERT_OPTIONS = {
    'ssl_cafile': 'certs/ca.crt',
    'ssl_certfile': 'certs/client.crt',
    'ssl_keyfile': 'certs/client.key',
    'ssl_password': 'secret',
    'ssl_ciphers': 'HIGH',
    'ssl_check_hostname': True,
}


def _options(**security):
    config = ProducerConfig.from_dict({'security': security})
    options = KafkaSecurity(config).build_security_config()

    # the client refuses a name it does not know, but only once it connects
    assert options.keys() <= KafkaProducer.DEFAULT_CONFIG.keys()
    return options


def test_nothing_is_set_for_a_plain_connection():
    assert _options(cert_config=CERTS) == {}


def test_ssl():
    assert _options(ssl=True, cert_config=CERTS) == {**CERT_OPTIONS, 'security_protocol': 'SSL'}


def test_files_without_a_folder_are_used_as_they_are():
    files = {'ssl_cafile': 'a/ca.pem', 'ssl_certfile': '/b/c.pem', 'ssl_crlfile': 'r.pem'}

    options = _options(ssl=True, cert_config={'ssl_dir': '', 'ssl_keyfile': '', **files})

    assert {name: options.get(name) for name in files} == files
    assert 'ssl_keyfile' not in options


@pytest.mark.parametrize('mechanism', ['PLAIN', 'SCRAM-SHA-256', 'SCRAM-SHA-512'])
def test_password_login(mechanism):
    login = {'sasl_plain_username': 'user', 'sasl_plain_password': 'pass'}

    options = _options(
        ssl=True,
        sasl_ssl=True,
        cert_config=CERTS,
        sasl_opts={'sasl_mechanism': mechanism, 'sasl_kerberos_domain_name': 'unused', **login},
    )

    assert options == {
        **CERT_OPTIONS,
        **login,
        'security_protocol': 'SASL_SSL',
        'sasl_mechanism': mechanism,
    }


@pytest.mark.parametrize(
    ('domain', 'expected'),
    [
        (None, {'sasl_kerberos_service_name': 'kafka'}),
        (
            'example.com',
            {
                'sasl_kerberos_service_name': 'kafka',
                'sasl_kerberos_domain_name': 'example.com',
            },
        ),
    ],
)
def test_kerberos(domain, expected):
    options = _options(
        sasl_ssl=True,
        sasl_opts={
            'sasl_mechanism': 'GSSAPI',
            'sasl_kerberos_service_name': 'kafka',
            'sasl_kerberos_domain_name': domain,
        },
    )

    assert {k: v for k, v in options.items() if 'kerberos' in k} == expected
    assert (options['security_protocol'], options['sasl_mechanism']) == ('SASL_SSL', 'GSSAPI')


@pytest.mark.parametrize(
    ('sasl_opts', 'message'),
    [
        ({}, 'SASL mechanism is required'),
        ({'sasl_mechanism': 'PLAIN', 'sasl_plain_username': 'u'}, 'required for PLAIN'),
        ({'sasl_mechanism': 'PLAIN', 'sasl_plain_password': 'p'}, 'required for PLAIN'),
    ],
)
def test_incomplete_login_is_an_error(sasl_opts, message):
    """A --load file skips the checks of the command line."""
    with pytest.raises(ValueError, match=message):
        _options(sasl_ssl=True, sasl_opts=sasl_opts)
