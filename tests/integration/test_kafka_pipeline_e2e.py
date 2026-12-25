"""Results sent through a real Kafka broker and Schema Registry, and read by another client."""

import json
from contextlib import closing
from dataclasses import replace
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import pytest
import requests
from kafka import KafkaConsumer

from quantum_pipeline.stream.kafka_interface import VQEKafkaProducer
from quantum_pipeline.stream.serialization.interfaces.vqe import VQEDecoratedResultInterface
from quantum_pipeline.utils.schema_registry import SchemaRegistry

pytestmark = [pytest.mark.integration, pytest.mark.timeout(600)]  # the first run pulls the images

OLD_SCHEMA = (Path(__file__).parents[1] / 'data' / 'message_schema_1.4.4.json').read_text()


@pytest.fixture
def new_client(schema_registry_url):
    """Makes a registry client that has nothing cached, like one in another process."""

    def make():
        client = SchemaRegistry()
        client.url = schema_registry_url
        return client

    return make


@pytest.fixture
def producer(producer_config, new_client):
    with (
        patch('quantum_pipeline.stream.kafka_interface.SchemaRegistry', side_effect=new_client),
        VQEKafkaProducer(producer_config) as producer,
    ):
        yield producer


def _register(url, subject, schema):
    response = requests.post(
        f'{url}/subjects/{subject}/versions', json={'schema': schema}, timeout=10
    )
    response.raise_for_status()
    return response.json()['id']


def test_results_arrive_in_order_and_complete(
    producer, producer_config, new_client, decorated_result
):
    sent = [decorated_result, replace(decorated_result, molecule_id=4, basis_set='cc-pvdz')]
    for result in sent:
        producer.send_result(result)

    consumer = KafkaConsumer(
        producer_config.topic,
        bootstrap_servers=producer_config.servers,
        auto_offset_reset='earliest',
        consumer_timeout_ms=20_000,
    )
    with closing(consumer):
        messages = [message.value for message in islice(consumer, 2)]

    reader = VQEDecoratedResultInterface(new_client())
    received = [reader.from_avro_bytes(message) for message in messages]

    assert [(r.molecule_id, r.basis_set) for r in received] == [(3, 'sto3g'), (4, 'cc-pvdz')]
    assert [reader.serialize(r)['vqe_result']['minimum'] for r in received] == [-0.71, -0.71]
    assert received[0].performance_end == decorated_result.performance_end


def test_registered_schema_can_be_fetched_by_name_and_by_id(new_client):
    interface = VQEDecoratedResultInterface(new_client())
    schema = interface.schema  # reading it registers it
    schema_id = interface.registry.cache['experiment.vqe'].id

    assert json.loads(new_client().get_schema('experiment.vqe')) == schema
    assert json.loads(new_client().fetch_schema_by_id(schema_id)) == schema


def test_unknown_names_and_ids_are_errors(new_client):
    with pytest.raises(KeyError, match='no-such-schema'):
        new_client().get_schema('no-such-schema')
    with pytest.raises(requests.HTTPError, match='404'):
        new_client().fetch_schema_by_id(99_999)


def test_registry_accepts_the_schema_as_successor_of_an_old_one(new_client, schema_registry_url):
    """It refuses a new field without a default, and then no result can be sent at all."""
    _register(schema_registry_url, 'upgrade-value', OLD_SCHEMA)
    schema = json.dumps(VQEDecoratedResultInterface(new_client()).schema)

    assert _register(schema_registry_url, 'upgrade-value', schema)
