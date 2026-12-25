"""Tests for the Schema Registry client. Only the HTTP calls are replaced."""

import json
from unittest.mock import Mock, patch

import pytest
import requests
from avro.errors import SchemaParseException

from quantum_pipeline.utils.schema_registry import SchemaRecord, SchemaRegistry

SCHEMA = {
    'type': 'record',
    'name': 'TestRecord',
    'fields': [{'name': 'id', 'type': 'int'}, {'name': 'value', 'type': 'float'}],
}
SCHEMA_JSON = json.dumps(SCHEMA)


@pytest.fixture
def registry():
    registry = SchemaRegistry()
    registry.url = 'http://registry:8081'
    return registry


@pytest.fixture
def get():
    with patch('quantum_pipeline.utils.schema_registry.requests.get') as mock:
        yield mock


@pytest.fixture
def post():
    with patch('quantum_pipeline.utils.schema_registry.requests.post') as mock:
        yield mock


def _response(status=200, **body):
    return Mock(status_code=status, json=Mock(return_value=body), text='reason')


class TestSerializeSchema:
    @pytest.mark.parametrize('schema', [SCHEMA, SCHEMA_JSON], ids=['dict', 'json'])
    def test_dict_and_json_give_the_same_schema(self, registry, schema):
        parsed = registry.serialize_schema(schema)

        assert parsed.name == 'TestRecord'
        assert [field.name for field in parsed.fields] == ['id', 'value']

    def test_other_types_are_refused(self, registry):
        with pytest.raises(TypeError, match='int'):
            registry.serialize_schema(123)

    def test_invalid_json_is_an_error(self, registry):
        with pytest.raises(SchemaParseException):
            registry.serialize_schema('not valid json {')


class TestIsUpstreamUp:
    @pytest.mark.parametrize(('status', 'up'), [(200, True), (500, False)])
    def test_asks_for_the_subjects(self, registry, get, status, up):
        get.return_value = _response(status)

        assert registry.is_upstream_up() is up
        get.assert_called_once_with('http://registry:8081/subjects', timeout=5)

    @pytest.mark.parametrize('error', [requests.ConnectionError, requests.Timeout])
    def test_unreachable_means_down(self, registry, get, error):
        get.side_effect = error

        assert registry.is_upstream_up() is False


class TestGetSchema:
    def test_cached_schema_needs_no_request(self, registry, get):
        registry.cache['test'] = SchemaRecord(id=1, schema=SCHEMA_JSON)

        assert registry.get_schema('test') == SCHEMA_JSON
        get.assert_not_called()

    def test_latest_version_is_fetched_and_cached(self, registry, get):
        get.side_effect = [_response(), _response(id=7, schema=SCHEMA_JSON)]

        assert registry.get_schema('test') == SCHEMA_JSON
        assert get.call_args.args == ('http://registry:8081/subjects/test-value/versions/latest',)
        assert registry.cache['test'] == SchemaRecord(id=7, schema=SCHEMA_JSON)

    def test_unreachable_registry_is_an_error(self, registry, get):
        get.return_value = _response(500)

        with pytest.raises(ConnectionError):
            registry.get_schema('test')

    @pytest.mark.parametrize('second', [_response(404), requests.ConnectionError()])
    def test_schema_that_cannot_be_fetched_is_an_error(self, registry, get, second):
        get.side_effect = [_response(), second]

        with pytest.raises(KeyError, match='test'):
            registry.get_schema('test')

        assert registry.cache == {}


class TestFetchSchemaById:
    def test_registry_is_asked_once_per_id(self, registry, get):
        get.return_value = _response(schema=SCHEMA_JSON)

        for _ in range(2):
            assert registry.fetch_schema_by_id(7) == SCHEMA_JSON

        get.assert_called_once_with('http://registry:8081/schemas/ids/7', timeout=5)

    def test_unknown_id_is_an_error_and_is_not_cached(self, registry, get):
        get.return_value.raise_for_status.side_effect = requests.HTTPError('404')

        for _ in range(2):
            with pytest.raises(requests.HTTPError):
                registry.fetch_schema_by_id(7)

        assert get.call_count == 2


class TestRegisterSchema:
    def test_schema_is_cached_and_published_once(self, registry, get, post):
        get.return_value = _response()
        post.return_value = _response(id=42)

        for _ in range(2):
            registry.register_schema('test', SCHEMA)

        post.assert_called_once()
        assert post.call_args.args == ('http://registry:8081/subjects/test-value/versions',)
        assert post.call_args.kwargs['json'] == {'schema': SCHEMA_JSON}
        assert registry.cache['test'] == SchemaRecord(id=42, schema=SCHEMA_JSON)

    def test_failed_publish_is_tried_again(self, registry, get, post):
        """Without an id no message can be written, so the next message has to try again."""
        get.return_value = _response()
        post.side_effect = [_response(422), requests.ConnectionError(), _response(201, id=42)]

        ids = []
        for _ in range(3):
            registry.register_schema('test', SCHEMA)
            ids.append(registry.cache['test'].id)

        assert ids == [None, None, 42]

    def test_invalid_schema_is_refused(self, registry, post):
        with pytest.raises(ValueError, match='Invalid Avro schema'):
            registry.register_schema('test', {'type': 'not-a-real-type'})

        assert registry.cache == {}
        post.assert_not_called()


class TestPublishSchema:
    def test_unknown_name_is_not_published(self, registry, post):
        assert registry.publish_schema('missing') is False
        post.assert_not_called()

    def test_nothing_is_sent_while_the_registry_is_down(self, registry, get, post):
        registry.cache['test'] = SchemaRecord(id=None, schema=SCHEMA_JSON)
        get.return_value = _response(500)

        assert registry.publish_schema('test') is False
        post.assert_not_called()

    @pytest.mark.parametrize('answer', [_response(422), requests.ConnectionError()])
    def test_refusal_is_reported(self, registry, get, post, answer):
        registry.cache['test'] = SchemaRecord(id=None, schema=SCHEMA_JSON)
        get.return_value = _response()
        post.side_effect = [answer]

        assert registry.publish_schema('test') is False

    def test_success_is_reported(self, registry, get, post):
        registry.cache['test'] = SchemaRecord(id=None, schema=SCHEMA_JSON)
        get.return_value = _response()
        post.return_value = _response(201, id=1)

        assert registry.publish_schema('test') is True
