"""The Storage Queues adapter: how long a message lives, and a message it cannot delete."""

from types import SimpleNamespace

from azure.core.exceptions import HttpResponseError, ResourceNotFoundError

from cvf_core.queue.job_queue import AzureJobQueue
from cvf_core.queue.messages import JobKind, JobMessage, poison_queue_for

QUEUE = "jobs-tracking"
ONE_DAY = 24 * 60 * 60


class FakeQueueClient:
    def __init__(self, missing=False, received=()):
        self.missing = missing
        self.received = list(received)
        self.sent = []
        self.deleted = []

    def send_message(self, content, **kwargs):
        if self.missing:
            self.missing = False
            raise ResourceNotFoundError("QueueNotFound")
        self.sent.append((content, kwargs))
        return SimpleNamespace(id="m1")

    def get_queue_properties(self):
        return {}

    def receive_messages(self, **kwargs):
        return iter(self.received)

    def delete_message(self, message_id, pop_receipt):
        self.deleted.append(message_id)
        raise HttpResponseError("AuthorizationPermissionMismatch")


def _adapter(**clients):
    queue = AzureJobQueue(account_url="https://example.invalid")
    queue._clients = {QUEUE: FakeQueueClient(), poison_queue_for(QUEUE): FakeQueueClient(), **clients}
    return queue


def _message():
    return JobMessage(kind=JobKind.TRACKING_RUN, job_id="1001", attempt_id="a1", request_ref="1001/a1.json")


def test_send_gives_the_message_a_day_to_live():
    client = FakeQueueClient()
    message = _message()
    assert _adapter(**{QUEUE: client}).send(message) == "m1"
    assert client.sent == [(message.to_wire(), {"time_to_live": ONE_DAY})]


def test_send_after_creating_a_missing_queue_gives_the_same_time_to_live():
    client = FakeQueueClient(missing=True)
    message = _message()
    assert _adapter(**{QUEUE: client}).send(message) == "m1"
    assert client.sent == [(message.to_wire(), {"time_to_live": ONE_DAY})]


def test_a_poisoned_message_keeps_the_default_lifetime():
    work, poison = FakeQueueClient(), FakeQueueClient()
    work.delete_message = lambda message_id, pop_receipt: None
    queue = _adapter(**{QUEUE: work, poison_queue_for(QUEUE): poison})
    message = _message()
    queue.move_to_poison(SimpleNamespace(message=message, message_id="m1", pop_receipt="r1", queue=QUEUE))
    assert poison.sent == [(message.to_wire(), {})]


def test_an_undecodable_message_that_cannot_be_deleted_is_left_to_expire(caplog):
    client = FakeQueueClient(received=[SimpleNamespace(id="bad", content="not json", pop_receipt="r", dequeue_count=1)])
    assert _adapter(**{QUEUE: client}).receive(QUEUE, 300) is None
    assert client.deleted == ["bad"]
    assert "Could not delete" in caplog.text
